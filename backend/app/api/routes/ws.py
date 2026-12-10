import asyncio
import json
import logging
import time
from dataclasses import asdict

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status

try:
    from uvicorn.protocols.utils import ClientDisconnected
except ImportError:  # pragma: no cover - fallback when not running under Uvicorn

    class ClientDisconnected(Exception):
        pass


from app.api.deps import get_user_from_token
from app.core.config import settings
from app.core.database import SessionLocal
from app.services.audio_decoder import AudioDecodeError
from app.services.speech_service import (
    PRIMARY_LANGUAGES,
    StreamingTranscriptionSession,
    TranscriptStateUpdate,
    _append_text_segment,
    _deduplicate_overlap_prefix,
    classify_mixed_language,
    speech_engine,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Live Speech Recognition"])

WS_AUTH_TIMEOUT_SECONDS = 5.0
_DISCONNECT_EXCEPTIONS = (
    WebSocketDisconnect,
    ClientDisconnected,
    RuntimeError,
    ConnectionError,
    OSError,
)


def _serialize_update(update: TranscriptStateUpdate, msg_type: str) -> dict:
    return {
        "type": msg_type,
        "confirmed_text": update.confirmed_text,
        "interim_text": update.interim_text,
        "full_text": update.full_text,
        "transcript": update.full_text,
        "language": update.language,
        "detected_languages": update.detected_languages,
        "language_probability": update.language_probability,
        "duration": update.duration,
        "is_final": update.is_final,
        "has_speech": update.has_speech,
        "segments": [asdict(s) for s in update.segments],
    }


def build_final_fallback_payload(
    session: StreamingTranscriptionSession,
    error_code: str = "finalization_failed",
    error_message: str = "Final transcription could not be completed.",
) -> dict:
    """
    Build a fallback final payload preserving confirmed_text and deduplicated
    pending interim_text without marking final inference complete.
    """
    confirmed = session.confirmed_text.strip()
    pending_interim = session.interim_text.strip()
    fallback_text = confirmed
    if pending_interim:
        deduped_interim = _deduplicate_overlap_prefix(
            confirmed,
            pending_interim,
            allow_single_word=True,
        )
        if deduped_interim:
            fallback_text = _append_text_segment(confirmed, deduped_interim)

    fallback_lang, detected_langs = classify_mixed_language(
        text=fallback_text,
        lang_counts=session.lang_counts,
        fallback_lang=session.last_language,
    )
    return {
        "type": "final",
        "confirmed_text": fallback_text,
        "interim_text": "",
        "full_text": fallback_text,
        "transcript": fallback_text,
        "language": fallback_lang,
        "detected_languages": detected_langs,
        "language_probability": session.last_language_probability,
        "duration": session.total_duration_sec,
        "is_final": False,
        "has_speech": bool(fallback_text),
        "segments": [],
        "status": "error",
        "code": error_code,
        "message": error_message,
    }


async def _authenticate_first_message(websocket: WebSocket) -> str | None:
    """
    Wait up to WS_AUTH_TIMEOUT_SECONDS for the client's first JSON auth frame:
    {"type": "auth", "token": "<JWT>"}.
    Returns the authenticated user ID string, or None after closing the socket.
    """
    try:
        raw_message = await asyncio.wait_for(
            websocket.receive(), timeout=WS_AUTH_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "auth_timeout",
                    "message": "WebSocket authentication timed out.",
                }
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        try:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Authentication timeout.",
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        return None
    except _DISCONNECT_EXCEPTIONS:
        return None

    if raw_message.get("type") == "websocket.disconnect":
        return None

    text_payload = raw_message.get("text")
    if not text_payload:
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "auth_required",
                    "message": "First WebSocket frame must be an authentication JSON message.",
                }
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        try:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Authentication required.",
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        return None

    try:
        payload = json.loads(text_payload)
    except json.JSONDecodeError:
        payload = None

    if (
        not isinstance(payload, dict)
        or str(payload.get("type", "")).lower().strip() != "auth"
        or not isinstance(payload.get("token"), str)
        or not payload["token"].strip()
    ):
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "auth_required",
                    "message": "Invalid authentication handshake message.",
                }
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        try:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Invalid authentication handshake.",
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        return None

    db = SessionLocal()
    try:
        user = get_user_from_token(db, payload["token"].strip())
        return str(user.id)
    except Exception:
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "unauthorized",
                    "message": "Invalid or expired authentication token.",
                }
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        try:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Invalid or expired token.",
            )
        except _DISCONNECT_EXCEPTIONS:
            pass
        return None
    finally:
        db.close()


@router.websocket("/ws/transcribe")
async def websocket_transcribe(
    websocket: WebSocket,
    language: str = Query(default="auto"),
) -> None:
    """
    Authenticated WebSocket endpoint authenticating via the first JSON frame
    (never via URL query string) and streaming near-real-time Faster-Whisper
    updates without blocking incoming control/audio frames during inference.
    """
    if websocket.query_params.get("token") is not None:
        await websocket.close(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Query-string tokens are disallowed; send auth frame after connect.",
        )
        return

    await websocket.accept()
    user_id_str = await _authenticate_first_message(websocket)
    if user_id_str is None:
        return

    logger.info(
        "WebSocket transcription session opened for user=%s language=%s",
        user_id_str,
        language,
    )

    normalized_lang = language.strip().lower() if language else "auto"
    if normalized_lang not in {"auto", "hi", "en", "hi-en"}:
        normalized_lang = "auto"

    session = StreamingTranscriptionSession(language_hint=normalized_lang)
    loop = asyncio.get_running_loop()

    send_lock = asyncio.Lock()
    infer_event = asyncio.Event()
    pause_flush_event = asyncio.Event()
    stop_event = asyncio.Event()
    disconnect_event = asyncio.Event()

    async def safe_send(payload: dict) -> bool:
        if disconnect_event.is_set():
            return False
        async with send_lock:
            if disconnect_event.is_set():
                return False
            try:
                await websocket.send_json(payload)
                return True
            except _DISCONNECT_EXCEPTIONS:
                disconnect_event.set()
                return False

    stop_received_monotonic: float | None = None

    async def emit_final_fallback(
        error_code: str = "finalization_failed",
        error_message: str = "Final transcription could not be completed.",
    ) -> bool:
        return await safe_send(
            build_final_fallback_payload(
                session=session,
                error_code=error_code,
                error_message=error_message,
            )
        )

    async def inference_loop() -> None:
        try:
            while not disconnect_event.is_set():
                await infer_event.wait()
                infer_event.clear()

                if disconnect_event.is_set():
                    break

                if stop_event.is_set():
                    worker_started = time.monotonic()
                    raw_bytes, decoded_bytes, audio_seconds = session.finalization_audio_progress()
                    queue_wait_ms = (
                        (worker_started - stop_received_monotonic) * 1000.0
                        if stop_received_monotonic is not None
                        else 0.0
                    )
                    logger.info(
                        "WebSocket finalization worker started user=%s stop_queue_wait_ms=%.1f raw_bytes=%d decoded_bytes=%d pending_bytes=%d audio_seconds=%.2f",
                        user_id_str,
                        queue_wait_ms,
                        raw_bytes,
                        decoded_bytes,
                        max(0, raw_bytes - decoded_bytes),
                        audio_seconds,
                    )
                    if not await safe_send({"type": "status", "status": "finalizing"}):
                        break
                    error_code: str | None = None
                    error_message: str | None = None
                    final_update: TranscriptStateUpdate | None = None
                    process_started = time.perf_counter()
                    try:
                        final_update = await loop.run_in_executor(
                            speech_engine.get_executor(),
                            session.process_window,
                            True,
                            True,
                        )
                    except AudioDecodeError as exc:
                        error_code = "audio_decode_error"
                        error_message = str(exc)
                        await safe_send(
                            {"type": "error", "code": error_code, "message": error_message}
                        )
                        final_update = None
                    except Exception as exc:
                        logger.exception("Error finalizing transcription")
                        error_code = "transcription_error"
                        error_message = f"Failed to finalize transcript: {exc}"
                        await safe_send(
                            {
                                "type": "error",
                                "code": error_code,
                                "message": error_message,
                            }
                        )
                    process_elapsed_ms = (time.perf_counter() - process_started) * 1000.0
                    raw_bytes, decoded_bytes, audio_seconds = session.finalization_audio_progress()
                    logger.info(
                        "WebSocket finalization processing complete user=%s elapsed_ms=%.1f raw_bytes=%d decoded_bytes=%d pending_bytes=%d audio_seconds=%.2f has_transcript=%s",
                        user_id_str,
                        process_elapsed_ms,
                        raw_bytes,
                        decoded_bytes,
                        max(0, raw_bytes - decoded_bytes),
                        audio_seconds,
                        bool(final_update and final_update.full_text.strip()),
                    )

                    response_started = time.perf_counter()
                    if final_update is None:
                        response_sent = await emit_final_fallback(
                            error_code=error_code or "finalization_failed",
                            error_message=error_message
                            or "Final transcription could not be completed.",
                        )
                    else:
                        response_sent = await safe_send(_serialize_update(final_update, "final"))
                    logger.info(
                        "WebSocket finalization response sent user=%s response_type=%s sent=%s send_ms=%.1f stop_to_response_ms=%.1f",
                        user_id_str,
                        "final" if final_update is not None else "fallback",
                        response_sent,
                        (time.perf_counter() - response_started) * 1000.0,
                        (time.monotonic() - stop_received_monotonic) * 1000.0
                        if stop_received_monotonic is not None
                        else 0.0,
                    )
                    break

                if pause_flush_event.is_set():
                    pause_flush_event.clear()
                    try:
                        update = await loop.run_in_executor(
                            speech_engine.get_executor(),
                            session.process_window,
                            True,
                            False,
                        )
                        if update is not None and update.full_text:
                            await safe_send(_serialize_update(update, "transcript_update"))
                    except AudioDecodeError as exc:
                        await safe_send(
                            {"type": "error", "code": "audio_decode_error", "message": str(exc)}
                        )
                    await safe_send({"type": "status", "status": "paused"})
                    continue

                if not session.is_paused and session.should_run_inference():
                    if not await safe_send({"type": "status", "status": "processing"}):
                        break
                    if stop_event.is_set():
                        infer_event.set()
                        continue
                    try:
                        update = await loop.run_in_executor(
                            speech_engine.get_executor(),
                            session.process_window,
                            False,
                            False,
                        )
                    except AudioDecodeError as exc:
                        await safe_send(
                            {"type": "error", "code": "audio_decode_error", "message": str(exc)}
                        )
                        continue
                    except Exception as exc:
                        logger.exception("Speech recognition error during streaming pass")
                        await safe_send(
                            {
                                "type": "error",
                                "code": "transcription_error",
                                "message": f"Recognition failed: {exc}",
                            }
                        )
                        continue

                    if update is not None:
                        if update.has_speech or update.full_text:
                            await safe_send(_serialize_update(update, "transcript_update"))
                        else:
                            await safe_send(
                                {
                                    "type": "status",
                                    "status": "listening",
                                    "duration": update.duration,
                                }
                            )

                    # Decode chunks that arrived while Whisper was running before checking coalesce
                    if (
                        not disconnect_event.is_set()
                        and not stop_event.is_set()
                        and not pause_flush_event.is_set()
                        and not session.is_paused
                        and session.has_undecoded_bytes()
                    ):
                        try:
                            await loop.run_in_executor(
                                speech_engine.get_executor(),
                                session.decode_accumulated_audio,
                                False,
                            )
                        except AudioDecodeError as exc:
                            await safe_send(
                                {"type": "error", "code": "audio_decode_error", "message": str(exc)}
                            )

                    # Immediately coalesce if more audio or stop arrived during inference
                    if (
                        not disconnect_event.is_set()
                        and (
                            stop_event.is_set()
                            or pause_flush_event.is_set()
                            or (not session.is_paused and session.should_run_inference())
                        )
                    ):
                        infer_event.set()
        except (asyncio.CancelledError, WebSocketDisconnect, ClientDisconnected):
            disconnect_event.set()
            return
        except Exception as exc:
            if not disconnect_event.is_set():
                logger.exception("Unhandled inference worker error user=%s: %s", user_id_str, exc)

    if not await safe_send(
        {
            "type": "ready",
            "model": settings.WHISPER_MODEL_SIZE,
            "language_hint": session.language_hint,
        }
    ):
        return

    worker_task = asyncio.create_task(inference_loop())

    try:
        while not disconnect_event.is_set():
            if stop_event.is_set():
                if worker_task.done():
                    await worker_task
                    break
                receive_task = asyncio.create_task(websocket.receive())
                try:
                    done, _ = await asyncio.wait(
                        {receive_task, worker_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if receive_task in done:
                        message = receive_task.result()
                    else:
                        receive_task.cancel()
                        try:
                            await receive_task
                        except (asyncio.CancelledError, *_DISCONNECT_EXCEPTIONS):
                            pass
                        await worker_task
                        break
                except BaseException:
                    if not receive_task.done():
                        receive_task.cancel()
                        try:
                            await receive_task
                        except (asyncio.CancelledError, *_DISCONNECT_EXCEPTIONS):
                            pass
                    raise
            else:
                message = await websocket.receive()

            msg_type = message.get("type")

            if msg_type == "websocket.disconnect":
                disconnect_event.set()
                break

            binary_chunk = message.get("bytes")
            text_payload = message.get("text")

            if binary_chunk is not None:
                if stop_event.is_set() or session.finalized:
                    continue

                try:
                    session.append_audio_chunk(binary_chunk)
                except ValueError as exc:
                    await safe_send(
                        {"type": "error", "code": "buffer_limit", "message": str(exc)}
                    )
                    continue

                if session.is_paused:
                    continue

                if (
                    not session.is_inferring()
                    and session.should_decode_accumulated_audio()
                ):
                    try:
                        await loop.run_in_executor(
                            speech_engine.get_executor(),
                            session.decode_accumulated_audio,
                            False,
                        )
                    except AudioDecodeError as exc:
                        await safe_send(
                            {"type": "error", "code": "audio_decode_error", "message": str(exc)}
                        )
                        continue

                    if (
                        not stop_event.is_set()
                        and not pause_flush_event.is_set()
                        and not session.is_paused
                        and session.should_run_inference()
                    ):
                        infer_event.set()

            elif text_payload is not None:
                try:
                    data = json.loads(text_payload)
                except json.JSONDecodeError:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "invalid_message",
                            "message": "Invalid JSON control payload.",
                        }
                    )
                    continue

                if not isinstance(data, dict):
                    await safe_send(
                        {
                            "type": "error",
                            "code": "invalid_message",
                            "message": "Control payload must be a JSON object.",
                        }
                    )
                    continue

                action = str(data.get("type", "")).lower().strip()

                if action == "ping":
                    await safe_send({"type": "pong"})

                elif stop_event.is_set():
                    continue

                elif action == "config":
                    hint = str(data.get("language_hint", "auto")).lower().strip()
                    session.language_hint = hint if hint in {"auto", "hi", "en", "hi-en"} else "auto"
                    if not session.lang_counts:
                        session.last_language = (
                            session.language_hint
                            if session.language_hint in PRIMARY_LANGUAGES
                            or session.language_hint == "hi-en"
                            else "auto"
                        )
                    await safe_send(
                        {
                            "type": "status",
                            "status": "configured",
                            "language_hint": session.language_hint,
                        }
                    )

                elif action == "pause":
                    session.is_paused = True
                    pause_flush_event.set()
                    infer_event.set()

                elif action == "resume":
                    session.is_paused = False
                    await safe_send({"type": "status", "status": "listening"})

                elif action == "resume_stream":
                    confirmed_text = str(data.get("confirmed_text", "") or "")
                    prior_duration = float(data.get("elapsed_seconds", 0.0) or 0.0)
                    keep_paused = bool(data.get("paused", False))
                    session.prior_duration_sec = max(session.prior_duration_sec, prior_duration)
                    session.reset_stream_for_reconnect(confirmed_text=confirmed_text)
                    session.is_paused = keep_paused
                    await safe_send(
                        {"type": "status", "status": "paused" if keep_paused else "listening"}
                    )

                elif action == "stop":
                    session.is_paused = False
                    pause_flush_event.clear()
                    stop_received_monotonic = time.monotonic()
                    raw_bytes, decoded_bytes, audio_seconds = session.finalization_audio_progress()
                    logger.info(
                        "WebSocket stop received user=%s raw_bytes=%d decoded_bytes=%d pending_bytes=%d audio_seconds=%.2f",
                        user_id_str,
                        raw_bytes,
                        decoded_bytes,
                        max(0, raw_bytes - decoded_bytes),
                        audio_seconds,
                    )
                    stop_event.set()
                    infer_event.set()

                else:
                    await safe_send(
                        {
                            "type": "error",
                            "code": "unknown_action",
                            "message": f"Unsupported action '{action}'.",
                        }
                    )

        if not disconnect_event.is_set():
            try:
                await websocket.close(code=status.WS_1000_NORMAL_CLOSURE)
            except _DISCONNECT_EXCEPTIONS:
                pass

    except _DISCONNECT_EXCEPTIONS:
        disconnect_event.set()
        logger.info("WebSocket disconnected by client user=%s", user_id_str)
    except Exception as exc:
        disconnect_event.set()
        logger.exception("Unhandled WebSocket error user=%s: %s", user_id_str, exc)
        await safe_send(
            {
                "type": "error",
                "code": "server_error",
                "message": "Unexpected WebSocket server error.",
            }
        )
    finally:
        disconnect_event.set()
        infer_event.set()
        if not worker_task.done():
            worker_task.cancel()
            try:
                await worker_task
            except asyncio.CancelledError:
                pass
