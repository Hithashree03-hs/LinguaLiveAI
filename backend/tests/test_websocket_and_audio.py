import io

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.services.audio_decoder import AudioDecodeError, decode_audio_bytes_to_pcm16k
from app.services.speech_service import (
    StreamingTranscriptionSession,
    classify_mixed_language,
)
from tests.conftest import register_and_get_headers


def _build_webm_opus_bytes(duration_sec: float = 2.0, freq_hz: float = 440.0, silent: bool = False) -> bytes:
    """Synthesize a valid WebM/Opus audio container in memory using PyAV."""
    sample_rate = 48000
    total_samples = int(duration_sec * sample_rate)
    if silent:
        samples = np.zeros(total_samples, dtype=np.float32)
    else:
        t = np.linspace(0, duration_sec, total_samples, endpoint=False, dtype=np.float32)
        samples = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)

    out = io.BytesIO()
    with av.open(out, mode="w", format="webm") as container:
        stream = container.add_stream("libopus", rate=sample_rate, layout="mono")
        frame_size = 960  # 20ms at 48kHz
        pts = 0
        for offset in range(0, len(samples), frame_size):
            chunk = samples[offset : offset + frame_size]
            if len(chunk) < frame_size:
                chunk = np.pad(chunk, (0, frame_size - len(chunk)))
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="flt", layout="mono")
            frame.sample_rate = sample_rate
            frame.pts = pts
            pts += frame_size
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return out.getvalue()


def test_audio_decoder_handles_webm_and_corrupt_bytes() -> None:
    webm_bytes = _build_webm_opus_bytes(duration_sec=1.5, silent=False)
    pcm = decode_audio_bytes_to_pcm16k(webm_bytes, is_final=True)
    assert pcm.dtype == np.float32
    # ~1.5s at 16kHz -> ~24000 samples
    assert 20000 <= pcm.size <= 26000

    # Empty bytes return empty PCM safely
    empty = decode_audio_bytes_to_pcm16k(b"", is_final=True)
    assert empty.size == 0

    # Corrupt non-audio payload raises AudioDecodeError
    corrupt_bytes = b"not-a-valid-audio-stream-" * 30
    with pytest.raises(AudioDecodeError):
        decode_audio_bytes_to_pcm16k(corrupt_bytes, is_final=True)


def test_classify_mixed_language_detects_hinglish() -> None:
    from collections import Counter

    lang, detected = classify_mixed_language(
        text="आज हम LinguaLive test कर रहे हैं",
        lang_counts=Counter({"hi": 2}),
        fallback_lang="hi",
    )
    assert lang == "hi-en"
    assert "hi" in detected and "en" in detected


def test_sliding_window_confirmation_avoids_duplication() -> None:
    """Verify segment-boundary LocalAgreement commits complete segments without duplication."""

    class StubEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_window(self, audio_pcm, language_hint=None, initial_prompt=None, beam_size=1):
            self.calls += 1
            if self.calls == 1:
                return (
                    [
                        (0.1, 1.4, "Hello doston"),
                        (1.6, 3.3, "aaj testing chal rahi hai"),
                    ],
                    "en",
                    0.9,
                )
            if self.calls == 2:
                return (
                    [
                        (0.1, 1.4, "Hello doston"),
                        (1.6, 3.8, "aaj testing chal rahi hai"),
                        (4.1, 5.1, "in LinguaLive"),
                    ],
                    "en",
                    0.92,
                )
            # Final window starts at 1.4s (after segment 1 ended)
            return (
                [
                    (0.2, 2.4, "aaj testing chal rahi hai"),
                    (2.7, 3.8, "in LinguaLive complete"),
                ],
                "hi",
                0.88,
            )

    session = StreamingTranscriptionSession(engine=StubEngine())  # type: ignore[arg-type]
    session._pcm = np.ones(int(3.6 * 16000), dtype=np.float32) * 0.1
    u1 = session.process_window(force=True, is_final=False)
    assert u1 is not None
    assert u1.confirmed_text == ""
    assert u1.interim_text == "Hello doston aaj testing chal rahi hai"

    # Second pass at 5.5s agrees on segment 1 ('Hello doston', end=1.4 <= 5.5-2.0)
    session._pcm = np.ones(int(5.5 * 16000), dtype=np.float32) * 0.1
    u2 = session.process_window(force=True, is_final=False)
    assert u2 is not None
    assert u2.confirmed_text == "Hello doston"
    assert u2.interim_text == "aaj testing chal rahi hai in LinguaLive"

    # Final pass commits remaining segments without duplicating 'Hello doston'
    u_final = session.process_window(force=True, is_final=True)
    assert u_final is not None
    assert u_final.is_final is True
    assert u_final.full_text == "Hello doston aaj testing chal rahi hai in LinguaLive complete"
    assert u_final.language == "hi-en"


def test_cross_language_switch_preserves_prior_script_segment() -> None:
    """Verify English opening segment is preserved when speaker switches to Hindi."""

    class SwitchEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_window(self, audio_pcm, language_hint=None, initial_prompt=None, beam_size=1):
            self.calls += 1
            if self.calls == 1:
                return [(0.0, 2.0, "Welcome everyone.")], "en", 0.72
            return [
                (0.0, 2.0, "वल्क्म यवरीवान"),
                (2.5, 6.0, "आज हम टेस्ट कर रहे हैं"),
            ], "hi", 0.96

    session = StreamingTranscriptionSession(engine=SwitchEngine())  # type: ignore[arg-type]
    session._pcm = np.ones(int(3.2 * 16000), dtype=np.float32) * 0.1
    u1 = session.process_window(force=True, is_final=False)
    assert u1 is not None
    assert u1.interim_text == "Welcome everyone."

    session._pcm = np.ones(int(6.8 * 16000), dtype=np.float32) * 0.1
    u_final = session.process_window(force=True, is_final=True)
    assert u_final is not None
    assert u_final.full_text == "Welcome everyone. आज हम टेस्ट कर रहे हैं"
    assert u_final.language == "hi-en"


def test_websocket_rejects_unauthenticated_client(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routes import ws as ws_module

    _, token_data = register_and_get_headers(client, email="wsauthcheck@example.com")
    valid_token = token_data["access_token"]

    # Query-string token must be rejected to prevent token leakage in URLs/logs
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/api/ws/transcribe?token={valid_token}"):
            pass

    # Invalid JWT in first-message auth frame must return unauthorized and disconnect
    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": "invalid.jwt.token"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unauthorized"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()

    # Non-auth first frame (e.g. binary audio before auth) must be rejected
    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 32)
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "auth_required"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()

    # Timeout if client fails to send auth frame in time
    monkeypatch.setattr(ws_module, "WS_AUTH_TIMEOUT_SECONDS", 0.05)
    with client.websocket_connect("/api/ws/transcribe") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "auth_timeout"
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_websocket_streaming_lifecycle_and_error_handling(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routes import ws as ws_module

    _, token_data = register_and_get_headers(client, email="wsuser@example.com")
    token = token_data["access_token"]

    # Deterministic stub for CI-fast WebSocket protocol verification
    def fake_transcribe_window(audio_pcm, language_hint=None, initial_prompt=None, beam_size=1):
        dur = len(audio_pcm) / 16000.0
        if dur < 0.2:
            return [], "unknown", 0.0
        return (
            [(0.1, 1.0, "Namaste world")],
            "hi",
            0.91,
        )

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", fake_transcribe_window)

    webm_bytes = _build_webm_opus_bytes(duration_sec=2.4, silent=False)
    split_point = len(webm_bytes) // 2

    with client.websocket_connect("/api/ws/transcribe?language=auto") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        # Ping/pong heartbeat
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        # Bad JSON payload emits invalid_message error rather than crashing
        ws.send_text("not json")
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"
        assert err_msg["code"] == "invalid_message"

        # Send WebM chunks
        ws.send_bytes(webm_bytes[:split_point])
        ws.send_bytes(webm_bytes[split_point:])

        # Collect messages until transcript_update arrives
        seen_update = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg["type"] == "transcript_update":
                seen_update = True
                assert "Namaste world" in msg["full_text"]
                break
        assert seen_update

        # Pause & resume
        ws.send_json({"type": "pause"})
        paused = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "status" and msg.get("status") == "paused":
                paused = True
                break
        assert paused

        ws.send_json({"type": "resume"})
        resumed = ws.receive_json()
        assert resumed == {"type": "status", "status": "listening"}

        # Stop and receive final transcript
        ws.send_json({"type": "stop"})
        final_msg = None
        for _ in range(4):
            msg = ws.receive_json()
            if msg["type"] == "final":
                final_msg = msg
                break
        assert final_msg is not None
        assert final_msg["is_final"] is True
        assert "Namaste world" in final_msg["transcript"]


def test_websocket_corrupt_audio_returns_error(client: TestClient) -> None:
    _, token_data = register_and_get_headers(client, email="wserr@example.com")
    token = token_data["access_token"]

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_bytes(b"corrupt_payload_bytes_" * 40)
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert msg["code"] == "audio_decode_error"


def test_websocket_silent_audio_and_health_endpoint(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routes import ws as ws_module

    # Health check returns structured readiness payload
    health_res = client.get("/api/health")
    assert health_res.status_code in (200, 503)
    health_body = health_res.json()
    assert "database" in health_body
    assert "whisper_model" in health_body

    _, token_data = register_and_get_headers(client, email="silent@example.com")
    token = token_data["access_token"]

    monkeypatch.setattr(
        ws_module.speech_engine,
        "transcribe_window",
        lambda *args, **kwargs: ([], "unknown", 0.0),
    )

    silent_webm = _build_webm_opus_bytes(duration_sec=1.2, silent=True)
    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_bytes(silent_webm)
        ws.send_json({"type": "stop"})

        final_msg = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "final":
                final_msg = msg
                break
        assert final_msg is not None
        assert final_msg["has_speech"] is False
        assert final_msg["transcript"] == ""


def test_websocket_disconnect_during_finalization_does_not_crash(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify abrupt client disconnect during inference causes zero unhandled server errors."""
    import time
    from app.api.routes import ws as ws_module

    _, token_data = register_and_get_headers(client, email="wsdrop@example.com")
    token = token_data["access_token"]

    def slow_transcribe(*args, **kwargs):
        time.sleep(0.15)
        return [(0.1, 0.8, "Delayed segment")], "en", 0.9

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", slow_transcribe)

    webm_bytes = _build_webm_opus_bytes(duration_sec=1.0, silent=False)
    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(webm_bytes)
        ws.send_json({"type": "stop"})
        # Client closes immediately before slow_transcribe finishes and sends final


def test_transcribe_window_vad_threshold_and_fallback_retry() -> None:
    """
    Verify:
    1) Non-silent audio stripped completely by VAD (duration_after_vad == 0.0) retries once without VAD.
    2) Genuinely silent audio returns early without invoking Whisper or retrying.
    3) Normal VAD pass uses threshold=0.3 and does not run a second pass when audio survives VAD.
    """
    from types import SimpleNamespace
    from app.services.speech_service import SpeechEngine

    class RecordingFakeModel:
        def __init__(self, strip_vad: bool = False) -> None:
            self.calls: list[dict] = []
            self.strip_vad = strip_vad

        def transcribe(self, audio_pcm, **kwargs):
            self.calls.append(kwargs)
            if self.strip_vad and kwargs.get("vad_filter"):
                return [], SimpleNamespace(language="en", language_probability=0.45, duration_after_vad=0.0)
            seg = SimpleNamespace(start=0.0, end=1.2, text=" Hello Render test")
            return [seg], SimpleNamespace(language="en", language_probability=0.92, duration_after_vad=1.2)

    # 1. Genuinely silent audio does not invoke model or retry
    silent_engine = SpeechEngine()
    silent_model = RecordingFakeModel(strip_vad=True)
    silent_engine._model = silent_model  # type: ignore[assignment]
    segs, lang, prob = silent_engine.transcribe_window(np.zeros(16000, dtype=np.float32))
    assert segs == []
    assert lang == "unknown"
    assert prob == 0.0
    assert len(silent_model.calls) == 0

    # 2. Non-silent audio completely removed by VAD retries once with vad_filter=False
    fallback_engine = SpeechEngine()
    fallback_model = RecordingFakeModel(strip_vad=True)
    fallback_engine._model = fallback_model  # type: ignore[assignment]
    audible_pcm = (0.05 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.5, 24000))).astype(np.float32)
    segs, lang, prob = fallback_engine.transcribe_window(audible_pcm)
    assert len(fallback_model.calls) == 2
    assert fallback_model.calls[0]["vad_filter"] is True
    assert fallback_model.calls[0]["vad_parameters"] == {
        "threshold": 0.3,
        "min_silence_duration_ms": 400,
        "speech_pad_ms": 300,
    }
    assert fallback_model.calls[1]["vad_filter"] is False
    assert segs == [(0.0, 1.2, "Hello Render test")]
    assert lang == "en"

    # 3. Normal non-silent audio with surviving VAD does NOT retry
    normal_engine = SpeechEngine()
    normal_model = RecordingFakeModel(strip_vad=False)
    normal_engine._model = normal_model  # type: ignore[assignment]
    segs, lang, prob = normal_engine.transcribe_window(audible_pcm)
    assert len(normal_model.calls) == 1
    assert normal_model.calls[0]["vad_filter"] is True
    assert segs == [(0.0, 1.2, "Hello Render test")]


