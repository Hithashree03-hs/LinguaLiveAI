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

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback: bool = False,
        ):
            self.calls += 1
            if self.calls <= 2:
                assert allow_vad_fallback is False
            else:
                assert allow_vad_fallback is True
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

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback: bool = False,
        ):
            self.calls += 1
            if self.calls == 1:
                assert allow_vad_fallback is False
                return [(0.0, 2.0, "Welcome everyone.")], "en", 0.72
            assert allow_vad_fallback is True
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
    def fake_transcribe_window(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
    ):
        dur = len(audio_pcm) / 16000.0
        if dur < 0.2:
            return [], "unknown", 0.0
        return (
            [(0.1, 1.0, "Namaste world")],
            "hi",
            0.91,
        )

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", fake_transcribe_window)

    webm_bytes = _build_webm_opus_bytes(duration_sec=3.4, silent=False)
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
    1) Genuinely silent audio returns early without invoking Whisper or retrying.
    2) Intermediate windows (allow_vad_fallback=False) do NOT retry without VAD when stripped.
    3) Final windows (allow_vad_fallback=True) retry once without VAD when non-silent audio is stripped.
    4) Normal VAD pass uses threshold=0.3 and temperature=0.0 without running a second pass.
    5) StreamingTranscriptionSession passes allow_vad_fallback=is_final to transcribe_window.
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
    segs, lang, prob = silent_engine.transcribe_window(
        np.zeros(16000, dtype=np.float32),
        allow_vad_fallback=True,
    )
    assert segs == []
    assert lang == "unknown"
    assert prob == 0.0
    assert len(silent_model.calls) == 0

    audible_pcm = (0.05 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 1.5, 24000))).astype(np.float32)

    # 2. Intermediate window (allow_vad_fallback=False) must NOT retry without VAD
    interim_engine = SpeechEngine()
    interim_model = RecordingFakeModel(strip_vad=True)
    interim_engine._model = interim_model  # type: ignore[assignment]
    segs, lang, prob = interim_engine.transcribe_window(audible_pcm, allow_vad_fallback=False)
    assert len(interim_model.calls) == 1
    assert interim_model.calls[0]["vad_filter"] is True
    assert interim_model.calls[0]["temperature"] == 0.0
    assert segs == []

    # 3. Final window (allow_vad_fallback=True) retries once with vad_filter=False
    fallback_engine = SpeechEngine()
    fallback_model = RecordingFakeModel(strip_vad=True)
    fallback_engine._model = fallback_model  # type: ignore[assignment]
    segs, lang, prob = fallback_engine.transcribe_window(audible_pcm, allow_vad_fallback=True)
    assert len(fallback_model.calls) == 2
    assert fallback_model.calls[0]["vad_filter"] is True
    assert fallback_model.calls[0]["temperature"] == (0.0, 0.2)
    assert fallback_model.calls[0]["vad_parameters"] == {
        "threshold": 0.3,
        "min_silence_duration_ms": 400,
        "speech_pad_ms": 300,
    }
    assert fallback_model.calls[1]["vad_filter"] is False
    assert fallback_model.calls[1]["temperature"] == (0.0, 0.2)
    assert segs == [(0.0, 1.2, "Hello Render test")]
    assert lang == "en"

    # 4. Normal non-silent audio with surviving VAD does NOT retry even on final
    normal_engine = SpeechEngine()
    normal_model = RecordingFakeModel(strip_vad=False)
    normal_engine._model = normal_model  # type: ignore[assignment]
    segs, lang, prob = normal_engine.transcribe_window(audible_pcm, allow_vad_fallback=True)
    assert len(normal_model.calls) == 1
    assert normal_model.calls[0]["vad_filter"] is True
    assert normal_model.calls[0]["temperature"] == (0.0, 0.2)
    assert segs == [(0.0, 1.2, "Hello Render test")]

    # 5. Session caller enables fallback ONLY on final pass
    session_engine = SpeechEngine()
    session_model = RecordingFakeModel(strip_vad=True)
    session_engine._model = session_model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="en", engine=session_engine)
    session._pcm = audible_pcm.copy()

    interim_state = session.process_window(force=True, is_final=False)
    assert interim_state is not None
    assert interim_state.has_speech is False
    assert len(session_model.calls) == 1

    final_state = session.process_window(force=True, is_final=True)
    assert final_state is not None
    assert final_state.is_final is True
    assert final_state.full_text == "Hello Render test"
    assert len(session_model.calls) == 3  # 1 from interim + 2 (vad=True, vad=False) from final


def test_websocket_ping_pong_during_finalization_and_clean_close(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ping/pong works while final inference runs and final message precedes WS close."""
    import threading
    from app.api.routes import ws as ws_module

    _, token_data = register_and_get_headers(client, email="wspingfinal@example.com")
    token = token_data["access_token"]

    final_started = threading.Event()
    allow_final_finish = threading.Event()

    def controlled_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
    ):
        if allow_vad_fallback:
            final_started.set()
            assert allow_final_finish.wait(timeout=5.0)
            return [(0.0, 1.0, "Finalized after ping")], "en", 0.95
        return [], "unknown", 0.0

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", controlled_transcribe)
    webm_bytes = _build_webm_opus_bytes(duration_sec=1.2, silent=False)

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"

        ws.send_bytes(webm_bytes)
        ws.send_json({"type": "stop"})

        seen_finalizing = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "status" and msg.get("status") == "finalizing":
                seen_finalizing = True
                break
        assert seen_finalizing
        assert final_started.wait(timeout=2.0)

        # Heartbeat ping must receive pong even while final inference is still executing
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong == {"type": "pong"}

        # Let final inference complete and confirm final transcript arrives before clean close
        allow_final_finish.set()
        final_msg = ws.receive_json()
        assert final_msg["type"] == "final"
        assert final_msg["is_final"] is True
        assert "Finalized after ping" in final_msg["transcript"]

        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_resolve_auto_language_handles_unsupported_noise_and_primary() -> None:
    from app.services.speech_service import resolve_auto_language

    # 1. Low-confidence unsupported top guess ('hu'/'zh') with strong 'en'/'hi' runner-up recovers primary language
    lang, prob, confident = resolve_auto_language(
        top_lang="hu",
        top_prob=0.41,
        all_language_probs=[("hu", 0.41), ("en", 0.36), ("hi", 0.05)],
        audio_duration_sec=2.2,
    )
    assert lang == "en"
    assert prob == pytest.approx(0.36)
    assert confident is True

    # 2. Spoken Hindi split between Urdu ('ur') and Hindi ('hi') resolves to Hindi ('hi')
    lang, prob, confident = resolve_auto_language(
        top_lang="ur",
        top_prob=0.48,
        all_language_probs=[("ur", 0.48), ("hi", 0.26), ("en", 0.08)],
        audio_duration_sec=2.5,
    )
    assert lang == "hi"
    assert prob == pytest.approx(0.26)
    assert confident is True

    # 3. Noisy/indeterminate audio does NOT label noise as English ('en') or 'nn'
    lang, _, confident = resolve_auto_language(
        top_lang="nn",
        top_prob=0.62,
        all_language_probs=[("nn", 0.62), ("en", 0.14), ("cy", 0.04)],
        audio_duration_sec=4.0,
    )
    assert lang == "unknown"
    assert confident is False

    lang_sil, _, confident_sil = resolve_auto_language(
        top_lang="en",
        top_prob=0.33,
        all_language_probs=[("en", 0.33), ("nn", 0.18)],
        audio_duration_sec=1.9,
    )
    assert lang_sil == "unknown"
    assert confident_sil is False

    # 4. Genuinely high-confidence other language is preserved on adequate duration
    lang_es, prob_es, confident_es = resolve_auto_language(
        top_lang="es",
        top_prob=0.89,
        all_language_probs=[("es", 0.89), ("en", 0.03)],
        audio_duration_sec=3.2,
    )
    assert lang_es == "es"
    assert prob_es == pytest.approx(0.89)
    assert confident_es is True


def test_transcribe_window_auto_detect_and_explicit_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class NativeFakeModel:
        def __init__(self, detect_result) -> None:
            self.detect_calls: list[dict] = []
            self.transcribe_calls: list[dict] = []
            self.detect_result = detect_result

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_calls.append({"len": len(audio), "vad_filter": vad_filter})
            return self.detect_result

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            seg = SimpleNamespace(start=0.0, end=2.0, text=" Testing English recovery")
            return [seg], SimpleNamespace(
                language=kwargs.get("language") or "unknown",
                language_probability=0.85 if kwargs.get("language") else 0.0,
                duration_after_vad=2.0,
            )

    audible_pcm = (0.05 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 2.5, 40000))).astype(np.float32)

    # Mock Silero VAD returning one active speech chunk so native detect_language branch exercises deterministically
    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], [{"start": 0, "end": len(audio)}]),
    )

    # 1. Auto-detect overrides ambiguous 'hu' with 'en' BEFORE transcribe decoding
    auto_engine = SpeechEngine()
    auto_model = NativeFakeModel(("hu", 0.40, [("hu", 0.40), ("en", 0.35), ("hi", 0.05)]))
    auto_engine._model = auto_model  # type: ignore[assignment]
    segs, lang, prob = auto_engine.transcribe_window(audible_pcm, language_hint="auto")
    assert len(auto_model.detect_calls) == 1
    assert auto_model.transcribe_calls[0]["language"] == "en"
    assert auto_model.transcribe_calls[0]["initial_prompt"] is None
    assert lang == "en"
    assert segs == [(0.0, 2.0, "Testing English recovery")]

    # 2. Auto-detect recovers Hindi when unsupported top guess obscures Hindi
    hi_auto_model = NativeFakeModel(("zh", 0.42, [("zh", 0.42), ("hi", 0.40), ("en", 0.06)]))
    auto_engine._model = hi_auto_model  # type: ignore[assignment]
    _, lang_hi_rec, _ = auto_engine.transcribe_window(audible_pcm, language_hint="auto")
    assert hi_auto_model.transcribe_calls[0]["language"] == "hi"
    assert lang_hi_rec == "hi"

    # 3. Rejected unsupported / noisy predictions defer live decoding and use no
    #    language constraint on the final recovery pass.
    noisy_model = NativeFakeModel(("nn", 0.62, [("nn", 0.62), ("en", 0.14), ("cy", 0.04)]))
    auto_engine._model = noisy_model  # type: ignore[assignment]
    segs_n_mid, lang_n_mid, _ = auto_engine.transcribe_window(
        audible_pcm,
        language_hint="auto",
        allow_vad_fallback=False,
    )
    assert segs_n_mid == []
    assert lang_n_mid == "unknown"
    assert len(noisy_model.transcribe_calls) == 0

    segs_n_fin, lang_n_fin, _ = auto_engine.transcribe_window(
        audible_pcm,
        language_hint="auto",
        allow_vad_fallback=True,
    )
    assert segs_n_fin == [(0.0, 2.0, "Testing English recovery")]
    assert lang_n_fin == "unknown"
    assert len(noisy_model.transcribe_calls) == 1
    assert noisy_model.transcribe_calls[0]["language"] is None
    assert noisy_model.transcribe_calls[0]["initial_prompt"] is None

    # 4. An unsupported top guess can recover through moderate English evidence.
    weak_en_model = NativeFakeModel(("hu", 0.39, [("hu", 0.39), ("en", 0.36), ("hi", 0.04)]))
    auto_engine._model = weak_en_model  # type: ignore[assignment]
    segs_w, lang_w, _ = auto_engine.transcribe_window(
        audible_pcm,
        language_hint="auto",
        allow_vad_fallback=True,
    )
    assert weak_en_model.transcribe_calls[0]["language"] == "en"
    assert segs_w == [(0.0, 2.0, "Testing English recovery")]
    assert lang_w == "en"

    # 5. Explicit 'hi' skips detect_language completely
    explicit_engine = SpeechEngine()
    explicit_model = NativeFakeModel(("hu", 0.99, [("hu", 0.99)]))
    explicit_engine._model = explicit_model  # type: ignore[assignment]
    segs_hi, lang_hi, _ = explicit_engine.transcribe_window(audible_pcm, language_hint="hi")
    assert len(explicit_model.detect_calls) == 0
    assert explicit_model.transcribe_calls[0]["language"] == "hi"
    assert lang_hi == "hi"

    explicit_en_engine = SpeechEngine()
    explicit_en_model = NativeFakeModel(("hi", 0.99, [("hi", 0.99)]))
    explicit_en_engine._model = explicit_en_model  # type: ignore[assignment]
    _, lang_en, _ = explicit_en_engine.transcribe_window(audible_pcm, language_hint="en")
    assert len(explicit_en_model.detect_calls) == 0
    assert explicit_en_model.transcribe_calls[0]["language"] == "en"
    assert lang_en == "en"

    # 6. VAD-empty intermediate window returns immediately without calling detect_language or transcribe
    monkeypatch.setattr(speech_service, "get_speech_timestamps", lambda audio, opts: [])
    empty_vad_model = NativeFakeModel(("en", 0.33, [("en", 0.33)]))
    auto_engine._model = empty_vad_model  # type: ignore[assignment]
    segs_empty, lang_empty, _ = auto_engine.transcribe_window(
        audible_pcm,
        language_hint="auto",
        allow_vad_fallback=False,
    )
    assert segs_empty == []
    assert lang_empty == "unknown"
    assert len(empty_vad_model.detect_calls) == 0
    assert len(empty_vad_model.transcribe_calls) == 0


def test_english_audio_with_weak_hindi_probability_does_not_force_hindi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    class WeakHindiModel:
        def __init__(self) -> None:
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "en", 0.43, [("en", 0.43), ("hi", 0.28)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            if kwargs.get("language") == "hi":
                words = [
                    SimpleNamespace(start=0.0, end=0.9, word="\u0917\u0941\u0921", probability=0.31),
                    SimpleNamespace(start=1.0, end=1.8, word="\u092e\u0949\u0930\u094d\u0928\u093f\u0902\u0917", probability=0.29),
                ]
                text = "\u0917\u0941\u0921 \u092e\u0949\u0930\u094d\u0928\u093f\u0902\u0917"
            else:
                words = [
                    SimpleNamespace(start=0.0, end=0.9, word="Good", probability=0.96),
                    SimpleNamespace(start=1.0, end=1.8, word="morning", probability=0.97),
                ]
                text = "English audio words"
            return [SimpleNamespace(start=0.0, end=2.5, text=text, words=words)], SimpleNamespace(
                language="en", language_probability=0.95, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )

    model = WeakHindiModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    audio = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    segments, lang, _ = engine.transcribe_window(audio, language_hint="auto")

    # Faster-Whisper's VAD timestamp restoration sets the segment end from the
    # final aligned word, which is 1.8s in this fixture.
    assert segments == [(0.0, 1.8, "English audio words")]
    assert lang == "en"
    assert [call["language"] for call in model.transcribe_calls] == ["en", "hi"]
    assert model.transcribe_calls[0]["initial_prompt"] != _HINDI_SCRIPT_ANCHOR
    assert model.transcribe_calls[1]["initial_prompt"] == _HINDI_SCRIPT_ANCHOR

    monkeypatch.setattr(
        speech_service,
        "resolve_auto_language",
        lambda **kwargs: ("hi", 0.88, False),
    )
    weak_segments, weak_lang, _ = engine.transcribe_window(audio, language_hint="auto")
    assert weak_segments == [(0.0, 1.8, "English audio words")]
    assert weak_lang == "unknown"
    assert len(model.transcribe_calls) == 4
    assert [call["language"] for call in model.transcribe_calls[2:]] == ["en", "hi"]
    assert model.transcribe_calls[2]["initial_prompt"] is None
    assert model.transcribe_calls[3]["initial_prompt"] == _HINDI_SCRIPT_ANCHOR


@pytest.mark.parametrize(
    ("detect_result", "case_name"),
    [
        pytest.param(
            ("en", 0.45, [("en", 0.45), ("hi", 0.40)]),
            "Hindi at the beginning, English in the middle",
            id="hindi-then-english",
        ),
        pytest.param(
            ("en", 0.42, [("en", 0.42), ("hi", 0.38)]),
            "English at the beginning, Hindi at the end",
            id="english-then-hindi",
        ),
        pytest.param(
            ("hi", 0.38, [("hi", 0.38), ("en", 0.36), ("ur", 0.05)]),
            "multiple Hindi-English switches",
            id="multiple-switches",
        ),
        pytest.param(
            ("ur", 0.45, [("ur", 0.45), ("hi", 0.15), ("en", 0.29)]),
            "Urdu top guess with mixed Hindi-English support",
            id="mixed-support-under-related-top-label",
        ),
    ],
)
def test_auto_hinglish_windows_use_separate_language_candidates(
    monkeypatch: pytest.MonkeyPatch,
    detect_result: tuple[str, float, list[tuple[str, float]]],
    case_name: str,
) -> None:
    """Logic test: mixed probability profiles do not pin Whisper to either language."""
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class MixedWindowModel:
        def __init__(self) -> None:
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return detect_result

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            return [SimpleNamespace(start=0.0, end=2.5, text="Decoder policy probe")], SimpleNamespace(
                language="en", language_probability=0.9, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = MixedWindowModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]

    segments, _, _ = engine.transcribe_window(
        np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05,
        language_hint="auto",
    )

    assert segments == [(0.0, 2.5, "Decoder policy probe")], case_name
    assert model.transcribe_calls[0]["task"] == "transcribe"
    assert model.transcribe_calls[0]["language"] == "en"
    assert model.transcribe_calls[0]["initial_prompt"] is None
    assert model.transcribe_calls[0]["condition_on_previous_text"] is False
    assert model.transcribe_calls[0]["word_timestamps"] is True


@pytest.mark.parametrize(
    ("primary_words", "hindi_words", "expected"),
    [
        pytest.param(
            [
                ("aaj", 0.00, 0.30, 0.66),
                ("we", 0.32, 0.50, 0.96),
                ("are", 0.52, 0.70, 0.96),
                ("testing", 0.72, 1.05, 0.94),
                ("the", 1.07, 1.18, 0.93),
                ("live", 1.20, 1.45, 0.91),
                ("transcription", 1.47, 1.98, 0.92),
                ("application", 2.00, 2.60, 0.97),
                ("aur", 2.63, 2.88, 0.62),
                ("iska", 2.90, 3.18, 0.60),
                ("dashboard.", 3.20, 3.65, 0.97),
            ],
            [
                ("आज", 0.00, 0.30, 0.88),
                ("वी", 0.32, 0.50, 0.72),
                ("आर", 0.52, 0.70, 0.72),
                ("टेस्टिंग", 0.72, 1.05, 0.76),
                ("द", 1.07, 1.18, 0.72),
                ("लाइव", 1.20, 1.45, 0.71),
                ("ट्रांसक्रिप्शन", 1.47, 1.98, 0.75),
                ("एप्लिकेशन", 2.00, 2.60, 0.73),
                ("और", 2.63, 2.88, 0.89),
                ("इसका", 2.90, 3.18, 0.87),
                ("डैशबोर्ड.", 3.20, 3.65, 0.74),
            ],
            "आज we are testing the live transcription application और इसका dashboard.",
            id="hindi-english-hindi-with-technical-terms",
        ),
        pytest.param(
            [
                ("Good", 0.00, 0.25, 0.98),
                ("morning,", 0.27, 0.62, 0.97),
                ("we", 0.65, 0.82, 0.97),
                ("will", 0.84, 1.05, 0.96),
                ("review", 1.07, 1.40, 0.95),
                ("dashboard", 1.42, 1.95, 0.97),
                ("aaj", 1.98, 2.26, 0.61),
                ("hum", 2.28, 2.52, 0.55),
                ("meeting", 2.54, 2.98, 0.96),
                ("start", 3.00, 3.35, 0.96),
                ("karenge.", 3.37, 3.75, 0.58),
            ],
            [
                ("गुड", 0.00, 0.25, 0.68),
                ("मॉर्निंग,", 0.27, 0.62, 0.68),
                ("वी", 0.65, 0.82, 0.68),
                ("विल", 0.84, 1.05, 0.68),
                ("रिव्यू", 1.07, 1.40, 0.68),
                ("डैशबोर्ड", 1.42, 1.95, 0.68),
                ("आज", 1.98, 2.26, 0.88),
                ("हम", 2.28, 2.52, 0.86),
                ("मीटिंग", 2.54, 2.98, 0.72),
                ("स्टार्ट", 3.00, 3.35, 0.70),
                ("करेंगे.", 3.37, 3.75, 0.87),
            ],
            "Good morning, we will review dashboard आज हम meeting start करेंगे.",
            id="english-first-hindi-at-end",
        ),
        pytest.param(
            [
                ("aaj", 0.00, 0.28, 0.60),
                ("we", 0.30, 0.48, 0.96),
                ("need", 0.50, 0.78, 0.96),
                ("to", 0.80, 0.91, 0.96),
                ("update", 0.93, 1.28, 0.97),
                ("settings", 1.30, 1.70, 0.97),
                ("aur", 1.72, 1.96, 0.59),
                ("phir", 1.98, 2.24, 0.58),
                ("test", 2.26, 2.55, 0.97),
                ("karna", 2.57, 2.90, 0.58),
                ("hai", 2.92, 3.10, 0.56),
                ("before", 3.12, 3.40, 0.97),
                ("deployment.", 3.42, 3.92, 0.97),
            ],
            [
                ("आज", 0.00, 0.28, 0.88),
                ("वी", 0.30, 0.48, 0.68),
                ("नीड", 0.50, 0.78, 0.68),
                ("टू", 0.80, 0.91, 0.68),
                ("अपडेट", 0.93, 1.28, 0.70),
                ("सेटिंग्स", 1.30, 1.70, 0.70),
                ("और", 1.72, 1.96, 0.88),
                ("फिर", 1.98, 2.24, 0.88),
                ("टेस्ट", 2.26, 2.55, 0.70),
                ("करना", 2.57, 2.90, 0.87),
                ("है", 2.92, 3.10, 0.87),
                ("बिफोर", 3.12, 3.40, 0.68),
                ("डिप्लॉयमेंट.", 3.42, 3.92, 0.68),
            ],
            "आज we need to update settings और फिर test करना है before deployment.",
            id="multiple-language-switches",
        ),
        pytest.param(
            [
                ("Please", 0.00, 0.32, 0.97),
                ("join", 0.34, 0.62, 0.97),
                ("the", 0.64, 0.75, 0.95),
                ("meeting,", 0.77, 1.20, 0.97),
                ("doston.", 1.22, 1.58, 0.57),
            ],
            [
                ("प्लीज़", 0.00, 0.32, 0.65),
                ("जॉइन", 0.34, 0.62, 0.65),
                ("द", 0.64, 0.75, 0.65),
                ("मीटिंग,", 0.77, 1.20, 0.70),
                ("दोस्तों.", 1.22, 1.58, 0.88),
            ],
            "Please join the meeting, दोस्तों.",
            id="hindi-word-in-english-sentence",
        ),
        pytest.param(
            [
                ("hum", 0.00, 0.28, 0.59),
                ("dashboard", 0.30, 0.76, 0.97),
                ("par", 0.78, 1.02, 0.58),
                ("settings", 1.04, 1.43, 0.96),
                ("update", 1.45, 1.80, 0.97),
                ("karenge.", 1.82, 2.20, 0.60),
            ],
            [
                ("हम", 0.00, 0.28, 0.88),
                ("डैशबोर्ड", 0.30, 0.76, 0.72),
                ("पर", 0.78, 1.02, 0.88),
                ("सेटिंग्स", 1.04, 1.43, 0.71),
                ("अपडेट", 1.45, 1.80, 0.72),
                ("करेंगे.", 1.82, 2.20, 0.89),
            ],
            "हम dashboard पर settings update करेंगे.",
            id="english-technical-terms-in-hindi-sentence",
        ),
    ],
)
def test_auto_mixed_decode_fuses_script_candidates_by_word_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    primary_words: list[tuple[str, float, float, float]],
    hindi_words: list[tuple[str, float, float, float]],
    expected: str,
) -> None:
    """Logic test for script-aware fusion; mocked words do not prove acoustic accuracy."""
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    def make_segment(words: list[tuple[str, float, float, float]]):
        word_objects = [
            SimpleNamespace(start=start, end=end, word=text, probability=probability)
            for text, start, end, probability in words
        ]
        phrase = " ".join(text for text, _, _, _ in words)
        return [
            SimpleNamespace(
                start=words[0][1],
                end=words[-1][2],
                text=phrase,
                words=word_objects,
            )
        ]

    class DualHypothesisModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.audio_inputs: list[np.ndarray] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "en", 0.58, [("en", 0.58), ("hi", 0.31), ("ur", 0.02)]

        def transcribe(self, audio_pcm, **kwargs):
            self.calls.append(kwargs)
            self.audio_inputs.append(audio_pcm)
            chosen_words = hindi_words if kwargs.get("language") == "hi" else primary_words
            duration = len(audio_pcm) / 16000.0
            return make_segment(chosen_words), SimpleNamespace(
                language="en",
                language_probability=0.9,
                duration_after_vad=min(duration, 5.0),
            )

    vad_calls: list[tuple[int, float]] = []

    def fake_vad(audio, opts):
        vad_calls.append((len(audio), opts.max_speech_duration_s))
        return [{"start": 0, "end": len(audio)}]

    monkeypatch.setattr(speech_service, "get_speech_timestamps", fake_vad)
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = DualHypothesisModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]

    segments, _, _ = engine.transcribe_window(
        np.ones(int(5.0 * 16000), dtype=np.float32) * 0.05,
        language_hint="auto",
    )

    assert " ".join(text for _, _, text in segments) == expected
    assert [call["language"] for call in model.calls] == ["en", "hi"]
    assert model.calls[0]["initial_prompt"] is None
    assert model.calls[1]["initial_prompt"] == _HINDI_SCRIPT_ANCHOR
    assert vad_calls == [(int(5.0 * 16000), float("inf"))]
    assert all(call["vad_filter"] is False for call in model.calls)
    assert not any("clip_timestamps" in call for call in model.calls)
    assert model.audio_inputs[0] is model.audio_inputs[1]
    assert all(call["task"] == "transcribe" for call in model.calls)
    assert all(call["condition_on_previous_text"] is False for call in model.calls)
    assert all(call["word_timestamps"] is True for call in model.calls)


def test_mixed_script_merge_recovers_confident_hindi_transliteration_only() -> None:
    """Logic test: candidate script confidence can recover Hindi without overwriting English terms."""
    from app.services.speech_service import _merge_mixed_hypothesis_words

    selected, changed = _merge_mixed_hypothesis_words(
        [
            (0.0, 0.35, "aaj", 0.96),
            (0.5, 1.0, "dashboard", 0.97),
        ],
        [
            (0.0, 0.35, "\u0906\u091c", 0.82),
            (0.5, 1.0, "\u0921\u0948\u0936\u092c\u094b\u0930\u094d\u0921", 0.74),
        ],
    )

    assert changed is True
    assert [word[2] for word in selected] == ["\u0906\u091c", "dashboard"]


def test_stream_audio_decode_is_throttled_and_final_decode_flushes_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logic test: growing WebM prefixes are not reparsed per chunk and finalization flushes pending bytes."""
    import time

    from app.services import speech_service
    from app.core.config import settings

    decode_calls: list[tuple[bytes, bool]] = []

    def fake_decode(raw_bytes: bytes, is_final: bool = False) -> np.ndarray:
        decode_calls.append((raw_bytes, is_final))
        return np.full(160, 0.05, dtype=np.float32)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", fake_decode)
    session = StreamingTranscriptionSession(language_hint="auto")
    session.last_transcribed_audio_sec = 3.0

    first_chunk = b"x" * 1000
    second_chunk = b"y" * 100
    final_tail = b"z" * 10
    session.append_audio_chunk(first_chunk)
    assert session.should_decode_accumulated_audio() is True
    session.decode_accumulated_audio(is_final=False)
    assert len(decode_calls) == 1

    session.append_audio_chunk(second_chunk)
    assert session.should_decode_accumulated_audio() is False

    session._last_decode_monotonic = (
        time.monotonic() - settings.STREAM_INFERENCE_INTERVAL_SEC - 0.01
    )
    assert session.should_decode_accumulated_audio() is True
    session.decode_accumulated_audio(is_final=False)
    assert len(decode_calls) == 2

    session.append_audio_chunk(final_tail)
    assert session.should_decode_accumulated_audio() is False
    session.decode_accumulated_audio(is_final=True)
    assert len(decode_calls) == 3
    assert decode_calls[-1] == (first_chunk + second_chunk + final_tail, True)


def test_final_decode_skips_reparsing_an_unchanged_audio_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logic test: Stop marks already-decoded bytes final without a duplicate container decode."""
    from app.services import speech_service

    decode_calls: list[tuple[bytes, bool]] = []

    def fake_decode(raw_bytes: bytes, is_final: bool = False) -> np.ndarray:
        decode_calls.append((raw_bytes, is_final))
        return np.full(3 * 16000, 0.05, dtype=np.float32)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", fake_decode)
    session = StreamingTranscriptionSession(language_hint="auto")
    raw_audio = b"complete-container-buffer"
    session.append_audio_chunk(raw_audio)

    session.decode_accumulated_audio(is_final=False)
    assert len(decode_calls) == 1
    assert session.decode_accumulated_audio(is_final=True) == pytest.approx(3.0)

    assert decode_calls == [(raw_audio, False)]
    assert session._decoded_final is True
    assert session.finalization_audio_progress() == (len(raw_audio), len(raw_audio), 3.0)


def test_final_mixed_audio_tail_keeps_hindi_script_without_duplicate_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logic test for dual-hypothesis finalization; no acoustic accuracy claim."""
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class MixedTailModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.audio_inputs: list[np.ndarray] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "en", 0.58, [("en", 0.58), ("hi", 0.31)]

        def transcribe(self, audio_pcm, **kwargs):
            self.calls.append(kwargs)
            self.audio_inputs.append(audio_pcm)
            source = (
                [("आज", 0.0, 0.32, 0.90), ("वी", 0.35, 0.58, 0.7), ("आर", 0.60, 0.86, 0.7), ("टेस्टिंग.", 0.88, 1.40, 0.72)]
                if kwargs.get("language") == "hi"
                else [("aaj", 0.0, 0.32, 0.58), ("we", 0.35, 0.58, 0.96), ("are", 0.60, 0.86, 0.96), ("testing.", 0.88, 1.40, 0.96)]
            )
            words = [
                SimpleNamespace(start=start, end=end, word=text, probability=probability)
                for text, start, end, probability in source
            ]
            return [
                SimpleNamespace(
                    start=0.0,
                    end=1.4,
                    text=" ".join(item[0] for item in source),
                    words=words,
                )
            ], SimpleNamespace(language="en", language_probability=0.9, duration_after_vad=3.0)

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = MixedTailModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="auto", engine=engine)
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    update = session.process_window(force=True, is_final=True)

    assert update is not None
    assert update.full_text == "आज we are testing."
    assert update.language == "hi-en"
    assert [call["language"] for call in model.calls] == ["en", "hi"]
    assert all(call["vad_filter"] is False for call in model.calls)
    assert model.audio_inputs[0] is model.audio_inputs[1]
    assert all(call["word_timestamps"] is True for call in model.calls)


def test_english_only_auto_detect_keeps_english_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class EnglishModel:
        def __init__(self) -> None:
            self.transcribe_kwargs: dict = {}

        def detect_language(self, audio=None, vad_filter=False):
            return "en", 0.88, [("en", 0.88), ("hi", 0.02)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_kwargs = kwargs
            return [SimpleNamespace(start=0.0, end=2.5, text="Good morning everyone")], SimpleNamespace(
                language="en", language_probability=0.9, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = EnglishModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]

    segments, lang, _ = engine.transcribe_window(
        np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05,
        language_hint="auto",
    )

    assert segments == [(0.0, 2.5, "Good morning everyone")]
    assert lang == "en"
    assert model.transcribe_kwargs["language"] == "en"
    assert model.transcribe_kwargs["initial_prompt"] is None


def test_auto_language_choice_adapts_across_longer_recording_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Logic test: a confirmed English opener does not force mixed or Hindi tail windows."""
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    class WindowSequenceModel:
        def __init__(self) -> None:
            self.results = [
                ("en", 0.88, [("en", 0.88), ("hi", 0.03)]),
                ("en", 0.44, [("en", 0.44), ("hi", 0.40)]),
                ("hi", 0.82, [("hi", 0.82), ("en", 0.05)]),
            ]
            self.detect_calls = 0
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_calls += 1
            return self.results.pop(0)

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            return [SimpleNamespace(start=0.0, end=2.5, text="Window probe")], SimpleNamespace(
                language="en", language_probability=0.9, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = WindowSequenceModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    audio_windows = [
        np.ones(int(seconds * 16000), dtype=np.float32) * 0.05
        for seconds in (8.0, 11.0, 7.0)
    ]

    engine.transcribe_window(audio_windows[0], language_hint="auto")
    engine.transcribe_window(audio_windows[1], language_hint="auto", session_prior_lang="en")
    engine.transcribe_window(audio_windows[2], language_hint="auto", session_prior_lang="en")

    assert model.detect_calls == 3
    assert model.transcribe_calls[0]["language"] == "en"
    assert model.transcribe_calls[1]["language"] == "en"
    assert model.transcribe_calls[1]["initial_prompt"] is None
    assert model.transcribe_calls[2]["language"] == "hi"


def test_ambiguous_auto_final_decode_uses_language_neutral_without_hindi_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class AmbiguousModel:
        def __init__(self) -> None:
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "ur", 0.40, [("ur", 0.40), ("hi", 0.28), ("en", 0.20)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            return [SimpleNamespace(start=0.0, end=2.5, text="Usable uncertain transcript")], SimpleNamespace(
                language="unknown", language_probability=0.0, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = AmbiguousModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    audio = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    segments, lang, _ = engine.transcribe_window(
        audio,
        language_hint="auto",
        allow_vad_fallback=True,
    )

    assert segments == [(0.0, 2.5, "Usable uncertain transcript")]
    assert lang == "unknown"
    assert model.transcribe_calls[0]["language"] is None
    assert model.transcribe_calls[0]["initial_prompt"] is None


def test_uncertain_devanagari_decode_does_not_promote_session_to_hindi(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    class UncertainHindiModel:
        def __init__(self) -> None:
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "hi", 0.42, [("hi", 0.42), ("en", 0.18)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            if kwargs.get("language") == "hi":
                words = [
                    SimpleNamespace(start=0.0, end=1.1, word="\u0928\u092e\u0938\u094d\u0924\u0947", probability=0.88),
                    SimpleNamespace(start=1.2, end=2.0, word="\u0926\u094b\u0938\u094d\u0924", probability=0.86),
                ]
                text = "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924"
            else:
                words = [
                    SimpleNamespace(start=0.0, end=1.1, word="namaste", probability=0.55),
                    SimpleNamespace(start=1.2, end=2.0, word="dost", probability=0.52),
                ]
                text = "namaste dost"
            return [SimpleNamespace(start=0.0, end=2.0, text=text, words=words)], SimpleNamespace(
                language="en", language_probability=0.42, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = UncertainHindiModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="auto", engine=engine)
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    update = session.process_window(force=True, is_final=False)

    assert update is not None
    assert update.full_text == "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924"
    assert update.language == "auto"
    assert session.lang_counts == {}
    assert session.last_language == "auto"
    assert session.prev_hypothesis_lang == "hi"
    assert [call["language"] for call in model.transcribe_calls] == ["en", "hi"]
    assert model.transcribe_calls[0]["initial_prompt"] is None
    assert model.transcribe_calls[1]["initial_prompt"] == _HINDI_SCRIPT_ANCHOR


def test_finalization_keeps_usable_text_when_auto_language_is_uncertain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class UncertainFinalModel:
        def __init__(self) -> None:
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return "ur", 0.40, [("ur", 0.40), ("hi", 0.28), ("en", 0.20)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            return [SimpleNamespace(start=0.0, end=2.5, text="Usable final transcript")], SimpleNamespace(
                language="unknown", language_probability=0.0, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = UncertainFinalModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="auto", engine=engine)
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    update = session.process_window(force=True, is_final=True)

    assert update is not None
    assert update.is_final is True
    assert update.full_text == "Usable final transcript"
    assert update.language == "auto"
    assert session.lang_counts == {}
    assert model.transcribe_calls[0]["language"] is None
    assert model.transcribe_calls[0]["initial_prompt"] is None


def test_uncertain_intermediate_does_not_lock_session_and_strong_english_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine, resolve_auto_language

    class SequenceModel:
        def __init__(self) -> None:
            self.results = [
                ("hi", 0.42, [("hi", 0.42), ("en", 0.18)]),
                ("en", 0.82, [("en", 0.82), ("hi", 0.04)]),
                ("en", 0.82, [("en", 0.82), ("hi", 0.04)]),
            ]
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            return self.results.pop(0)

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            if len(self.transcribe_calls) == 1:
                return [SimpleNamespace(start=0.0, end=1.2, text="\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924")], SimpleNamespace(
                    language="hi", language_probability=0.42, duration_after_vad=2.5
                )
            return [SimpleNamespace(start=0.0, end=4.0, text="Clear English words")], SimpleNamespace(
                language="en", language_probability=0.9, duration_after_vad=4.0
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )

    model = SequenceModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="auto", engine=engine)
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    uncertain_update = session.process_window(force=True, is_final=False)

    assert uncertain_update is not None
    assert uncertain_update.full_text == "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924"
    assert uncertain_update.language == "auto"
    assert session.lang_counts == {}
    assert session.last_language == "auto"
    assert model.transcribe_calls[0]["language"] == "en"
    assert "session_prior_lang" not in model.transcribe_calls[0]
    assert model.transcribe_calls[0]["initial_prompt"] is None

    session._pcm = np.ones(int(5.0 * 16000), dtype=np.float32) * 0.05
    english_update = session.process_window(force=True, is_final=False)

    assert english_update is not None
    assert model.transcribe_calls[1]["language"] == "en"
    assert session.lang_counts == {"en": 1}
    assert session.last_language == "en"
    assert "session_prior_lang" not in model.transcribe_calls[1]

    final_update = session.process_window(force=True, is_final=True)
    assert final_update is not None
    assert "Clear English words" in final_update.full_text
    assert "\u0928\u092e\u0938\u094d\u0924\u0947" in final_update.full_text
    assert final_update.language == "hi-en"

    prior_overridden, _, _ = resolve_auto_language(
        top_lang="en",
        top_prob=0.68,
        all_language_probs=[("en", 0.68), ("hi", 0.20)],
        audio_duration_sec=3.0,
        session_prior_lang="hi",
    )
    assert prior_overridden == "en"


def test_auto_detect_waits_for_three_seconds_and_two_seconds_of_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    class WindowCounter:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_window(self, **kwargs):
            self.calls += 1
            return [(0.0, 2.0, "English words")], "en", 0.9

    window_counter = WindowCounter()
    session = StreamingTranscriptionSession(language_hint="auto", engine=window_counter)  # type: ignore[arg-type]
    session._pcm = np.ones(int(2.99 * 16000), dtype=np.float32) * 0.05
    assert session.should_run_inference() is False
    assert session.process_window(force=True, is_final=False) is None
    assert window_counter.calls == 0
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05
    assert session.should_run_inference() is True
    assert session.process_window(force=True, is_final=False) is not None
    assert window_counter.calls == 1

    class DetectionCounter:
        def __init__(self) -> None:
            self.detect_calls = 0

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_calls += 1
            return "en", 0.8, [("en", 0.8)]

        def transcribe(self, audio_pcm, **kwargs):
            raise AssertionError("transcribe should wait for enough usable speech")

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": int(1.5 * 16000)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio[: int(1.5 * 16000)]], chunks),
    )
    model = DetectionCounter()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]

    segments, lang, _ = engine.transcribe_window(
        np.ones(int(6.0 * 16000), dtype=np.float32) * 0.05,
        language_hint="auto",
        allow_vad_fallback=False,
    )

    assert segments == []
    assert lang == "unknown"
    assert model.detect_calls == 0


def test_explicit_hindi_mode_keeps_hindi_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    class HindiModel:
        def __init__(self) -> None:
            self.detect_calls = 0
            self.transcribe_kwargs: dict = {}

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_calls += 1
            return "en", 0.99, [("en", 0.99)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_kwargs = kwargs
            return [SimpleNamespace(start=0.0, end=2.5, text="\u0928\u092e\u0938\u094d\u0924\u0947")], SimpleNamespace(
                language="hi", language_probability=0.9, duration_after_vad=2.5
            )

    model = HindiModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]
    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    audio = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    segments, lang, _ = engine.transcribe_window(audio, language_hint="hi")

    assert model.detect_calls == 0
    assert model.transcribe_kwargs["language"] == "hi"
    assert model.transcribe_kwargs["initial_prompt"] == _HINDI_SCRIPT_ANCHOR
    assert lang == "hi"
    assert segments[0][2] == "\u0928\u092e\u0938\u094d\u0924\u0947"


def test_genuine_auto_hindi_still_returns_devanagari(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import _HINDI_SCRIPT_ANCHOR, SpeechEngine

    class HindiModel:
        def __init__(self) -> None:
            self.transcribe_kwargs: dict = {}

        def detect_language(self, audio=None, vad_filter=False):
            return "hi", 0.88, [("hi", 0.88), ("en", 0.05)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_kwargs = kwargs
            return [SimpleNamespace(start=0.0, end=2.5, text="\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924")], SimpleNamespace(
                language="hi", language_probability=0.9, duration_after_vad=2.5
            )

    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], chunks),
    )
    model = HindiModel()
    engine = SpeechEngine()
    engine._model = model  # type: ignore[assignment]

    segments, lang, _ = engine.transcribe_window(
        np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05,
        language_hint="auto",
    )

    assert lang == "hi"
    assert model.transcribe_kwargs["initial_prompt"] == _HINDI_SCRIPT_ANCHOR
    assert segments[0][2] == "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u094b\u0938\u094d\u0924"


@pytest.mark.parametrize(
    "mixed_text",
    [
        "आज we are testing the live transcription application और इसका dashboard.",
        "Good morning, we are testing the application आज इसका dashboard देखेंगे.",
        "आज we are testing the application, फिर Hindi में आगे बढ़ेंगे, and we will finish now.",
    ],
    ids=["hindi-start", "hindi-at-end", "multiple-switches"],
)
def test_mixed_hindi_english_transcription_stays_mixed(mixed_text: str) -> None:
    """Logic test: preserves script and classifies model output; it does not test speech accuracy."""
    class MixedEngine:
        def transcribe_window(self, **kwargs):
            return [(0.0, 2.0, mixed_text)], "hi", 0.88

    session = StreamingTranscriptionSession(language_hint="auto", engine=MixedEngine())  # type: ignore[arg-type]
    session._pcm = np.ones(int(3.0 * 16000), dtype=np.float32) * 0.05

    update = session.process_window(force=True, is_final=True)

    assert update is not None
    assert update.full_text == mixed_text
    assert update.language == "hi-en"


def test_hinglish_overlap_dedup_keeps_both_scripts_without_duplicate_words() -> None:
    from app.services.speech_service import _deduplicate_overlap_prefix

    confirmed = "आज we are testing the live transcription"
    repeated_window = "live transcription application और इसका dashboard."

    assert _deduplicate_overlap_prefix(confirmed, repeated_window) == "application और इसका dashboard."


def test_long_recording_decode_skip_and_bounded_window_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import speech_service

    decode_calls = {"count": 0}
    real_decoder = speech_service.decode_audio_bytes_to_pcm16k

    def counting_decoder(raw_bytes: bytes, is_final: bool = False):
        decode_calls["count"] += 1
        return real_decoder(raw_bytes, is_final=is_final)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", counting_decoder)

    webm = _build_webm_opus_bytes(duration_sec=1.5, silent=False)

    class LongMonologueEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback: bool = False,
            session_prior_lang: str | None = None,
        ):
            self.calls += 1
            dur = len(audio_pcm) / 16000.0
            if not allow_vad_fallback:
                if self.calls == 1:
                    # 12s anchor pass
                    return ([(0.0, 11.8, "One two three four five six.")], "en", 0.91)
                if self.calls == 2:
                    # 24s continuous single-segment window (verified against 12s anchor)
                    return (
                        [(0.0, 23.5, "One two three four five six. Seven eight nine ten.")],
                        "en",
                        0.92,
                    )
                # Pass 3 starts from retained overlap (window_start_sec = 9.0s -> re-hears 'five six.')
                return (
                    [(0.0, 18.0, "five six. Seven eight nine ten eleven twelve.")],
                    "en",
                    0.92,
                )
            # Final tail pass from window_start_sec=9.0s preserves trailing words without duplication
            return (
                [(0.0, dur, "five six. Seven eight nine ten eleven twelve thirteen fourteen.")],
                "en",
                0.94,
            )

    session = StreamingTranscriptionSession(engine=LongMonologueEngine())  # type: ignore[arg-type]
    session.append_audio_chunk(webm)
    session.decode_accumulated_audio(is_final=False)
    assert decode_calls["count"] == 1

    # Duplicate non-final decode with unchanged bytes must be O(1) skipped
    session.decode_accumulated_audio(is_final=False)
    assert decode_calls["count"] == 1

    # Pass 1 (12s) records verified anchor without advancing window blindly
    session._pcm = np.ones(int(12.0 * 16000), dtype=np.float32) * 0.05
    u1 = session.process_window(force=True, is_final=False)
    assert u1 is not None
    assert session.window_start_sec == 0.0

    # Pass 2 (24s > 22s) commits stabilized anchor prefix and retains 3.0s audio overlap (12.0 - 3.0 = 9.0s)
    session._pcm = np.ones(int(24.0 * 16000), dtype=np.float32) * 0.05
    mid_state = session.process_window(force=True, is_final=False)
    assert mid_state is not None
    assert session.window_start_sec == pytest.approx(9.0)
    assert mid_state.confirmed_text == "One two three four five"
    assert mid_state.interim_text == "six. Seven eight nine ten."

    # Pass 3 (28s) re-hears overlap starting with 'five six.' -> deduplicates 'five' cleanly
    session._pcm = np.ones(int(28.0 * 16000), dtype=np.float32) * 0.05
    u3 = session.process_window(force=True, is_final=False)
    assert u3 is not None
    assert u3.interim_text == "six. Seven eight nine ten eleven twelve."

    # Adaptive interval increases past 45s so long recordings do not over-trigger inference
    session.last_transcribed_audio_sec = 46.0
    session._pcm = np.ones(int(48.0 * 16000), dtype=np.float32) * 0.05
    assert session.should_run_inference() is False

    # Final pass preserves all trailing words with zero duplicated boundary tokens
    session.append_audio_chunk(b"\x00")
    final_state = session.process_window(force=True, is_final=True)
    assert final_state is not None
    assert final_state.is_final is True
    assert final_state.full_text == (
        "One two three four five six. Seven eight nine ten eleven twelve thirteen fourteen."
    )


def test_word_timestamp_monologue_split_and_hindi_overlap_dedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine, _deduplicate_overlap_prefix

    # Verify Devanagari matras are preserved cleanly during overlap deduplication
    assert (
        _deduplicate_overlap_prefix(
            "आज हम लाइव टेस्ट",
            "लाइव टेस्ट कर रहे हैं।",
        )
        == "कर रहे हैं।"
    )

    class WordTimestampModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def transcribe(self, audio_pcm, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("word_timestamps"):
                words = [
                    SimpleNamespace(start=1.0, end=2.0, word=" Alpha"),
                    SimpleNamespace(start=2.1, end=3.5, word=" beta"),
                    SimpleNamespace(start=3.6, end=5.0, word=" gamma."),
                    SimpleNamespace(start=17.5, end=18.5, word=" Delta"),
                    SimpleNamespace(start=18.6, end=19.8, word=" epsilon"),
                    SimpleNamespace(start=21.2, end=22.0, word=" zeta"),
                    SimpleNamespace(start=22.1, end=23.2, word=" eta"),
                ]
                seg = SimpleNamespace(
                    start=1.0,
                    end=23.2,
                    text=" Alpha beta gamma. Delta epsilon zeta eta",
                    words=words,
                )
                return [seg], SimpleNamespace(
                    language="en",
                    language_probability=0.95,
                    duration_after_vad=22.2,
                )
            # Final window starts from word_end (19.8) - 0.6 = 19.2s, re-hearing 'epsilon'
            seg = SimpleNamespace(start=0.1, end=5.5, text="epsilon zeta eta theta final.", words=None)
            return [seg], SimpleNamespace(
                language="en",
                language_probability=0.96,
                duration_after_vad=5.4,
            )

    engine = SpeechEngine()
    wt_model = WordTimestampModel()
    engine._model = wt_model  # type: ignore[assignment]
    session = StreamingTranscriptionSession(language_hint="en", engine=engine)

    # First pass at 24s uses word_timestamps=True and stops safely at word_end <= 21.0 (word 'epsilon' end=19.8)
    session._pcm = np.ones(int(24.0 * 16000), dtype=np.float32) * 0.05
    u_mid = session.process_window(force=True, is_final=False)
    assert u_mid is not None
    assert wt_model.calls[0]["word_timestamps"] is True
    assert session.window_start_sec == pytest.approx(19.2)
    assert u_mid.confirmed_text == "Alpha beta gamma. Delta epsilon"

    # Final pass preserves trailing words without duplicating 'epsilon'
    session._pcm = np.ones(int(26.0 * 16000), dtype=np.float32) * 0.05
    u_fin = session.process_window(force=True, is_final=True)
    assert u_fin is not None
    assert u_fin.full_text == "Alpha beta gamma. Delta epsilon zeta eta theta final."

    # Verify session NEVER advances window blindly without verified boundary or word timestamps
    class UnanchoredEngine:
        def transcribe_window(self, audio_pcm, language_hint=None, initial_prompt=None, beam_size=1, allow_vad_fallback=False):
            return [(0.0, 23.5, "Unverified long single segment text here today")], "en", 0.9

    safe_sess = StreamingTranscriptionSession(engine=UnanchoredEngine())  # type: ignore[arg-type]
    safe_sess._pcm = np.ones(int(24.0 * 16000), dtype=np.float32) * 0.05
    safe_state = safe_sess.process_window(force=True, is_final=False)
    assert safe_state is not None
    assert safe_sess.window_start_sec == 0.0
    assert safe_state.confirmed_text == ""


def test_websocket_skips_redundant_decode_while_inferring_and_finalizes_tail(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from app.api.routes import ws as ws_module
    from app.services import speech_service

    _, token_data = register_and_get_headers(client, email="wsopt@example.com")
    token = token_data["access_token"]

    decode_calls = {"count": 0}
    real_decoder = speech_service.decode_audio_bytes_to_pcm16k

    def counting_decoder(raw_bytes: bytes, is_final: bool = False):
        decode_calls["count"] += 1
        return real_decoder(raw_bytes, is_final=is_final)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", counting_decoder)

    infer_started = threading.Event()
    allow_infer_finish = threading.Event()
    inference_calls: list[bool] = []

    def controlled_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
        session_prior_lang: str | None = None,
    ):
        inference_calls.append(allow_vad_fallback)
        if not allow_vad_fallback:
            infer_started.set()
            assert allow_infer_finish.wait(timeout=5.0)
            return [(0.0, 1.5, "Initial part")], "en", 0.9
        return [(0.1, 2.0, "Initial part trailing words")], "en", 0.94

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", controlled_transcribe)

    webm_bytes = _build_webm_opus_bytes(duration_sec=4.6, silent=False)
    first_chunk_end = (len(webm_bytes) * 7) // 10
    tail_step = (len(webm_bytes) - first_chunk_end) // 3

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"

        # First ~3.2s triggers the 3-second Auto-Detect streaming pass
        ws.send_bytes(webm_bytes[:first_chunk_end])
        assert infer_started.wait(timeout=3.0)
        decodes_during_busy_start = decode_calls["count"]

        # Send 3 trailing chunks + ping while Whisper inference is busy;
        # redundant PyAV decodes must be skipped until inference completes.
        ws.send_bytes(webm_bytes[first_chunk_end : first_chunk_end + tail_step])
        ws.send_bytes(webm_bytes[first_chunk_end + tail_step : first_chunk_end + 2 * tail_step])
        ws.send_bytes(webm_bytes[first_chunk_end + 2 * tail_step :])
        ws.send_json({"type": "ping"})

        seen_pong = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "pong":
                seen_pong = True
                break
        assert seen_pong
        assert decode_calls["count"] == decodes_during_busy_start

        # Finish intermediate inference and stop; trailing chunks must all decode and finalize cleanly
        allow_infer_finish.set()
        ws.send_json({"type": "stop"})

        final_msg = None
        for _ in range(6):
            msg = ws.receive_json()
            if msg.get("type") == "final":
                final_msg = msg
                break
        assert final_msg is not None
        assert final_msg["is_final"] is True
        assert final_msg["duration"] >= 4.0
        assert "trailing words" in final_msg["transcript"]
        assert inference_calls == [False, True]
        assert decodes_during_busy_start + 1 <= decode_calls["count"] <= decodes_during_busy_start + 2


def test_websocket_finalizes_transcript_when_live_audio_was_already_decoded(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Final output still runs Whisper, while unchanged audio is not decoded a second time."""
    from app.api.routes import ws as ws_module
    from app.services import speech_service

    _, token_data = register_and_get_headers(client, email="wsfinalfast@example.com")
    token = token_data["access_token"]

    decode_calls = {"count": 0}
    real_decoder = speech_service.decode_audio_bytes_to_pcm16k

    def counting_decoder(raw_bytes: bytes, is_final: bool = False):
        decode_calls["count"] += 1
        return real_decoder(raw_bytes, is_final=is_final)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", counting_decoder)

    inference_calls: list[bool] = []

    def controlled_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
        session_prior_lang: str | None = None,
    ):
        inference_calls.append(allow_vad_fallback)
        return [(0.1, 2.8, "Good morning from live transcription.")], "en", 0.96

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", controlled_transcribe)
    webm_bytes = _build_webm_opus_bytes(duration_sec=3.4, silent=False)

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(webm_bytes)

        update_msg = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg.get("type") == "transcript_update":
                update_msg = msg
                break
        assert update_msg is not None
        assert update_msg["transcript"] == "Good morning from live transcription."

        ws.send_json({"type": "stop"})
        final_msg = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg.get("type") == "final":
                final_msg = msg
                break

    assert final_msg is not None
    assert final_msg["is_final"] is True
    assert final_msg["transcript"] == "Good morning from live transcription."
    # Keep the stronger final Whisper pass for transcription quality; skip only the
    # deterministic, unchanged-byte PyAV container decode.
    assert inference_calls == [False, True]
    assert decode_calls["count"] == 1


def test_build_final_fallback_payload_merges_and_deduplicates_safely() -> None:
    from app.api.routes.ws import build_final_fallback_payload

    # 1. Confirmed text plus distinct pending interim text (including mixed Devanagari script)
    sess = StreamingTranscriptionSession(language_hint="auto")
    sess.confirmed_text = "First confirmed clause."
    sess.interim_text = "दूसरा अधूरा वाक्य"
    sess.lang_counts["en"] = 1
    payload = build_final_fallback_payload(
        sess,
        error_code="transcription_error",
        error_message="Final pass crashed",
    )
    assert payload["type"] == "final"
    assert payload["confirmed_text"] == "First confirmed clause. दूसरा अधूरा वाक्य"
    assert payload["full_text"] == "First confirmed clause. दूसरा अधूरा वाक्य"
    assert payload["transcript"] == "First confirmed clause. दूसरा अधूरा वाक्य"
    assert payload["interim_text"] == ""
    assert payload["language"] == "hi-en"
    assert payload["has_speech"] is True
    assert payload["is_final"] is False
    assert payload["status"] == "error"
    assert payload["code"] == "transcription_error"
    assert payload["message"] == "Final pass crashed"
    assert sess.finalized is False
    assert sess.confirmed_text == "First confirmed clause."

    # 2. Overlapping word at the confirmed/interim boundary is not duplicated
    overlap_sess = StreamingTranscriptionSession(language_hint="en")
    overlap_sess.confirmed_text = "One two three"
    overlap_sess.interim_text = "three four five"
    overlap_sess._overlap_retained = False
    overlap_sess.lang_counts["en"] = 1
    overlap_payload = build_final_fallback_payload(overlap_sess)
    assert overlap_payload["transcript"] == "One two three four five"
    assert overlap_payload["full_text"] == "One two three four five"
    assert overlap_payload["is_final"] is False
    assert overlap_payload["status"] == "error"

    # Full duplicate interim phrase does not append duplicate words
    exact_dup = StreamingTranscriptionSession(language_hint="en")
    exact_dup.confirmed_text = "Hello world"
    exact_dup.interim_text = "Hello world"
    exact_dup_payload = build_final_fallback_payload(exact_dup)
    assert exact_dup_payload["transcript"] == "Hello world"

    # Specific false-positive & genuine-overlap boundary checks
    fp_cases = [
        ("I am ready", "I think so", "I am ready I think so"),
        ("We are testing", "testing the application", "We are testing the application"),
        ("Hello there", "there again", "Hello there again"),
        ("Hello there,", "there again", "Hello there, there again"),
        ('He said "Hello there."', "there again", 'He said "Hello there." there again'),
        ("Option A", "a good choice", "Option A a good choice"),
    ]
    for conf, intr, expected in fp_cases:
        s_case = StreamingTranscriptionSession(language_hint="en")
        s_case.confirmed_text = conf
        s_case.interim_text = intr
        assert build_final_fallback_payload(s_case)["transcript"] == expected

    # 3. Empty interim transcript preserves existing confirmed transcript or stays empty
    confirmed_only = StreamingTranscriptionSession(language_hint="en")
    confirmed_only.confirmed_text = "Only confirmed words."
    confirmed_only.interim_text = ""
    confirmed_only.lang_counts["en"] = 1
    confirmed_only_payload = build_final_fallback_payload(confirmed_only)
    assert confirmed_only_payload["transcript"] == "Only confirmed words."
    assert confirmed_only_payload["has_speech"] is True
    assert confirmed_only_payload["is_final"] is False
    assert confirmed_only_payload["status"] == "error"

    empty_sess = StreamingTranscriptionSession(language_hint="auto")
    empty_sess.confirmed_text = ""
    empty_sess.interim_text = "   "
    empty_payload = build_final_fallback_payload(empty_sess)
    assert empty_payload["transcript"] == ""
    assert empty_payload["has_speech"] is False
    assert empty_payload["is_final"] is False
    assert empty_payload["status"] == "error"


def test_websocket_finalization_exception_preserves_interim_without_duplication(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.routes import ws as ws_module

    _, token_data = register_and_get_headers(client, email="wsfinalerr@example.com")
    token = token_data["access_token"]

    pass_count = {"n": 0}

    def failing_final_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
        session_prior_lang: str | None = None,
    ):
        if allow_vad_fallback:
            raise RuntimeError("Simulated Whisper finalization failure")
        pass_count["n"] += 1
        if pass_count["n"] == 1:
            return [(0.0, 0.5, "Alpha beta"), (0.7, 2.0, "beta gamma")], "en", 0.90
        return [(0.0, 0.5, "Alpha beta"), (0.7, 2.2, "beta gamma pending")], "en", 0.92

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", failing_final_transcribe)

    webm_bytes = _build_webm_opus_bytes(duration_sec=6.0, silent=False)
    split_point = len(webm_bytes) // 2

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"

        # Pass 1 sets initial hypothesis
        ws.send_bytes(webm_bytes[:split_point])
        seen_pass1 = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "transcript_update":
                seen_pass1 = True
                break
        assert seen_pass1

        # Pass 2 confirms 'Alpha beta' and keeps 'beta gamma pending' in interim_text
        ws.send_bytes(webm_bytes[split_point:])
        seen_pass2 = False
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "transcript_update" and msg.get("confirmed_text") == "Alpha beta":
                seen_pass2 = True
                assert msg.get("interim_text") == "beta gamma pending"
                break
        assert seen_pass2

        # Stop triggers finalization exception -> error + non-finalized fallback preserving deduplicated tail
        ws.send_json({"type": "stop"})

        seen_error = None
        fallback_final = None
        for _ in range(6):
            msg = ws.receive_json()
            if msg.get("type") == "error":
                seen_error = msg
            elif msg.get("type") == "final":
                fallback_final = msg
                break

        assert seen_error is not None
        assert seen_error["code"] == "transcription_error"
        assert "Simulated Whisper finalization failure" in seen_error["message"]

        assert fallback_final is not None
        assert fallback_final["is_final"] is False
        assert fallback_final["status"] == "error"
        assert fallback_final["code"] == "transcription_error"
        assert fallback_final["has_speech"] is True
        assert fallback_final["interim_text"] == ""
        assert fallback_final["transcript"] == "Alpha beta gamma pending"
        assert fallback_final["full_text"] == "Alpha beta gamma pending"
        assert fallback_final["confirmed_text"] == "Alpha beta gamma pending"

    # Also verify AudioDecodeError during stop emits audio_decode_error + preserved fallback text
    from app.services import speech_service
    from app.services.audio_decoder import AudioDecodeError

    pass_count["n"] = 0
    real_decoder = speech_service.decode_audio_bytes_to_pcm16k

    def fail_final_decode(raw_bytes: bytes, is_final: bool = False):
        if is_final:
            raise AudioDecodeError("Corrupt tail frame")
        return real_decoder(raw_bytes, is_final=is_final)

    monkeypatch.setattr(speech_service, "decode_audio_bytes_to_pcm16k", fail_final_decode)

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(webm_bytes[:split_point])
        for _ in range(4):
            if ws.receive_json().get("type") == "transcript_update":
                break
        ws.send_bytes(webm_bytes[split_point:])
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "transcript_update" and msg.get("confirmed_text") == "Alpha beta":
                break
        # Leave one encoded byte pending so the final decoder must process the
        # unprocessed tail and exercise the decode-error fallback.
        ws.send_bytes(b"\x00")
        ws.send_json({"type": "stop"})

        decode_err = None
        decode_fallback = None
        for _ in range(6):
            msg = ws.receive_json()
            if msg.get("type") == "error":
                decode_err = msg
            elif msg.get("type") == "final":
                decode_fallback = msg
                break

        assert decode_err is not None
        assert decode_err["code"] == "audio_decode_error"
        assert decode_fallback is not None
        assert decode_fallback["is_final"] is False
        assert decode_fallback["status"] == "error"
        assert decode_fallback["code"] == "audio_decode_error"
        assert decode_fallback["transcript"] == "Alpha beta gamma pending"


def test_production_multilingual_vad_and_pause_preservation(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from app.api.routes import ws as ws_module
    from app.services import speech_service
    from app.services.audio_decoder import is_audio_effectively_silent
    from app.services.speech_service import (
        _HINDI_SCRIPT_ANCHOR,
        SpeechEngine,
        resolve_auto_language,
    )

    # 1. Code-switched Hinglish split mass resolves without discarding speech
    lang_hg, _, conf_hg = resolve_auto_language(
        top_lang="en",
        top_prob=0.33,
        all_language_probs=[("en", 0.33), ("hi", 0.24), ("ur", 0.05)],
        audio_duration_sec=2.0,
    )
    assert lang_hg == "en"
    assert conf_hg is True

    # South-Asian cluster (mr + ur + hi) resolves to Hindi ('hi')
    lang_hi_cluster, _, _ = resolve_auto_language(
        top_lang="mr",
        top_prob=0.41,
        all_language_probs=[("mr", 0.41), ("ur", 0.28), ("hi", 0.14), ("en", 0.05)],
        audio_duration_sec=2.5,
    )
    assert lang_hi_cluster == "hi"

    # 2. Quiet mic speech preceded by long silence is NOT treated as silence
    quiet_after_silence = np.zeros(int(4.5 * 16000), dtype=np.float32)
    quiet_after_silence[-4000:] = 0.012
    assert is_audio_effectively_silent(quiet_after_silence) is False
    assert is_audio_effectively_silent(np.zeros(16000, dtype=np.float32)) is True

    # 3. Hindi decoding reuses the detected VAD clip, uses the script anchor and
    # safe repetition guards, and retries without VAD when the clip is too short.
    class PartialVadAndHindiModel:
        def __init__(self) -> None:
            self.detect_lengths: list[int] = []
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_lengths.append(len(audio))
            return "hi", 0.88, [("hi", 0.88), ("en", 0.06)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            if len(audio_pcm) < 10000:
                # Simulate a too-short cached VAD clip that produces no usable text.
                return [], SimpleNamespace(
                    language="hi",
                    language_probability=0.88,
                    duration_after_vad=0.25,
                )
            seg = SimpleNamespace(start=0.0, end=2.0, text="नमस्ते, यह test सही है")
            return [seg], SimpleNamespace(
                language="hi",
                language_probability=0.91,
                duration_after_vad=2.0,
            )

    pcm_25s = (0.05 * np.sin(2.0 * np.pi * 300.0 * np.linspace(0, 2.5, 40000))).astype(np.float32)
    # Brief 0.6s VAD snippet on a 2.5s window -> detect_language receives full 40000 samples
    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": 9600}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio[:9600]], [{"start": 0, "end": 9600}]),
    )

    eng = SpeechEngine()
    fake_m = PartialVadAndHindiModel()
    eng._model = fake_m  # type: ignore[assignment]
    segs, lang, _ = eng.transcribe_window(pcm_25s, language_hint="auto", allow_vad_fallback=True, beam_size=2)
    assert fake_m.detect_lengths[0] == 40000
    assert len(fake_m.transcribe_calls) == 2
    assert fake_m.transcribe_calls[0]["initial_prompt"] == _HINDI_SCRIPT_ANCHOR
    assert fake_m.transcribe_calls[0]["condition_on_previous_text"] is False
    assert fake_m.transcribe_calls[0]["no_repeat_ngram_size"] == 6
    assert fake_m.transcribe_calls[0]["repetition_penalty"] == pytest.approx(1.02)
    assert fake_m.transcribe_calls[0]["vad_filter"] is False
    assert "clip_timestamps" not in fake_m.transcribe_calls[0]
    assert fake_m.transcribe_calls[1]["vad_filter"] is False
    assert lang == "hi"
    assert segs == [(0.0, 2.0, "नमस्ते, यह test सही है")]

    # 4. Auto-detect final pass uses beam_size=2 and commit backs off 0.12s before tightly touching next segment
    class BoundaryCheckEngine:
        def __init__(self) -> None:
            self.beams: list[int] = []
            self.calls = 0

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback=False,
        ):
            self.calls += 1
            self.beams.append(beam_size)
            if not allow_vad_fallback:
                return [(0.0, 2.0, "the sliding window"), (2.0, 5.0, "must keep running")], "en", 0.9
            return [(0.0, 2.0, "window must finish.")], "en", 0.95

    b_eng = BoundaryCheckEngine()
    b_sess = StreamingTranscriptionSession(language_hint="auto", engine=b_eng)  # type: ignore[arg-type]
    b_sess._pcm = np.ones(int(6.0 * 16000), dtype=np.float32) * 0.05
    b_sess.process_window(force=True, is_final=False)
    b_sess.process_window(force=True, is_final=False)
    assert b_sess.confirmed_text == "the sliding window"
    assert b_sess.window_start_sec == pytest.approx(1.88)
    assert b_sess._overlap_retained is True
    b_fin = b_sess.process_window(force=True, is_final=True)
    assert b_eng.beams[-1] == 2
    assert b_fin is not None
    assert b_fin.full_text == "the sliding window must finish."

    # 5. Late binary chunk arriving after pause is retained so WebM decoding never breaks after resume
    _, token_data = register_and_get_headers(client, email="wspausechunk@example.com")
    token = token_data["access_token"]

    monkeypatch.setattr(
        ws_module.speech_engine,
        "transcribe_window",
        lambda audio_pcm, **kwargs: ([(0.0, len(audio_pcm) / 16000.0, "Full unbroken pause stream")], "en", 0.95),
    )

    webm_bytes = _build_webm_opus_bytes(duration_sec=3.6, silent=False)
    c1 = webm_bytes[: len(webm_bytes) // 3]
    c2 = webm_bytes[len(webm_bytes) // 3 : 2 * len(webm_bytes) // 3]
    c3 = webm_bytes[2 * len(webm_bytes) // 3 :]

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(c1)
        ws.send_json({"type": "pause"})
        for _ in range(4):
            msg = ws.receive_json()
            if msg.get("type") == "status" and msg.get("status") == "paused":
                break
        # Simulate late MediaRecorder.pause() chunk arriving while paused
        ws.send_bytes(c2)
        ws.send_json({"type": "resume"})
        assert ws.receive_json() == {"type": "status", "status": "listening"}
        ws.send_bytes(c3)
        ws.send_json({"type": "stop"})

        final_msg = None
        for _ in range(6):
            msg = ws.receive_json()
            if msg.get("type") == "final":
                final_msg = msg
                break
        assert final_msg is not None
        assert final_msg["is_final"] is True
        assert final_msg["duration"] >= 3.2
        assert "Full unbroken pause stream" in final_msg["transcript"]


def test_hindi_continuity_and_single_span_hinglish_switch() -> None:
    from app.services.speech_service import resolve_auto_language

    # 1. Established Hindi session resists false English flip on loanword / moderate 'en' score
    kept_lang, _, _ = resolve_auto_language(
        top_lang="en",
        top_prob=0.52,
        all_language_probs=[("en", 0.52), ("hi", 0.28), ("ur", 0.05)],
        audio_duration_sec=3.0,
        session_prior_lang="hi",
    )
    assert kept_lang == "hi"

    # Strong pure-English evidence genuinely switches when appropriate
    switched_lang, _, _ = resolve_auto_language(
        top_lang="en",
        top_prob=0.92,
        all_language_probs=[("en", 0.92), ("hi", 0.02)],
        audio_duration_sec=3.0,
        session_prior_lang="hi",
    )
    assert switched_lang == "en"

    # 2. Single-span cross-language switch preserves earlier English segment & re-decodes Hindi tail cleanly
    class SingleSpanHinglishEngine:
        def __init__(self) -> None:
            self.calls = 0
            self.window_options: list[dict] = []

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback=False,
            session_prior_lang=None,
        ):
            self.calls += 1
            self.window_options.append(
                {
                    "language_hint": language_hint,
                    "session_prior_lang": session_prior_lang,
                }
            )
            if self.calls == 1:
                return [(0.0, 2.2, "Please check the deployment logs")], "en", 0.95
            if self.calls == 2:
                # Simulate full-window decode transliterating the opener when switched to 'hi'
                return [(0.0, 6.4, "प्रुवावावी लोग्स क्योंकी अभी दिक्कत है")], "hi", 0.85
            return [(0.0, 3.8, "क्योंकी अभी दिक्कत है")], "hi", 0.91

    sess = StreamingTranscriptionSession(language_hint="auto", engine=SingleSpanHinglishEngine())  # type: ignore[arg-type]
    sess._pcm = np.ones(int(3.2 * 16000), dtype=np.float32) * 0.05
    u1 = sess.process_window(force=True, is_final=False)
    assert u1 is not None and u1.interim_text == "Please check the deployment logs"

    sess._pcm = np.ones(int(6.5 * 16000), dtype=np.float32) * 0.05
    u_fin = sess.process_window(force=True, is_final=True)
    assert u_fin is not None
    assert u_fin.full_text == "Please check the deployment logs क्योंकी अभी दिक्कत है"
    assert u_fin.language == "hi-en"
    assert sess.engine.window_options[2] == {
        "language_hint": "auto",
        "session_prior_lang": None,
    }


def test_finalization_skips_duplicate_tail_pass_when_mixed_script_already_fused():
    class MixedFusedEngine:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe_window(
            self,
            audio_pcm,
            language_hint=None,
            initial_prompt=None,
            beam_size=1,
            allow_vad_fallback=False,
            session_prior_lang=None,
        ):
            self.calls += 1
            if not allow_vad_fallback:
                return [(0.0, 2.8, "Today we are checking")], "en", 0.90
            return [
                (0.0, 6.9, "आज हम live server logs check कर रहे हैं")
            ], "hi-en", 0.94

    engine = MixedFusedEngine()
    sess = StreamingTranscriptionSession(language_hint="auto", engine=engine)  # type: ignore[arg-type]
    sess._pcm = np.ones(int(3.2 * 16000), dtype=np.float32) * 0.05
    u1 = sess.process_window(force=True, is_final=False)
    assert u1 is not None and u1.interim_text == "Today we are checking"

    sess._pcm = np.ones(int(7.1 * 16000), dtype=np.float32) * 0.05
    u_fin = sess.process_window(force=True, is_final=True)
    assert u_fin is not None
    assert u_fin.is_final is True
    assert u_fin.full_text == "आज हम live server logs check कर रहे हैं"
    assert u_fin.language == "hi-en"
    # Critical regression check: 1 interim pass + 1 final pass ONLY (never a 2nd tail pass)
    assert engine.calls == 2


def test_hinglish_fusion_protects_hindi_and_english_terms_without_translating():
    from app.services.speech_service import (
        _fuse_hinglish_with_hi_base,
        _group_vad_speech_chunks,
    )

    # 1. Hindi speech vs English translation candidate -> NEVER translate Hindi into English
    hi_sentence = [
        (0.0, 0.4, "आज", 0.55),
        (0.4, 0.7, "हम", 0.60),
        (0.7, 1.1, "नए", 0.50),
        (1.1, 1.7, "सिस्टम", 0.52),
        (1.7, 2.0, "की", 0.65),
        (2.0, 2.5, "जांच", 0.48),
        (2.5, 3.0, "कर", 0.62),
        (3.0, 3.4, "रहे", 0.58),
        (3.4, 3.8, "हैं", 0.64),
    ]
    en_translation = [
        (0.0, 0.5, "Today", 0.92),
        (0.5, 0.8, "we", 0.95),
        (0.8, 1.2, "are", 0.94),
        (1.2, 1.8, "checking", 0.90),
        (1.8, 2.4, "new", 0.93),
        (2.4, 3.2, "system", 0.91),
    ]
    fused_1, changed_1 = _fuse_hinglish_with_hi_base(hi_sentence, en_translation)
    text_1 = " ".join(w[2] for w in fused_1)
    assert "Today" not in text_1
    assert "आज" in text_1 and "जांच" in text_1

    # 2. Romanized-Hindi English candidate must NEVER overwrite Devanagari Hindi
    hi_short = [
        (0.0, 0.6, "कृपया", 0.48),
        (0.6, 1.2, "अपनी", 0.45),
        (1.2, 1.8, "रिपोर्ट", 0.46),
        (1.8, 2.2, "अभी", 0.44),
        (2.2, 2.6, "सेव", 0.49),
        (2.6, 3.0, "करें", 0.52),
    ]
    en_romanized = [
        (0.0, 0.6, "Kripya", 0.82),
        (0.6, 1.2, "apni", 0.85),
        (1.2, 1.8, "report", 0.88),
        (1.8, 2.2, "abhi", 0.80),
        (2.2, 2.6, "save", 0.87),
        (2.6, 3.0, "kare", 0.79),
    ]
    fused_2, _ = _fuse_hinglish_with_hi_base(hi_short, en_romanized)
    text_2 = " ".join(w[2] for w in fused_2)
    assert "Kripya" not in text_2
    assert "apni" not in text_2
    assert "abhi" not in text_2
    assert "करें" in text_2

    # 3. Phonetic Devanagari transliteration of English technical phrase IS recovered cleanly
    hi_translit = [
        (0.0, 0.4, "आज", 0.70),
        (0.4, 0.8, "हम", 0.72),
        (0.8, 1.4, "लाइव", 0.40),
        (1.4, 2.3, "ट्रांसक्रिप्शन", 0.35),
        (2.3, 3.1, "एप्लिकेशन", 0.38),
        (3.1, 3.6, "टेस्ट", 0.45),
        (3.6, 4.0, "कर", 0.75),
        (4.0, 4.5, "रहे", 0.74),
        (4.5, 4.9, "हैं", 0.78),
    ]
    en_tech = [
        (0.0, 0.6, "Today", 0.85),
        (0.8, 1.4, "live", 0.92),
        (1.4, 2.3, "transcription", 0.91),
        (2.3, 3.1, "application", 0.90),
        (3.1, 3.6, "test", 0.84),
        (3.6, 4.5, "doing", 0.80),
    ]
    fused_3, changed_3 = _fuse_hinglish_with_hi_base(hi_translit, en_tech)
    text_3 = " ".join(w[2] for w in fused_3)
    assert changed_3 is True
    assert "live transcription application" in text_3
    assert "आज हम" in text_3 and "कर रहे हैं" in text_3

    # 4. Edge-overlap trimming recovers multi-word English phrase without trailing 'and',
    # recovers low-conf Devanagari over multi-word content phrases >=6 chars, and NEVER translates fillers
    hi_edge = [
        (0.0, 0.5, "आज", 0.65),
        (0.5, 1.0, "पूदेट", 0.39),
        (1.0, 1.7, "सेत्णशार", 0.32),
        (1.7, 2.2, "करना", 0.68),
        (2.2, 2.7, "है", 0.80),
        (2.7, 3.2, "ले", 0.34),
        (3.2, 3.7, "ने", 0.25),
        (3.7, 4.3, "नाज", 0.34),
    ]
    en_edge = [
        (0.0, 0.5, "Today", 0.85),
        (0.5, 0.9, "update", 0.82),
        (0.9, 1.4, "settings", 0.84),
        (1.4, 1.7, "and", 0.88),
        (2.7, 3.5, "before", 0.80),
        (3.5, 4.3, "deployment", 0.88),
    ]
    fused_edge, changed_edge = _fuse_hinglish_with_hi_base(hi_edge, en_edge)
    text_edge = " ".join(w[2] for w in fused_edge)
    assert changed_edge is True
    assert "Today" not in text_edge
    assert "update settings" in text_edge
    assert "before deployment" in text_edge
    assert "आज" in text_edge and "करना है" in text_edge

    # Filler phrase ('Today we will') over weak Hindi must NEVER translate Hindi into English
    hi_filler = [
        (0.0, 0.5, "अज", 0.30),
        (0.5, 1.0, "असनाye", 0.32),
    ]
    en_filler = [
        (0.0, 0.4, "Today", 0.88),
        (0.4, 0.7, "we", 0.90),
        (0.7, 1.0, "will", 0.89),
    ]
    fused_filler, _ = _fuse_hinglish_with_hi_base(hi_filler, en_filler)
    assert "Today" not in " ".join(w[2] for w in fused_filler)

    # 5. VAD pause grouping splits pauses >=0.5s while keeping fragments compact
    groups = _group_vad_speech_chunks(
        [
            {"start": 0, "end": 32000},
            {"start": 43000, "end": 78000},
        ],
        sample_rate=16000,
        min_pause_sec=0.5,
        min_group_sec=0.65,
        max_groups=3,
    )
    assert len(groups) == 2


def test_single_encoder_reuse_avoids_duplicate_encode_calls(monkeypatch):
    from types import SimpleNamespace
    from app.services import speech_service
    from app.services.speech_service import SpeechEngine

    encode_calls: list[int] = []
    generate_calls: list[dict] = []

    class DummyInnerModel:
        is_multilingual = True

        def detect_language(self, encoder_output):
            return [[("<|hi|>", 0.70), ("<|en|>", 0.28)]]

    class DummyTokenizer:
        non_speech_tokens = []

        def get_vocab_size(self):
            return 2

        def decode(self, tids):
            return ["नमस्ते", "hello"][tids[0]]

        def encode(self, text):
            return [1]

    class DummyEncoderReuseModel:
        def __init__(self) -> None:
            self.model = DummyInnerModel()
            self.hf_tokenizer = DummyTokenizer()
            self.feature_extractor = SimpleNamespace(nb_max_frames=3000, time_per_frame=0.01)

        def detect_language(self, *args, **kwargs):
            raise AssertionError("Should reuse encoder_output via model.model.detect_language")

        def encode(self, features):
            encode_calls.append(features.shape[-1])
            return "SHARED_ENCODER_VIEW"

        def generate_segments(self, features, tokenizer, options, log_progress=False, encoder_output=None):
            generate_calls.append(
                {
                    "lang": tokenizer.language_code,
                    "encoder_output": encoder_output,
                }
            )
            if tokenizer.language_code == "en":
                words = [
                    SimpleNamespace(start=0.0, end=0.9, word="Welcome", probability=0.93),
                    SimpleNamespace(start=0.9, end=2.0, word="team", probability=0.91),
                    SimpleNamespace(start=2.0, end=3.1, word="today", probability=0.60),
                ]
                return [SimpleNamespace(start=0.0, end=3.1, text="Welcome team today", words=words, avg_logprob=-0.2)]
            words = [
                SimpleNamespace(start=0.0, end=0.9, word="वेलकम", probability=0.45),
                SimpleNamespace(start=0.9, end=2.0, word="टीम", probability=0.48),
                SimpleNamespace(start=2.0, end=3.1, word="आज", probability=0.88),
            ]
            return [SimpleNamespace(start=0.0, end=3.1, text="वेलकम टीम आज", words=words, avg_logprob=-0.3)]

    class DummyTokWrapper:
        def __init__(self, _hf, _ml, task="transcribe", language="en"):
            self.language_code = language
            self.non_speech_tokens = []
            self.timestamp_begin = 50364
            self.eot = 50257

    monkeypatch.setattr(speech_service, "Tokenizer", DummyTokWrapper)
    monkeypatch.setattr(speech_service, "get_suppressed_tokens", lambda tok, ids: [])
    monkeypatch.setattr(
        speech_service,
        "get_speech_timestamps",
        lambda audio, opts: [{"start": 0, "end": len(audio)}],
    )
    monkeypatch.setattr(
        speech_service,
        "collect_chunks",
        lambda audio, chunks: ([audio], [{"start": 0, "end": len(audio), "offset": 0}]),
    )
    monkeypatch.setattr(speech_service, "restore_speech_timestamps", lambda segs, _chunks, _sr: segs)

    engine = SpeechEngine()
    fake_model = DummyEncoderReuseModel()
    engine._model = fake_model  # type: ignore[assignment]
    # Mock feature_extractor.__call__ via subclass attribute
    fake_model.feature_extractor = lambda audio: np.zeros((80, len(audio) // 160), dtype=np.float32)  # type: ignore[assignment]

    pcm_4s = np.ones(int(4.0 * 16000), dtype=np.float32) * 0.05
    segs, lang, _ = engine.transcribe_window(pcm_4s, language_hint="auto", beam_size=2, allow_vad_fallback=True)
    # Exactly ONE encode call across detect_language + English + Hindi candidate decodes
    assert len(encode_calls) == 1
    assert len(generate_calls) == 2
    assert all(c["encoder_output"] == "SHARED_ENCODER_VIEW" for c in generate_calls)
    joined = " ".join(s[2] for s in segs)
    assert "Welcome" in joined and "आज" in joined
    assert lang in ("hi", "en", "hi-en")


def test_websocket_stop_normalizes_invalid_hint_and_finalizes_short_tail_once(client: TestClient, monkeypatch):
    import app.api.routes.ws as ws_module

    headers, _ = register_and_get_headers(client, "ws_tail_norm@example.com")
    me_res = client.get("/api/auth/me", headers=headers)
    assert me_res.status_code == 200
    token = headers["Authorization"].split(" ")[1]

    final_calls: list[tuple[bool, float]] = []

    def controlled_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback=False,
        session_prior_lang=None,
    ):
        dur = round(float(len(audio_pcm)) / 16000.0, 2)
        if allow_vad_fallback:
            final_calls.append((allow_vad_fallback, dur))
        if language_hint == "hi":
            return [(0.0, dur, "कृपया रिपोर्ट सेव करें")], "hi", 0.98
        return [(0.0, dur, "Short recording tail preserved")], "en", 0.97

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", controlled_transcribe)
    monkeypatch.setattr(
        ws_module,
        "StreamingTranscriptionSession",
        lambda language_hint="auto", engine=ws_module.speech_engine: StreamingTranscriptionSession(
            engine=engine, language_hint=language_hint
        ),
    )

    audio_short = _build_webm_opus_bytes(duration_sec=1.2)
    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"

        # Invalid language code safely normalizes to 'auto' without throwing an error
        ws.send_json({"type": "config", "language_hint": "xx-invalid"})
        cfg_msg = ws.receive_json()
        assert cfg_msg == {
            "type": "status",
            "status": "configured",
            "language_hint": "auto",
        }

        ws.send_bytes(audio_short)
        ws.send_json({"type": "stop"})
        messages = []
        while True:
            msg = ws.receive_json()
            messages.append(msg)
            if msg.get("type") == "final":
                break

        final_msg = messages[-1]
        assert final_msg["type"] == "final"
        assert final_msg["is_final"] is True
        assert final_msg["transcript"] == "Short recording tail preserved"
        assert final_msg["full_text"] == "Short recording tail preserved"
        assert final_msg["language"] == "en"
        assert final_msg["detected_languages"] == ["en"]
        assert len(final_msg["segments"]) == 1
        assert len(final_calls) == 1

    # Explicit Hindi selection over WebSocket preserves Hindi Devanagari
    with client.websocket_connect("/api/ws/transcribe?language=hi") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"
        assert ready_msg["language_hint"] == "hi"
        ws.send_bytes(audio_short)
        ws.send_json({"type": "stop"})
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "final":
                assert msg["transcript"] == "कृपया रिपोर्ट सेव करें"
                assert msg["language"] == "hi"
                break

    # Explicit Hinglish ('hi-en') hint is accepted cleanly over WebSocket
    with client.websocket_connect("/api/ws/transcribe?language=hi-en") as ws:
        ws.send_json({"type": "auth", "token": token})
        ready_msg = ws.receive_json()
        assert ready_msg["type"] == "ready"
        assert ready_msg["language_hint"] == "hi-en"
        ws.send_json({"type": "config", "language_hint": "hi-en"})
        cfg_msg = ws.receive_json()
        assert cfg_msg == {
            "type": "status",
            "status": "configured",
            "language_hint": "hi-en",
        }


def test_silence_click_and_hallucination_suppression() -> None:
    """
    Verify:
    1) Silence with DC bias or a tiny startup click is treated as effectively silent.
    2) Low noise with only a click skips un-VADed final fallback retries.
    3) Un-VADed fallback hallucinations such as "I'm sorry." are suppressed.
    """
    from types import SimpleNamespace
    from app.services.audio_decoder import has_audible_speech_frame, is_audio_effectively_silent
    from app.services.speech_service import SpeechEngine, _is_silence_hallucination_text

    # 1. Silence with a brief startup click transient must still count as silent
    click_silence = np.zeros(16000 * 2, dtype=np.float32)
    click_silence[10:20] = 0.03
    assert is_audio_effectively_silent(click_silence) is True
    assert has_audible_speech_frame(click_silence) is False

    # 2. Continuous subtle white noise below speech frame floor must skip un-VADed retry
    rng = np.random.default_rng(7)
    subtle_noise = rng.normal(0.0, 0.0014, 16000 * 2).astype(np.float32)
    subtle_noise[50] = 0.015
    assert has_audible_speech_frame(subtle_noise) is False

    class VadStripsAndHallucinatesModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def transcribe(self, audio_pcm, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("vad_filter"):
                return [], SimpleNamespace(language="en", language_probability=0.4, duration_after_vad=0.0)
            seg = SimpleNamespace(start=0.0, end=1.0, text="I'm sorry.", no_speech_prob=0.82)
            return [seg], SimpleNamespace(language="en", language_probability=0.9, duration_after_vad=1.0)

    # Low noise skips the second un-VADed fallback completely
    noise_engine = SpeechEngine()
    noise_model = VadStripsAndHallucinatesModel()
    noise_engine._model = noise_model  # type: ignore[assignment]
    segs, lang, prob = noise_engine.transcribe_window(
        subtle_noise, language_hint="en", allow_vad_fallback=True
    )
    assert segs == []
    assert lang in ("unknown", "en")
    assert len(noise_model.calls) == 1
    assert noise_model.calls[0]["vad_filter"] is True

    # 3. Even if audible un-VADed fallback fires and emits "I'm sorry.", suppress it
    audible_hum = (0.01 * np.sin(2.0 * np.pi * 60.0 * np.linspace(0, 1.5, 24000))).astype(np.float32)
    hum_engine = SpeechEngine()
    hum_model = VadStripsAndHallucinatesModel()
    hum_engine._model = hum_model  # type: ignore[assignment]
    segs_hum, _, _ = hum_engine.transcribe_window(
        audible_hum, language_hint="en", allow_vad_fallback=True
    )
    assert segs_hum == []
    assert len(hum_model.calls) == 2

    # 4. Phrase matcher and silence guard catch moderate-no-speech cliches and sub-0.9s noise hallucinations
    assert _is_silence_hallucination_text("I'm sorry.") is True
    assert _is_silence_hallucination_text("Yeah.") is True
    assert _is_silence_hallucination_text("Thank you.") is True
    assert _is_silence_hallucination_text("Today we are reviewing the database schema.") is False

    from app.services.speech_service import _should_drop_silence_segments
    assert _should_drop_silence_segments([SimpleNamespace(text="I'm sorry.", no_speech_prob=0.48, avg_logprob=-0.4)]) is True
    assert _should_drop_silence_segments([SimpleNamespace(text="Yeah.", no_speech_prob=0.50, avg_logprob=-0.5)]) is True
    assert _should_drop_silence_segments([SimpleNamespace(text="अदना बुवना कर रहे हैं।", no_speech_prob=0.45, avg_logprob=-0.9)], max_dur=0.7) is True
    assert _should_drop_silence_segments([SimpleNamespace(text="Good morning team.", no_speech_prob=0.02, avg_logprob=-0.3)], max_dur=5.0) is False

    # 5. Short un-VADed ambient hallucinations ("I'm going to do it.", "You are here.") are also suppressed
    class AmbientHallucinationModel:
        def transcribe(self, audio_pcm, **kwargs):
            if kwargs.get("vad_filter"):
                return [], SimpleNamespace(language="en", language_probability=0.3, duration_after_vad=0.0)
            seg = SimpleNamespace(start=0.0, end=1.2, text="I'm going to do it.", no_speech_prob=0.78, avg_logprob=-0.8)
            return [seg], SimpleNamespace(language="en", language_probability=0.95, duration_after_vad=1.2)

    amb_engine = SpeechEngine()
    amb_engine._model = AmbientHallucinationModel()  # type: ignore[assignment]
    amb_segs, _, _ = amb_engine.transcribe_window(audible_hum, language_hint="en", allow_vad_fallback=True)
    assert amb_segs == []


