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
    session = StreamingTranscriptionSession(engine=session_engine)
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
                language=kwargs.get("language") or "en",
                language_probability=0.85,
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
    assert lang == "en"
    assert segs == [(0.0, 2.0, "Testing English recovery")]

    # 2. Auto-detect recovers Hindi when unsupported top guess obscures Hindi
    hi_auto_model = NativeFakeModel(("zh", 0.42, [("zh", 0.42), ("hi", 0.31), ("en", 0.06)]))
    auto_engine._model = hi_auto_model  # type: ignore[assignment]
    _, lang_hi_rec, _ = auto_engine.transcribe_window(audible_pcm, language_hint="auto")
    assert hi_auto_model.transcribe_calls[0]["language"] == "hi"
    assert lang_hi_rec == "hi"

    # 3. Rejected unsupported / noisy prediction NEVER decodes with raw_lang ('hu'/'nn') on intermediate OR final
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
    assert segs_n_fin == []
    assert lang_n_fin == "unknown"
    assert len(noisy_model.transcribe_calls) == 0  # Does NOT force noisy audio to English!

    # 4. Weak final clip with plausible English recovery recovers cleanly without decoding with 'hu'
    weak_en_model = NativeFakeModel(("hu", 0.39, [("hu", 0.39), ("en", 0.27), ("hi", 0.04)]))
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

    def controlled_transcribe(
        audio_pcm,
        language_hint=None,
        initial_prompt=None,
        beam_size=1,
        allow_vad_fallback: bool = False,
        session_prior_lang: str | None = None,
    ):
        if not allow_vad_fallback:
            infer_started.set()
            assert allow_infer_finish.wait(timeout=5.0)
            return [(0.0, 1.5, "Initial part")], "en", 0.9
        return [(0.1, 2.0, "Initial part trailing words")], "en", 0.94

    monkeypatch.setattr(ws_module.speech_engine, "transcribe_window", controlled_transcribe)

    webm_bytes = _build_webm_opus_bytes(duration_sec=4.6, silent=False)
    half = len(webm_bytes) // 2
    tail_step = (len(webm_bytes) - half) // 3

    with client.websocket_connect("/api/ws/transcribe") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "ready"

        # First ~2.3s triggers intermediate streaming pass
        ws.send_bytes(webm_bytes[:half])
        assert infer_started.wait(timeout=3.0)
        decodes_during_busy_start = decode_calls["count"]

        # Send 3 trailing chunks + ping while Whisper inference is busy;
        # redundant PyAV decodes must be skipped until inference completes.
        ws.send_bytes(webm_bytes[half : half + tail_step])
        ws.send_bytes(webm_bytes[half + tail_step : half + 2 * tail_step])
        ws.send_bytes(webm_bytes[half + 2 * tail_step :])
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

    # 3. Hindi decoding uses Devanagari+English script anchor, safe repetition guards,
    # unchopped detect_language on brief VAD snippet, and retries when VAD leaves <0.5s
    class PartialVadAndHindiModel:
        def __init__(self) -> None:
            self.detect_lengths: list[int] = []
            self.transcribe_calls: list[dict] = []

        def detect_language(self, audio=None, vad_filter=False):
            self.detect_lengths.append(len(audio))
            return "hi", 0.88, [("hi", 0.88), ("en", 0.06)]

        def transcribe(self, audio_pcm, **kwargs):
            self.transcribe_calls.append(kwargs)
            if kwargs.get("vad_filter"):
                # Simulate VAD stripping most of speech down to 0.25s with 0 segments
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
            if self.calls == 1:
                return [(0.0, 2.2, "Please check the deployment logs")], "en", 0.95
            if self.calls == 2:
                # Simulate full-window decode transliterating the opener when switched to 'hi'
                return [(0.0, 6.4, "प्रुवावावी लोग्स क्योंकी अभी दिक्कत है")], "hi", 0.85
            return [(0.0, 3.8, "क्योंकी अभी दिक्कत है")], "hi", 0.91

    sess = StreamingTranscriptionSession(language_hint="auto", engine=SingleSpanHinglishEngine())  # type: ignore[arg-type]
    sess._pcm = np.ones(int(2.6 * 16000), dtype=np.float32) * 0.05
    u1 = sess.process_window(force=True, is_final=False)
    assert u1 is not None and u1.interim_text == "Please check the deployment logs"

    sess._pcm = np.ones(int(6.5 * 16000), dtype=np.float32) * 0.05
    u_fin = sess.process_window(force=True, is_final=True)
    assert u_fin is not None
    assert u_fin.full_text == "Please check the deployment logs क्योंकी अभी दिक्कत है"
    assert u_fin.language == "hi-en"

