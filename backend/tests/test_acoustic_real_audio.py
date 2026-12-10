import functools
import re
from pathlib import Path

import av
import io
import numpy as np
import pytest
from faster_whisper import WhisperModel

from app.core.config import settings
from app.services.audio_decoder import decode_audio_bytes_to_pcm16k
from app.services.speech_service import SpeechEngine, StreamingTranscriptionSession

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "audio"
MODELS_CACHE_DIR = Path(__file__).resolve().parents[1] / "models_cache"
BASE_MODEL_CACHE = MODELS_CACHE_DIR / "models--Systran--faster-whisper-base"
_HAS_REAL_BASE_MODEL = BASE_MODEL_CACHE.exists() and FIXTURES_DIR.exists()

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _mp3_to_pcm(filename: str) -> np.ndarray:
    return decode_audio_bytes_to_pcm16k((FIXTURES_DIR / filename).read_bytes(), is_final=True)


def _pcm_to_webm_opus(pcm: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="webm") as container:
        stream = container.add_stream("libopus", rate=48000, layout="mono")
        resampler = av.audio.resampler.AudioResampler(
            format="s16", layout="mono", rate=48000
        )
        frame_samples = 1600
        pcm_i16 = np.clip(pcm * 32767.0, -32768.0, 32767.0).astype(np.int16)
        for idx in range(0, len(pcm_i16), frame_samples):
            chunk = pcm_i16[idx : idx + frame_samples]
            if len(chunk) < frame_samples:
                chunk = np.pad(chunk, (0, frame_samples - len(chunk)))
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = 16000
            for rframe in resampler.resample(frame):
                for packet in stream.encode(rframe):
                    container.mux(packet)
        for rframe in resampler.resample(None):
            for packet in stream.encode(rframe):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def _stream_and_finalize(
    engine: SpeechEngine,
    pcm: np.ndarray,
    language_hint: str,
) -> tuple[object, int, int]:
    """Stream WebM/Opus chunks with realistic interim inference + final stop pass."""
    webm_bytes = _pcm_to_webm_opus(pcm)
    model = engine.get_model()

    final_phase = {"active": False}
    final_counts = {"tw": 0, "enc": 0}
    orig_encode = model.encode
    orig_tw = engine.transcribe_window

    def counted_encode(*args, **kwargs):
        if final_phase["active"]:
            final_counts["enc"] += 1
        return orig_encode(*args, **kwargs)

    @functools.wraps(orig_tw)
    def counted_tw(*args, **kwargs):
        if final_phase["active"]:
            final_counts["tw"] += 1
        return orig_tw(*args, **kwargs)

    model.encode = counted_encode  # type: ignore[method-assign]
    engine.transcribe_window = counted_tw  # type: ignore[method-assign]
    try:
        session = StreamingTranscriptionSession(engine=engine, language_hint=language_hint)
        step = max(1, len(webm_bytes) // 6)
        for offset in range(0, len(webm_bytes), step):
            session.append_audio_chunk(webm_bytes[offset : offset + step])
            if session.should_decode_accumulated_audio():
                try:
                    session.decode_accumulated_audio(is_final=False)
                except Exception:
                    pass
                if session.should_run_inference():
                    session.process_window(force=False, is_final=False)

        final_phase["active"] = True
        final_state = session.process_window(force=True, is_final=True)
        return final_state, final_counts["tw"], final_counts["enc"]
    finally:
        model.encode = orig_encode  # type: ignore[method-assign]
        engine.transcribe_window = orig_tw  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def real_base_engine():
    if not _HAS_REAL_BASE_MODEL:
        pytest.skip("Local Whisper base model cache or audio fixtures unavailable")
    orig_size = settings.WHISPER_MODEL_SIZE
    orig_cache = settings.WHISPER_CACHE_DIR
    settings.WHISPER_MODEL_SIZE = "base"
    settings.WHISPER_CACHE_DIR = str(MODELS_CACHE_DIR)
    engine = SpeechEngine()
    engine._model = WhisperModel(
        "base",
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        download_root=str(MODELS_CACHE_DIR),
        local_files_only=True,
    )
    try:
        yield engine
    finally:
        settings.WHISPER_MODEL_SIZE = orig_size
        settings.WHISPER_CACHE_DIR = orig_cache


@pytest.mark.skipif(
    not _HAS_REAL_BASE_MODEL,
    reason="Requires cached Faster-Whisper base model and audio fixtures",
)
class TestRealAudioAcousticValidation:
    def test_english_only_auto_and_explicit_english(self, real_base_engine: SpeechEngine):
        pcm = _mp3_to_pcm("en_only.mp3")
        for hint in ("auto", "en"):
            state, final_tw, final_enc = _stream_and_finalize(real_base_engine, pcm, hint)
            assert state is not None
            assert state.is_final is True
            assert state.language == "en"
            assert not _DEVANAGARI_RE.search(state.full_text)
            assert "database schema" in state.full_text.lower()
            assert "deployment logs" in state.full_text.lower()
            assert final_tw == 1
            assert final_enc == 1

    def test_short_recording_preserves_final_tail(self, real_base_engine: SpeechEngine):
        pcm = _mp3_to_pcm("short_en_tail.mp3")
        state, final_tw, final_enc = _stream_and_finalize(real_base_engine, pcm, "auto")
        assert state is not None
        assert state.language == "en"
        assert "final report" in state.full_text.lower()
        assert final_tw == 1
        assert final_enc == 1

    def test_hindi_only_auto_and_explicit_hindi_never_translate(
        self, real_base_engine: SpeechEngine
    ):
        pcm = _mp3_to_pcm("hi_only.mp3")
        for hint in ("auto", "hi"):
            state, final_tw, final_enc = _stream_and_finalize(real_base_engine, pcm, hint)
            assert state is not None
            assert state.language == "hi"
            assert _DEVANAGARI_RE.search(state.full_text)
            assert not _LATIN_RE.search(state.full_text)
            assert "today" not in state.full_text.lower()
            assert "system" not in state.full_text.lower()
            assert final_tw == 1
            assert final_enc == 1

    def test_hinglish_with_technical_terms_auto_detect(self, real_base_engine: SpeechEngine):
        pcm_tech = _mp3_to_pcm("hinglish_tech.mp3")
        state_1, tw_1, enc_1 = _stream_and_finalize(real_base_engine, pcm_tech, "auto")
        assert state_1 is not None
        assert state_1.language == "hi-en"
        assert _DEVANAGARI_RE.search(state_1.full_text)
        assert "live transcription application" in state_1.full_text.lower()
        assert "test" in state_1.full_text.lower()
        assert tw_1 == 1 and enc_1 == 1

        pcm_tech_2 = _mp3_to_pcm("hinglish_tech_2.mp3")
        state_2, tw_2, enc_2 = _stream_and_finalize(real_base_engine, pcm_tech_2, "auto")
        assert state_2 is not None
        assert "database backup" in state_2.full_text.lower()
        assert "production" in state_2.full_text.lower()
        assert "server" in state_2.full_text.lower()
        # Hindi verbs must not be translated to English 'Checked' or 'We Start'
        assert "we start" not in state_2.full_text.lower()
        assert tw_2 == 1 and enc_2 == 1

    def test_mixed_hindi_english_within_same_sentence(self, real_base_engine: SpeechEngine):
        pcm_multi = _mp3_to_pcm("hinglish_multi.mp3")
        state, tw_count, enc_count = _stream_and_finalize(real_base_engine, pcm_multi, "auto")
        assert state is not None
        assert state.language == "hi-en"
        assert _DEVANAGARI_RE.search(state.full_text)
        assert _LATIN_RE.search(state.full_text)
        assert "we need" in state.full_text.lower()
        assert tw_count == 1 and enc_count == 1

    def test_cross_language_english_then_hindi_and_reverse(self, real_base_engine: SpeechEngine):
        en_part = _mp3_to_pcm("switch_en_part.mp3")
        hi_part = _mp3_to_pcm("switch_hi_part.mp3")
        gap = np.zeros(int(0.65 * 16000), dtype=np.float32)

        s_en_hi, tw_1, enc_1 = _stream_and_finalize(
            real_base_engine, np.concatenate([en_part, gap, hi_part]), "auto"
        )
        assert s_en_hi is not None
        assert s_en_hi.language == "hi-en"
        assert "sprint review" in s_en_hi.full_text.lower()
        assert _DEVANAGARI_RE.search(s_en_hi.full_text)
        assert tw_1 == 1
        assert enc_1 <= 2

        s_hi_en, tw_2, enc_2 = _stream_and_finalize(
            real_base_engine, np.concatenate([hi_part, gap, en_part]), "auto"
        )
        assert s_hi_en is not None
        assert s_hi_en.language == "hi-en"
        assert _DEVANAGARI_RE.search(s_hi_en.full_text)
        assert "sprint review" in s_hi_en.full_text.lower()
        assert tw_2 == 1
        assert enc_2 <= 2
