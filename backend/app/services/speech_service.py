import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from app.core.config import settings
from app.services.audio_decoder import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes_to_pcm16k,
    is_audio_effectively_silent,
)

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PUNCTUATION_STRIP_RE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


@dataclass(slots=True)
class SegmentSnapshot:
    """Timestamped transcript segment returned to the client."""

    start: float
    end: float
    text: str
    language: str


@dataclass(slots=True)
class TranscriptStateUpdate:
    """Normalized state snapshot emitted over WebSocket."""

    confirmed_text: str
    interim_text: str
    full_text: str
    language: str
    detected_languages: list[str]
    language_probability: float
    duration: float
    is_final: bool
    has_speech: bool
    segments: list[SegmentSnapshot] = field(default_factory=list)


def _normalize_segment_text(text: str) -> str:
    tokens = [_PUNCTUATION_STRIP_RE.sub("", t).lower() for t in text.split()]
    return " ".join(t for t in tokens if t)


def _append_text_segment(base: str, addition: str) -> str:
    base_clean = base.strip()
    add_clean = addition.strip()
    if not add_clean:
        return base_clean
    if not base_clean:
        return add_clean
    if add_clean[0] in ",.!?;:।":
        return f"{base_clean}{add_clean}"
    return f"{base_clean} {add_clean}"


def classify_mixed_language(
    text: str,
    lang_counts: Counter[str],
    fallback_lang: str,
) -> tuple[str, list[str]]:
    """
    Detect whether the session is English, Hindi, mixed Hindi-English (hi-en),
    or another Whisper-detected language while preserving actual spoken script.
    """
    has_devanagari = bool(_DEVANAGARI_RE.search(text))
    has_latin = bool(_LATIN_RE.search(text))

    detected: list[str] = [
        lang for lang, _ in lang_counts.most_common() if lang and lang != "unknown"
    ]

    if (has_devanagari and has_latin) or ("hi" in detected and "en" in detected):
        ordered = ["hi", "en"] + [l for l in detected if l not in ("hi", "en")]
        return "hi-en", ordered

    if has_devanagari:
        ordered = ["hi"] + [l for l in detected if l != "hi"]
        return "hi", ordered

    if detected:
        return detected[0], detected

    if fallback_lang and fallback_lang != "unknown":
        return fallback_lang, [fallback_lang]

    return "auto", []


class SpeechEngine:
    """Thread-safe singleton manager for Faster-Whisper model loading and inference."""

    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

    def get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="whisper-worker",
                )
            return self._executor

    def shutdown(self) -> None:
        with self._executor_lock:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model
        with self._load_lock:
            if self._model is None:
                cache_dir = Path(settings.WHISPER_CACHE_DIR)
                cache_dir.mkdir(parents=True, exist_ok=True)
                logger.info(
                    "Loading Faster-Whisper model size=%s device=%s compute_type=%s cache=%s",
                    settings.WHISPER_MODEL_SIZE,
                    settings.WHISPER_DEVICE,
                    settings.WHISPER_COMPUTE_TYPE,
                    cache_dir,
                )
                self._model = WhisperModel(
                    settings.WHISPER_MODEL_SIZE,
                    device=settings.WHISPER_DEVICE,
                    compute_type=settings.WHISPER_COMPUTE_TYPE,
                    cpu_threads=settings.WHISPER_CPU_THREADS,
                    download_root=str(cache_dir),
                )
                logger.info("Faster-Whisper model loaded successfully.")
            return self._model

    def preload(self) -> None:
        """Eagerly load the Whisper model during startup."""
        self.get_model()

    def transcribe_window(
        self,
        audio_pcm: np.ndarray,
        language_hint: str | None = None,
        initial_prompt: str | None = None,
        beam_size: int = 1,
        allow_vad_fallback: bool = False,
    ) -> tuple[list[tuple[float, float, str]], str, float]:
        """
        Execute Faster-Whisper transcription on a 16kHz float32 PCM window.
        Strictly uses task='transcribe' (never translates) and vad_filter=True,
        retrying without VAD only when allow_vad_fallback is True (final pass).
        Uses fast greedy decoding (beam_size=1) during live updates and
        higher-precision beam search on finalization with temperature=0.0.
        """
        if audio_pcm.size == 0 or is_audio_effectively_silent(audio_pcm):
            return [], "unknown", 0.0

        lang_arg = None if not language_hint or language_hint == "auto" else language_hint
        # Only pass initial_prompt when explicit language is selected or context is long,
        # preventing a single English opener from biasing automatic Hindi detection.
        prompt_arg = (
            initial_prompt.strip()[-160:]
            if initial_prompt and initial_prompt.strip() and lang_arg is not None
            else None
        )

        model = self.get_model()
        original_duration = round(float(audio_pcm.size) / float(TARGET_SAMPLE_RATE), 2)
        vad_params = {
            "threshold": 0.3,
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 300,
        }

        def _run_transcribe(use_vad: bool) -> tuple[list[tuple[float, float, str]], str, float, float | None]:
            kwargs = {
                "task": "transcribe",
                "language": lang_arg,
                "beam_size": beam_size,
                "best_of": 1 if beam_size <= 1 else 2,
                "temperature": 0.0,
                "vad_filter": use_vad,
                "word_timestamps": False,
                "condition_on_previous_text": True,
                "initial_prompt": prompt_arg,
                "no_speech_threshold": 0.6,
                "log_prob_threshold": -1.0,
            }
            if use_vad:
                kwargs["vad_parameters"] = vad_params

            segments_iter, info = model.transcribe(audio_pcm, **kwargs)
            collected: list[tuple[float, float, str]] = []
            for seg in segments_iter:
                seg_text = (seg.text or "").strip()
                if not seg_text:
                    continue
                collected.append((float(seg.start), float(seg.end), seg_text))

            lang = getattr(info, "language", None) or "unknown"
            prob = float(getattr(info, "language_probability", 0.0) or 0.0)
            dur_after_vad = getattr(info, "duration_after_vad", None)
            dur_after_vad_val = round(float(dur_after_vad), 2) if dur_after_vad is not None else None
            logger.info(
                "Whisper pass (vad=%s): audio_dur=%.2fs duration_after_vad=%s segments=%d lang=%s (%.2f)",
                use_vad,
                original_duration,
                f"{dur_after_vad_val:.2f}s" if dur_after_vad_val is not None else "n/a",
                len(collected),
                lang,
                prob,
            )
            return collected, lang, prob, dur_after_vad_val

        with self._infer_lock:
            segment_tuples, detected_lang, lang_prob, duration_after_vad = _run_transcribe(True)

            # Retry once without VAD only on final transcription when non-silent audio was stripped
            if (
                allow_vad_fallback
                and not segment_tuples
                and duration_after_vad is not None
                and duration_after_vad <= 0.0
            ):
                logger.info(
                    "VAD removed all non-silent final audio (%.2fs); retrying once without VAD.",
                    original_duration,
                )
                segment_tuples, detected_lang, lang_prob, _ = _run_transcribe(False)

        return segment_tuples, detected_lang, lang_prob


speech_engine = SpeechEngine()


class StreamingTranscriptionSession:
    """
    Manages incremental MediaRecorder byte accumulation, PCM decoding,
    overlapping sliding-window transcription, and segment-boundary confirmation
    to minimize latency while avoiding missing or duplicated words.
    """

    def __init__(
        self,
        language_hint: str = "auto",
        initial_confirmed_text: str = "",
        prior_duration_sec: float = 0.0,
        engine: SpeechEngine | None = None,
    ) -> None:
        self.engine = engine or speech_engine
        self.language_hint = language_hint or "auto"
        self.max_buffer_bytes = settings.MAX_AUDIO_BUFFER_MB * 1024 * 1024

        self._raw_stream = bytearray()
        self._pcm = np.empty(0, dtype=np.float32)
        self._data_lock = threading.RLock()

        self.window_start_sec: float = 0.0
        self.last_transcribed_audio_sec: float = 0.0
        self.prior_duration_sec: float = max(0.0, prior_duration_sec)

        self.confirmed_text: str = initial_confirmed_text.strip()
        self.interim_text: str = ""
        self.prev_hypothesis_segments: list[tuple[float, float, str]] = []
        self.prev_hypothesis_lang: str = "unknown"
        self.confirmed_segments: list[SegmentSnapshot] = []

        self.lang_counts: Counter[str] = Counter()
        self.last_language: str = "auto"
        self.last_language_probability: float = 0.0
        self.is_paused: bool = False
        self.finalized: bool = False

    @property
    def current_stream_duration_sec(self) -> float:
        with self._data_lock:
            return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)

    @property
    def total_duration_sec(self) -> float:
        return round(self.prior_duration_sec + self.current_stream_duration_sec, 2)

    def reset_stream_for_reconnect(self, confirmed_text: str | None = None) -> None:
        """
        Carry over confirmed transcript and elapsed duration when a client
        restarts MediaRecorder after a temporary WebSocket disconnect.
        """
        self.prior_duration_sec = self.total_duration_sec
        if confirmed_text is not None and confirmed_text.strip():
            self.confirmed_text = confirmed_text.strip()
        elif self.interim_text:
            self.confirmed_text = _append_text_segment(self.confirmed_text, self.interim_text)
        self.interim_text = ""
        with self._data_lock:
            self._raw_stream.clear()
            self._pcm = np.empty(0, dtype=np.float32)
        self.window_start_sec = 0.0
        self.last_transcribed_audio_sec = 0.0
        self.prev_hypothesis_segments = []
        self.prev_hypothesis_lang = "unknown"

    def append_audio_chunk(self, chunk: bytes) -> None:
        """Append incoming binary MediaRecorder bytes to the active stream buffer."""
        if not chunk:
            return
        with self._data_lock:
            if len(self._raw_stream) + len(chunk) > self.max_buffer_bytes:
                raise ValueError(
                    f"Maximum single-stream audio buffer limit ({settings.MAX_AUDIO_BUFFER_MB} MB) exceeded."
                )
            self._raw_stream.extend(chunk)

    def decode_accumulated_audio(self, is_final: bool = False) -> float:
        """Decode accumulated container bytes into 16kHz mono float32 PCM."""
        with self._data_lock:
            if not self._raw_stream:
                return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
            raw_snapshot = bytes(self._raw_stream)

        decoded_pcm = decode_audio_bytes_to_pcm16k(raw_snapshot, is_final=is_final)
        with self._data_lock:
            if decoded_pcm.size >= self._pcm.size:
                self._pcm = decoded_pcm
            return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)

    def should_run_inference(self) -> bool:
        """Return True when enough new audio has arrived to justify a Whisper pass."""
        total_sec = self.current_stream_duration_sec
        window_dur = total_sec - self.window_start_sec
        if window_dur < settings.STREAM_MIN_AUDIO_SEC:
            return False
        if total_sec - self.last_transcribed_audio_sec < settings.STREAM_INFERENCE_INTERVAL_SEC:
            return False
        return True

    def process_window(self, force: bool = False, is_final: bool = False) -> TranscriptStateUpdate | None:
        """
        Decode buffered audio and run Faster-Whisper over [window_start_sec : end].
        Commits complete stabilized segments at natural pause boundaries so words
        are never sliced mid-syllable or duplicated across windows.
        """
        self.decode_accumulated_audio(is_final=is_final)
        with self._data_lock:
            total_sec = float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
            if not is_final and not force and not self.should_run_inference():
                return None
            start_idx = max(0, int(round(self.window_start_sec * TARGET_SAMPLE_RATE)))
            window_pcm = self._pcm[start_idx:].copy()
        window_dur = float(window_pcm.size) / float(TARGET_SAMPLE_RATE)

        if window_pcm.size == 0 or (not is_final and window_dur < 0.25):
            if is_final:
                self.finalized = True
                if self.interim_text:
                    self.confirmed_text = _append_text_segment(self.confirmed_text, self.interim_text)
                    self.interim_text = ""
                return self._build_state(is_final=True, has_speech=bool(self.confirmed_text))
            return None

        beam_size = 2 if (is_final and self.language_hint != "auto") else 1
        seg_tuples, detected_lang, lang_prob = self.engine.transcribe_window(
            audio_pcm=window_pcm,
            language_hint=self.language_hint,
            initial_prompt=self.confirmed_text or None,
            beam_size=beam_size,
            allow_vad_fallback=is_final,
        )

        self.last_transcribed_audio_sec = total_sec

        if not seg_tuples:
            if not is_final and window_dur > settings.STREAM_WINDOW_KEEP_SEC:
                self.window_start_sec = max(self.window_start_sec, total_sec - 2.0)
                self.prev_hypothesis_segments = []
            if is_final:
                self.finalized = True
                if self.interim_text:
                    self.confirmed_text = _append_text_segment(self.confirmed_text, self.interim_text)
                    self.interim_text = ""
                return self._build_state(is_final=True, has_speech=bool(self.confirmed_text))
            return self._build_state(is_final=False, has_speech=False)

        if detected_lang and detected_lang != "unknown" and lang_prob >= 0.35:
            self.lang_counts[detected_lang] += 1
            self.last_language = detected_lang
            self.last_language_probability = round(lang_prob, 3)

        abs_segments = [
            (self.window_start_sec + s, self.window_start_sec + e, text)
            for s, e, text in seg_tuples
        ]

        # Preserve prior stabilized segment(s) in their native script when a
        # cross-language switch occurs (e.g. English intro followed by Hindi)
        # so Whisper does not drop or phonetically transliterate the earlier segment.
        if (
            self.language_hint == "auto"
            and self.prev_hypothesis_segments
            and self.prev_hypothesis_lang not in ("unknown", "", detected_lang)
            and detected_lang != "unknown"
        ):
            safe_switch_cutoff = total_sec - 1.5
            preserved: list[tuple[float, float, str]] = []
            for p_start, p_end, p_text in self.prev_hypothesis_segments:
                if p_end <= safe_switch_cutoff:
                    # Preserve if skipped in new pass OR overlaps an early segment that switched script
                    overlaps_later_only = abs_segments[0][0] >= p_end - 0.3
                    replaced_by_new_lang = len(abs_segments) >= 2 and abs_segments[0][1] <= p_end + 0.5
                    if overlaps_later_only or replaced_by_new_lang:
                        preserved.append((p_start, p_end, p_text))
                    else:
                        break
                else:
                    break

            if preserved:
                cutoff_end = preserved[-1][1]
                for p_start, p_end, p_text in preserved:
                    self.confirmed_text = _append_text_segment(self.confirmed_text, p_text)
                    self.confirmed_segments.append(
                        SegmentSnapshot(
                            start=round(self.prior_duration_sec + p_start, 2),
                            end=round(self.prior_duration_sec + p_end, 2),
                            text=p_text,
                            language=self.prev_hypothesis_lang,
                        )
                    )
                self.window_start_sec = max(self.window_start_sec, cutoff_end)
                abs_segments = [s for s in abs_segments if s[1] > cutoff_end + 0.25]
                self.prev_hypothesis_segments = []

        if is_final:
            for abs_start, abs_end, seg_text in abs_segments:
                self.confirmed_text = _append_text_segment(self.confirmed_text, seg_text)
                self.confirmed_segments.append(
                    SegmentSnapshot(
                        start=round(self.prior_duration_sec + abs_start, 2),
                        end=round(self.prior_duration_sec + abs_end, 2),
                        text=seg_text,
                        language=detected_lang,
                    )
                )
            self.interim_text = ""
            self.prev_hypothesis_segments = []
            self.prev_hypothesis_lang = detected_lang
            self.window_start_sec = total_sec
            self.finalized = True
            return self._build_state(is_final=True, has_speech=True)

        # Commit ONLY complete stabilized segments (never slice inside a single active segment)
        safe_cutoff_sec = total_sec - settings.STREAM_COMMIT_MARGIN_SEC
        commit_count = 0

        if len(abs_segments) >= 2:
            limit = min(len(self.prev_hypothesis_segments), len(abs_segments) - 1)
            for idx in range(limit):
                prev_norm = _normalize_segment_text(self.prev_hypothesis_segments[idx][2])
                curr_norm = _normalize_segment_text(abs_segments[idx][2])
                if prev_norm != curr_norm:
                    break
                if abs_segments[idx][1] > safe_cutoff_sec:
                    break
                commit_count = idx + 1

        # Bounded window safety cap: if active window grew past STREAM_WINDOW_KEEP_SEC,
        # commit earlier completed segments even without prior exact match
        if window_dur > settings.STREAM_WINDOW_KEEP_SEC and len(abs_segments) >= 2:
            for idx in range(len(abs_segments) - 1):
                if abs_segments[idx][1] <= safe_cutoff_sec and idx + 1 > commit_count:
                    commit_count = idx + 1

        if commit_count > 0:
            committed_slice = abs_segments[:commit_count]
            for abs_start, abs_end, seg_text in committed_slice:
                self.confirmed_text = _append_text_segment(self.confirmed_text, seg_text)
                self.confirmed_segments.append(
                    SegmentSnapshot(
                        start=round(self.prior_duration_sec + abs_start, 2),
                        end=round(self.prior_duration_sec + abs_end, 2),
                        text=seg_text,
                        language=detected_lang,
                    )
                )
            self.window_start_sec = max(self.window_start_sec, committed_slice[-1][1])
            remaining_segments = abs_segments[commit_count:]
        else:
            remaining_segments = abs_segments

        self.prev_hypothesis_segments = remaining_segments
        self.prev_hypothesis_lang = detected_lang
        self.interim_text = " ".join(s[2] for s in remaining_segments).strip()
        return self._build_state(is_final=False, has_speech=True)

    def _build_state(self, is_final: bool, has_speech: bool) -> TranscriptStateUpdate:
        full_text = _append_text_segment(self.confirmed_text, self.interim_text)
        primary_lang, detected_langs = classify_mixed_language(
            text=full_text,
            lang_counts=self.lang_counts,
            fallback_lang=self.last_language,
        )
        return TranscriptStateUpdate(
            confirmed_text=self.confirmed_text,
            interim_text=self.interim_text,
            full_text=full_text,
            language=primary_lang,
            detected_languages=detected_langs,
            language_probability=self.last_language_probability,
            duration=self.total_duration_sec,
            is_final=is_final,
            has_speech=has_speech,
            segments=list(self.confirmed_segments[-25:]),
        )
