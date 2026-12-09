import inspect
import logging
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

from app.core.config import settings
from app.services.audio_decoder import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes_to_pcm16k,
    is_audio_effectively_silent,
)

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_EDGE_PUNCT_RE = re.compile(
    r"^[\s.,!?;:'\"()\[\]{}<>«»“”‘’—–\-।॥/\\]+|[\s.,!?;:'\"()\[\]{}<>«»“”‘’—–\-।॥/\\]+$"
)

PRIMARY_LANGUAGES = frozenset({"hi", "en"})
PRIMARY_MIN_CONFIDENCE = 0.36
PRIMARY_RECOVER_MIN_CONFIDENCE = 0.20
OTHER_LANG_MIN_CONFIDENCE = 0.72
OTHER_LANG_MIN_DURATION_SEC = 2.5
_HINDI_SCRIPT_ANCHOR = "नमस्ते, हिंदी और English।"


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
    tokens = [_EDGE_PUNCT_RE.sub("", t).lower() for t in text.split()]
    return " ".join(t for t in tokens if t)


def _deduplicate_overlap_prefix(
    confirmed_text: str,
    new_text: str,
    allow_single_word: bool = True,
    max_overlap_words: int = 18,
) -> str:
    """
    Strip leading words from new_text when they overlap with trailing words of
    confirmed_text (case- and punctuation-insensitive, safe for Devanagari & Latin).
    """
    tail_raw = confirmed_text.strip().split()
    head_raw = new_text.strip().split()
    if not tail_raw or not head_raw:
        return new_text.strip()

    tail_norm = [_EDGE_PUNCT_RE.sub("", t).lower() for t in tail_raw]
    head_norm = [_EDGE_PUNCT_RE.sub("", t).lower() for t in head_raw]

    max_k = min(len(tail_norm), len(head_norm), max_overlap_words)
    for k in range(max_k, 0, -1):
        suffix = tail_norm[-k:]
        if not any(suffix):
            continue
        if suffix == head_norm[:k]:
            if k == 1:
                if not allow_single_word:
                    continue
                stripped_tail = tail_raw[-1].rstrip("\"'”’»)]}")
                if stripped_tail.endswith((".", "?", "!", "।", "॥", ",", ";", ":", "—", "–", "-")):
                    continue
                if len(tail_norm[-1]) == 1 and tail_raw[-1] != head_raw[0]:
                    continue
            return " ".join(head_raw[k:]).strip()
    return new_text.strip()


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


def resolve_auto_language(
    top_lang: str,
    top_prob: float,
    all_language_probs: list[tuple[str, float]] | None = None,
    audio_duration_sec: float = 0.0,
    session_prior_lang: str | None = None,
) -> tuple[str, float, bool]:
    """
    Validate Whisper's unconstrained language prediction for Auto-Detect mode.

    - Accepts primary supported languages (hi/en) when confidence is sufficient.
    - Requires high confidence (>= 0.72 on >= 2.5s audio, or >= 0.85) before
      accepting languages outside {hi, en} so brief/noisy audio does not get
      tagged as unrelated languages like 'hu' or 'zh'.
    - Recovers 'hi' or 'en' from all_language_probs when an unsupported top guess
      is weak and a primary candidate has substantial support, while returning
      'unknown' (never forcing all clips to English) on low-confidence noise.
    """
    norm_top = (top_lang or "").strip().lower()
    prob = float(top_prob or 0.0)
    if not norm_top or norm_top in {"unknown", "auto"}:
        return "unknown", 0.0, False

    prob_map: dict[str, float] = {}
    if all_language_probs:
        for code, p in all_language_probs:
            norm_code = (code or "").strip().lower()
            if norm_code:
                prob_map[norm_code] = float(p or 0.0)
    prob_map.setdefault(norm_top, prob)

    en_prob = prob_map.get("en", 0.0)
    hi_prob = prob_map.get("hi", 0.0)
    ur_prob = prob_map.get("ur", 0.0)
    mr_prob = prob_map.get("mr", 0.0)
    ne_prob = prob_map.get("ne", 0.0)
    # Spoken Hindi/Hindustani often splits softmax mass across ur/mr/ne in tiny/base models
    hi_cluster_prob = (
        hi_prob
        + (0.55 * ur_prob if (hi_prob >= 0.08 or ur_prob >= 0.20) else 0.0)
        + (0.35 * (mr_prob + ne_prob) if (hi_prob >= 0.06 or (mr_prob + ne_prob) >= 0.25) else 0.0)
    )

    if norm_top in PRIMARY_LANGUAGES:
        # Preserve Hindi session continuity when English loanwords appear in Hinglish:
        # only switch an established Hindi session to English on strong English evidence.
        if (
            session_prior_lang == "hi"
            and norm_top == "en"
            and not (en_prob >= 0.80 and hi_cluster_prob < 0.15)
            and en_prob < 0.88
        ):
            hi_keep_prob = hi_prob if hi_prob >= 0.08 else max(hi_cluster_prob, 0.25)
            return "hi", hi_keep_prob, False
        if prob >= PRIMARY_MIN_CONFIDENCE:
            return norm_top, prob, True
        # Code-switched Hinglish splits Whisper mass across hi & en
        if (en_prob + hi_cluster_prob) >= 0.44 and min(en_prob, hi_cluster_prob) >= 0.12:
            if hi_cluster_prob > en_prob and hi_prob >= 0.08:
                return "hi", hi_prob, True
            return "en", en_prob, True
        if (
            session_prior_lang in PRIMARY_LANGUAGES
            and norm_top == session_prior_lang
            and prob >= 0.25
        ):
            return session_prior_lang, prob, False
        return "unknown", prob, False

    # Unsupported/other language: accept only at genuinely high confidence
    if prob >= OTHER_LANG_MIN_CONFIDENCE and (
        audio_duration_sec >= OTHER_LANG_MIN_DURATION_SEC or prob >= 0.85
    ):
        return norm_top, prob, True

    if hi_cluster_prob > en_prob and (hi_prob >= 0.08 or ur_prob >= 0.20):
        best_primary = "hi"
        best_prob = hi_prob if hi_prob >= 0.08 else hi_cluster_prob
        comp_score = hi_cluster_prob
    else:
        best_primary = "en"
        best_prob = en_prob
        comp_score = en_prob

    if comp_score >= PRIMARY_RECOVER_MIN_CONFIDENCE and (
        comp_score >= prob * 0.42 or (en_prob + hi_cluster_prob) >= 0.32
    ):
        return best_primary, best_prob, comp_score >= 0.28

    if (
        session_prior_lang in PRIMARY_LANGUAGES
        and prob_map.get(session_prior_lang, 0.0) >= 0.16
    ):
        return session_prior_lang, prob_map[session_prior_lang], False

    return "unknown", prob, False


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
        lang for lang, _ in lang_counts.most_common() if lang and lang not in ("unknown", "auto")
    ]

    if (has_devanagari and has_latin) or ("hi" in detected and "en" in detected):
        ordered = ["hi", "en"] + [l for l in detected if l not in ("hi", "en")]
        return "hi-en", ordered

    if has_devanagari:
        ordered = ["hi"] + [l for l in detected if l != "hi"]
        return "hi", ordered

    if detected:
        return detected[0], detected

    if fallback_lang and fallback_lang in PRIMARY_LANGUAGES:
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
        session_prior_lang: str | None = None,
        word_timestamps_out: list[tuple[float, float, str]] | None = None,
    ) -> tuple[list[tuple[float, float, str]], str, float]:
        """
        Execute Faster-Whisper transcription on a 16kHz float32 PCM window.
        Strictly uses task='transcribe' (never translates) and vad_filter=True,
        retrying without VAD only when allow_vad_fallback is True (final pass).
        Uses fast greedy decoding (beam_size=1) during live updates,
        temperature=0.0, and confidence-validated language resolution in auto mode
        without blindly decoding with rejected unsupported languages.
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
        has_native_detect = callable(getattr(model, "detect_language", None))
        use_word_timestamps = word_timestamps_out is not None

        def _run_transcribe(
            use_vad: bool,
        ) -> tuple[
            list[tuple[float, float, str]],
            str,
            float,
            float | None,
            list[tuple[float, float, str]],
            bool,
        ]:
            decode_lang = lang_arg
            resolved_lang_override: str | None = None
            resolved_prob_override: float | None = None
            prob_map: dict[str, float] = {}
            detect_dur = original_duration
            detect_target_audio = audio_pcm
            is_final_recovery = False

            if use_vad and has_native_detect:
                speech_chunks = get_speech_timestamps(audio_pcm, VadOptions(**vad_params))
                if not speech_chunks:
                    logger.info(
                        "Whisper pass (vad=True): audio_dur=%.2fs duration_after_vad=0.00s segments=0 lang=unknown (0.00)",
                        original_duration,
                    )
                    return [], "unknown", 0.0, 0.0, [], False
                vad_chunks, _ = collect_chunks(audio_pcm, speech_chunks)
                vad_audio = (
                    np.concatenate(vad_chunks, axis=0)
                    if vad_chunks
                    else np.empty(0, dtype=np.float32)
                )
                detect_dur = round(float(vad_audio.size) / float(TARGET_SAMPLE_RATE), 2)
                if detect_dur <= 0.0:
                    return [], "unknown", 0.0, 0.0, [], False
                # Give detect_language unchopped window context when VAD leaves a brief snippet
                detect_target_audio = (
                    audio_pcm
                    if (detect_dur < 1.2 and original_duration >= 1.5)
                    else vad_audio
                )

            if lang_arg is None and has_native_detect:
                raw_lang, raw_prob, all_probs = model.detect_language(
                    audio=detect_target_audio,
                    vad_filter=False,
                )
                if all_probs:
                    for code, p in all_probs:
                        norm_code = (code or "").strip().lower()
                        if norm_code:
                            prob_map[norm_code] = float(p or 0.0)
                resolved_lang, resolved_prob, _ = resolve_auto_language(
                    top_lang=raw_lang,
                    top_prob=raw_prob,
                    all_language_probs=all_probs,
                    audio_duration_sec=detect_dur,
                    session_prior_lang=session_prior_lang,
                )
                if resolved_lang != "unknown":
                    decode_lang = resolved_lang
                    resolved_lang_override = resolved_lang
                    resolved_prob_override = resolved_prob
                else:
                    en_prob = prob_map.get("en", 0.0)
                    hi_prob = prob_map.get("hi", 0.0)
                    ur_prob = prob_map.get("ur", 0.0)
                    mr_prob = prob_map.get("mr", 0.0)
                    ne_prob = prob_map.get("ne", 0.0)
                    hi_score = (
                        hi_prob
                        + (0.55 * ur_prob if (hi_prob >= 0.08 or ur_prob >= 0.20) else 0.0)
                        + (0.35 * (mr_prob + ne_prob) if hi_prob >= 0.06 else 0.0)
                    )
                    recover_floor = 0.15 if allow_vad_fallback else 0.20

                    if session_prior_lang in PRIMARY_LANGUAGES:
                        decode_lang = session_prior_lang
                    elif max(en_prob, hi_score) >= recover_floor:
                        decode_lang = (
                            "hi"
                            if (hi_score > en_prob and (hi_prob >= 0.08 or ur_prob >= 0.20))
                            else "en"
                        )
                    else:
                        log_prefix = (
                            "Final auto window indeterminate"
                            if allow_vad_fallback
                            else "Deferring unresolved auto window"
                        )
                        logger.info(
                            "%s (dur=%.2fs raw_lang=%s prob=%.2f).",
                            log_prefix,
                            detect_dur,
                            raw_lang,
                            float(raw_prob or 0.0),
                        )
                        return [], "unknown", 0.0, detect_dur, [], True

                    is_final_recovery = True
                    resolved_lang_override = "unknown"
                    resolved_prob_override = prob_map.get(decode_lang, float(raw_prob or 0.0))

            effective_prompt = prompt_arg
            if decode_lang == "hi":
                if initial_prompt and _DEVANAGARI_RE.search(initial_prompt):
                    effective_prompt = initial_prompt.strip()[-160:]
                else:
                    effective_prompt = _HINDI_SCRIPT_ANCHOR

            kwargs = {
                "task": "transcribe",
                "language": decode_lang,
                "beam_size": beam_size,
                "best_of": 1 if beam_size <= 1 else 2,
                "temperature": (0.0, 0.2) if allow_vad_fallback else 0.0,
                "compression_ratio_threshold": 2.2,
                "vad_filter": use_vad,
                "word_timestamps": use_word_timestamps,
                "condition_on_previous_text": False,
                "repetition_penalty": 1.02,
                "no_repeat_ngram_size": 6,
                "initial_prompt": effective_prompt,
                "no_speech_threshold": 0.6,
                "log_prob_threshold": -1.0,
            }
            if use_vad:
                kwargs["vad_parameters"] = vad_params

            transcribe_audio = (
                np.concatenate(
                    [audio_pcm, np.zeros(int(0.4 * TARGET_SAMPLE_RATE), dtype=np.float32)]
                )
                if allow_vad_fallback
                else audio_pcm
            )
            segments_iter, info = model.transcribe(transcribe_audio, **kwargs)
            collected: list[tuple[float, float, str]] = []
            collected_words: list[tuple[float, float, str]] = []
            for seg in segments_iter:
                seg_text = (seg.text or "").strip()
                if not seg_text:
                    continue
                seg_start = max(0.0, min(original_duration, float(seg.start)))
                seg_end = max(seg_start, min(original_duration, float(seg.end)))
                collected.append((seg_start, seg_end, seg_text))
                if use_word_timestamps:
                    seg_words = getattr(seg, "words", None) or []
                    for w in seg_words:
                        w_text = (getattr(w, "word", "") or "").strip()
                        if w_text:
                            collected_words.append((float(w.start), float(w.end), w_text))

            dur_after_vad = getattr(info, "duration_after_vad", None)
            dur_after_vad_val = (
                round(float(dur_after_vad), 2)
                if dur_after_vad is not None
                else (detect_dur if use_vad and has_native_detect else None)
            )

            if lang_arg is not None:
                lang = lang_arg
                prob = float(getattr(info, "language_probability", 1.0) or 1.0)
            elif resolved_lang_override is not None:
                lang = resolved_lang_override
                prob = float(resolved_prob_override or 0.0)
                if not collected:
                    lang = "unknown"
                    prob = 0.0
                elif lang == "unknown":
                    joined = " ".join(s[2] for s in collected)
                    if _DEVANAGARI_RE.search(joined):
                        lang = "hi"
                        prob = prob_map.get("hi", prob)
                    elif is_final_recovery and decode_lang in PRIMARY_LANGUAGES:
                        cand_prob = prob_map.get(decode_lang, 0.0)
                        if session_prior_lang == decode_lang or (
                            cand_prob >= 0.25 and bool(re.search(r"[A-Za-z]{2,}", joined))
                        ):
                            lang = decode_lang
                            prob = cand_prob
            else:
                raw_lang = getattr(info, "language", None) or "unknown"
                raw_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                all_probs = getattr(info, "all_language_probs", None)
                resolved_lang, resolved_prob, _ = resolve_auto_language(
                    top_lang=raw_lang,
                    top_prob=raw_prob,
                    all_language_probs=all_probs,
                    audio_duration_sec=dur_after_vad_val if dur_after_vad_val is not None else original_duration,
                    session_prior_lang=session_prior_lang,
                )
                if not collected:
                    lang = "unknown"
                    prob = 0.0
                elif resolved_lang == "unknown" and _DEVANAGARI_RE.search(" ".join(s[2] for s in collected)):
                    lang = "hi"
                    prob = resolved_prob
                else:
                    lang = resolved_lang
                    prob = resolved_prob

            logger.info(
                "Whisper pass (vad=%s): audio_dur=%.2fs duration_after_vad=%s segments=%d lang=%s (%.2f)",
                use_vad,
                original_duration,
                f"{dur_after_vad_val:.2f}s" if dur_after_vad_val is not None else "n/a",
                len(collected),
                lang,
                prob,
            )
            return collected, lang, prob, dur_after_vad_val, collected_words, False

        with self._infer_lock:
            (
                segment_tuples,
                detected_lang,
                lang_prob,
                duration_after_vad,
                final_words,
                skipped_for_noise,
            ) = _run_transcribe(True)

            # Retry once without VAD on final pass if VAD stripped all or nearly all speech
            vad_heavily_stripped = (
                duration_after_vad is None
                or duration_after_vad <= 0.5
                or (original_duration >= 2.0 and duration_after_vad < original_duration * 0.6)
            )
            if (
                allow_vad_fallback
                and not segment_tuples
                and not skipped_for_noise
                and vad_heavily_stripped
            ):
                logger.info(
                    "VAD removed speech on final audio (audio=%.2fs, after_vad=%s); retrying once without VAD.",
                    original_duration,
                    f"{duration_after_vad:.2f}s" if duration_after_vad is not None else "n/a",
                )
                segment_tuples, detected_lang, lang_prob, _, final_words, _ = _run_transcribe(False)

        if word_timestamps_out is not None and final_words:
            word_timestamps_out.extend(final_words)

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
        self._decoded_raw_len: int = 0
        self._decoded_final: bool = False
        self._inferring: bool = False
        self._data_lock = threading.RLock()

        try:
            sig = inspect.signature(self.engine.transcribe_window)
            self._supports_prior_lang_kw = "session_prior_lang" in sig.parameters
            self._supports_word_ts_kw = "word_timestamps_out" in sig.parameters
        except (TypeError, ValueError):
            self._supports_prior_lang_kw = False
            self._supports_word_ts_kw = False

        self.window_start_sec: float = 0.0
        self.last_transcribed_audio_sec: float = 0.0
        self.prior_duration_sec: float = max(0.0, prior_duration_sec)

        self.confirmed_text: str = initial_confirmed_text.strip()
        self.interim_text: str = ""
        self.prev_hypothesis_segments: list[tuple[float, float, str]] = []
        self.prev_hypothesis_lang: str = "unknown"
        self.confirmed_segments: list[SegmentSnapshot] = []
        self._window_anchors: list[tuple[float, list[str]]] = []
        self._overlap_retained: bool = False

        self.lang_counts: Counter[str] = Counter()
        self.last_language: str = self.language_hint if self.language_hint in PRIMARY_LANGUAGES else "auto"
        self.last_language_probability: float = 0.0
        self.is_paused: bool = False
        self.finalized: bool = False

    def is_inferring(self) -> bool:
        return self._inferring

    def has_undecoded_bytes(self) -> bool:
        with self._data_lock:
            return len(self._raw_stream) > self._decoded_raw_len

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
            self._decoded_raw_len = 0
            self._decoded_final = False
        self.window_start_sec = 0.0
        self.last_transcribed_audio_sec = 0.0
        self.prev_hypothesis_segments = []
        self.prev_hypothesis_lang = "unknown"
        self._window_anchors = []
        self._overlap_retained = False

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
        """Decode accumulated container bytes into 16kHz mono float32 PCM (skipping if unchanged)."""
        with self._data_lock:
            if not self._raw_stream:
                return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
            raw_len = len(self._raw_stream)
            if raw_len == self._decoded_raw_len and (not is_final or self._decoded_final):
                return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
            raw_snapshot = bytes(self._raw_stream)

        decoded_pcm = decode_audio_bytes_to_pcm16k(raw_snapshot, is_final=is_final)
        del raw_snapshot
        with self._data_lock:
            if decoded_pcm.size >= self._pcm.size:
                self._pcm = decoded_pcm
            if decoded_pcm.size > 0 or is_final:
                self._decoded_raw_len = raw_len
            if is_final:
                self._decoded_final = True
            return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)

    def should_run_inference(self) -> bool:
        """Return True when enough new audio has arrived to justify a Whisper pass."""
        total_sec = self.current_stream_duration_sec
        window_dur = total_sec - self.window_start_sec
        min_audio = (
            max(settings.STREAM_MIN_AUDIO_SEC, 2.0)
            if (self.language_hint == "auto" and self.last_transcribed_audio_sec == 0.0)
            else settings.STREAM_MIN_AUDIO_SEC
        )
        if window_dur < min_audio:
            return False

        interval = settings.STREAM_INFERENCE_INTERVAL_SEC
        if self.language_hint == "auto" and self.last_transcribed_audio_sec == 0.0:
            interval = max(interval, 2.0)
        elif total_sec >= 45.0:
            interval = max(interval, 3.6)
        elif total_sec >= 15.0:
            interval = max(interval, 2.8)

        if total_sec - self.last_transcribed_audio_sec < interval:
            return False
        return True

    def _strip_overlap_from_segments(
        self,
        abs_segments: list[tuple[float, float, str]],
    ) -> list[tuple[float, float, str]]:
        """Deduplicate leading overlap words repeated across retained overlapping windows."""
        if not self._overlap_retained or not self.confirmed_text or not abs_segments:
            return abs_segments
        if abs_segments[0][0] > self.window_start_sec + 5.0:
            return abs_segments

        result = list(abs_segments)
        while result:
            seg_start, seg_end, seg_text = result[0]
            deduped = _deduplicate_overlap_prefix(self.confirmed_text, seg_text)
            if deduped:
                result[0] = (seg_start, seg_end, deduped)
                return result
            result.pop(0)
        return []

    def _finalize_session(self) -> TranscriptStateUpdate:
        """Finalize session cleanly while preserving and deduplicating any pending interim words."""
        self.finalized = True
        if self.interim_text:
            cleaned = _deduplicate_overlap_prefix(
                self.confirmed_text,
                self.interim_text,
                allow_single_word=self._overlap_retained,
            )
            if cleaned:
                self.confirmed_text = _append_text_segment(self.confirmed_text, cleaned)
            self.interim_text = ""
        self._overlap_retained = False
        self._window_anchors = []
        return self._build_state(is_final=True, has_speech=bool(self.confirmed_text))

    def process_window(self, force: bool = False, is_final: bool = False) -> TranscriptStateUpdate | None:
        """
        Decode buffered audio and run Faster-Whisper over [window_start_sec : end].
        Commits complete stabilized segments at natural pause boundaries or verified
        word timestamps / overlapping anchors so words are never lost or duplicated.
        """
        self._inferring = True
        word_timestamps_rel: list[tuple[float, float, str]] = []
        try:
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
                    return self._finalize_session()
                return None

            beam_size = 2 if is_final else 1
            prior_lang: str | None = None
            if self.language_hint == "auto" and self.lang_counts:
                if (
                    self.prev_hypothesis_lang in PRIMARY_LANGUAGES
                    and self.lang_counts.get(self.prev_hypothesis_lang, 0) > 0
                ):
                    prior_lang = self.prev_hypothesis_lang
                else:
                    top_prior = self.lang_counts.most_common(1)[0][0]
                    if top_prior in PRIMARY_LANGUAGES:
                        prior_lang = top_prior

            transcribe_kwargs: dict = {
                "audio_pcm": window_pcm,
                "language_hint": self.language_hint,
                "initial_prompt": self.confirmed_text or None,
                "beam_size": beam_size,
                "allow_vad_fallback": is_final,
            }
            if self._supports_prior_lang_kw and prior_lang is not None:
                transcribe_kwargs["session_prior_lang"] = prior_lang
            if self._supports_word_ts_kw and not is_final and window_dur > 20.0:
                transcribe_kwargs["word_timestamps_out"] = word_timestamps_rel

            seg_tuples, detected_lang, lang_prob = self.engine.transcribe_window(**transcribe_kwargs)
        finally:
            self._inferring = False

        self.last_transcribed_audio_sec = total_sec

        if not seg_tuples:
            if (
                not is_final
                and window_dur > settings.STREAM_WINDOW_KEEP_SEC
                and not self.interim_text
                and not self.prev_hypothesis_segments
                and window_pcm.size > int(2.5 * TARGET_SAMPLE_RATE)
                and is_audio_effectively_silent(window_pcm[: -int(2.0 * TARGET_SAMPLE_RATE)])
            ):
                self.window_start_sec = max(self.window_start_sec, total_sec - 2.0)
                self._overlap_retained = False
                self.prev_hypothesis_segments = []
            if is_final:
                return self._finalize_session()
            return self._build_state(is_final=False, has_speech=bool(self.confirmed_text))

        accept_lang = False
        if detected_lang and detected_lang not in ("unknown", "auto"):
            if self.language_hint != "auto":
                accept_lang = True
            elif detected_lang in PRIMARY_LANGUAGES and lang_prob >= 0.25:
                accept_lang = True
            elif lang_prob >= OTHER_LANG_MIN_CONFIDENCE:
                accept_lang = True

        if accept_lang:
            self.lang_counts[detected_lang] += 1
            self.last_language = detected_lang
            self.last_language_probability = round(lang_prob, 3)

        abs_segments = [
            (self.window_start_sec + s, self.window_start_sec + e, text)
            for s, e, text in seg_tuples
        ]
        abs_segments = self._strip_overlap_from_segments(abs_segments)
        if not abs_segments:
            if is_final:
                return self._finalize_session()
            return self._build_state(is_final=False, has_speech=bool(self.confirmed_text))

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
                    replaced_multi = len(abs_segments) >= 2 and abs_segments[0][1] <= p_end + 0.5
                    replaced_single_span = (
                        len(abs_segments) == 1
                        and abs_segments[0][0] < p_end - 0.3
                        and abs_segments[0][1] > p_end + 0.8
                        and len(p_text.split()) >= 2
                        and (p_end - p_start) >= 0.8
                    )
                    if overlaps_later_only or replaced_multi or replaced_single_span:
                        preserved.append((p_start, p_end, p_text))
                    else:
                        break
                else:
                    break

            if preserved:
                cutoff_end = preserved[-1][1]
                spanned_single = (
                    len(abs_segments) == 1 and abs_segments[0][0] < cutoff_end - 0.3
                )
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
                self._overlap_retained = False
                self.prev_hypothesis_segments = []

                if spanned_single:
                    if is_final and (total_sec - self.window_start_sec) >= 0.4:
                        with self._data_lock:
                            tail_idx = max(
                                0, int(round(self.window_start_sec * TARGET_SAMPLE_RATE))
                            )
                            tail_pcm = self._pcm[tail_idx:].copy()
                        tail_kwargs: dict = {
                            "audio_pcm": tail_pcm,
                            "language_hint": (
                                detected_lang
                                if detected_lang in PRIMARY_LANGUAGES
                                else self.language_hint
                            ),
                            "initial_prompt": None,
                            "beam_size": beam_size,
                            "allow_vad_fallback": True,
                        }
                        if self._supports_prior_lang_kw and detected_lang in PRIMARY_LANGUAGES:
                            tail_kwargs["session_prior_lang"] = detected_lang
                        tail_segs, tail_lang, tail_prob = self.engine.transcribe_window(
                            **tail_kwargs
                        )
                        if tail_lang and tail_lang not in ("unknown", "auto"):
                            detected_lang = tail_lang
                            lang_prob = tail_prob
                            self.lang_counts[detected_lang] += 1
                            self.last_language = detected_lang
                            self.last_language_probability = round(lang_prob, 3)
                        abs_segments = [
                            (self.window_start_sec + s, self.window_start_sec + e, text)
                            for s, e, text in tail_segs
                        ]
                    else:
                        abs_segments = []
                else:
                    abs_segments = [s for s in abs_segments if s[1] > cutoff_end + 0.25]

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
            self._overlap_retained = False
            self._window_anchors = []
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

        # Single completed segment followed by trailing silence (>= 2.5s) can also commit safely
        if (
            commit_count == 0
            and len(abs_segments) == 1
            and abs_segments[0][1] <= total_sec - max(settings.STREAM_COMMIT_MARGIN_SEC, 2.5)
        ):
            is_stable = (
                len(self.prev_hypothesis_segments) >= 1
                and _normalize_segment_text(self.prev_hypothesis_segments[0][2])
                == _normalize_segment_text(abs_segments[0][2])
            )
            if is_stable or window_dur > settings.STREAM_WINDOW_KEEP_SEC:
                commit_count = 1

        if commit_count > 0:
            committed_slice = abs_segments[:commit_count]
            for abs_start, abs_end, seg_text in committed_slice:
                clean_seg = _deduplicate_overlap_prefix(
                    self.confirmed_text,
                    seg_text,
                    allow_single_word=False,
                )
                if clean_seg:
                    self.confirmed_text = _append_text_segment(self.confirmed_text, clean_seg)
                    self.confirmed_segments.append(
                        SegmentSnapshot(
                            start=round(self.prior_duration_sec + abs_start, 2),
                            end=round(self.prior_duration_sec + abs_end, 2),
                            text=clean_seg,
                            language=detected_lang,
                        )
                    )
            backed_off = False
            next_start = committed_slice[-1][1]
            if commit_count < len(abs_segments):
                next_seg_start = abs_segments[commit_count][0]
                if next_start > next_seg_start - 0.12:
                    adjusted = max(committed_slice[-1][0] + 0.05, next_seg_start - 0.12)
                    backed_off = adjusted < committed_slice[-1][1]
                    next_start = adjusted
            self.window_start_sec = max(self.window_start_sec, next_start)
            self._window_anchors = [
                (t, w) for t, w in self._window_anchors if t > self.window_start_sec + 4.0
            ]
            self._overlap_retained = backed_off or (
                commit_count < len(abs_segments)
                and (abs_segments[commit_count][0] - committed_slice[-1][1]) < 0.25
            )
            remaining_segments = abs_segments[commit_count:]
        elif window_dur > 22.0 and len(abs_segments) == 1:
            seg_start, seg_end, seg_text = abs_segments[0]
            curr_words = seg_text.split()
            committed_via_boundary = False

            # Strategy 1: Prefer actual word-level timestamps when available from Whisper
            if len(word_timestamps_rel) >= 6:
                abs_words = [
                    (self.window_start_sec + ws, self.window_start_sec + we, wt)
                    for ws, we, wt in word_timestamps_rel
                ]
                word_cutoff = total_sec - max(settings.STREAM_COMMIT_MARGIN_SEC, 3.0)
                cut_idx = -1
                for idx in range(len(abs_words) - 2):
                    if abs_words[idx][1] <= word_cutoff:
                        cut_idx = idx
                    else:
                        break
                if cut_idx >= 1:
                    # Step back briefly (<= 4s, never near window start) if a clause/pause boundary exists
                    for probe in range(cut_idx, max(1, cut_idx - 4) - 1, -1):
                        if (
                            abs_words[cut_idx][1] - abs_words[probe][1] > 4.0
                            or abs_words[probe][1] < self.window_start_sec + 6.0
                        ):
                            break
                        pause_after = abs_words[probe + 1][0] - abs_words[probe][1]
                        if abs_words[probe][2].endswith((".", "?", "!", "।", ",")) or pause_after >= 0.12:
                            cut_idx = probe
                            break
                    raw_commit = " ".join(w[2] for w in abs_words[: cut_idx + 1]).strip()
                    clean_commit = _deduplicate_overlap_prefix(self.confirmed_text, raw_commit)
                    tail_words_wt = [w[2] for w in abs_words[cut_idx + 1 :]]
                    tail_text = " ".join(tail_words_wt).strip()
                    word_end_sec = abs_words[cut_idx][1]
                    # Advance to identified word end minus 0.6s acoustic overlap safety margin
                    next_start_sec = max(self.window_start_sec, word_end_sec - 0.6)
                    if next_start_sec > self.window_start_sec + 1.0 and clean_commit:
                        self.confirmed_text = _append_text_segment(self.confirmed_text, clean_commit)
                        self.confirmed_segments.append(
                            SegmentSnapshot(
                                start=round(self.prior_duration_sec + seg_start, 2),
                                end=round(self.prior_duration_sec + word_end_sec, 2),
                                text=clean_commit,
                                language=detected_lang,
                            )
                        )
                        self.window_start_sec = next_start_sec
                        self._overlap_retained = True
                        self._window_anchors = []
                        remaining_segments = (
                            [(next_start_sec, seg_end, tail_text)] if tail_text else []
                        )
                        committed_via_boundary = True

            # Strategy 2: Anchored prefix verification + retained audio overlap + prefix deduplication
            if not committed_via_boundary and len(curr_words) >= 4:
                curr_norm = [_EDGE_PUNCT_RE.sub("", w).lower() for w in curr_words]
                chosen_anchor: tuple[float, int] | None = None
                for anchor_end_sec, anchor_words in reversed(self._window_anchors):
                    if (
                        anchor_end_sec < self.window_start_sec + 6.0
                        or anchor_end_sec > total_sec - 3.5
                        or len(anchor_words) < 3
                    ):
                        continue
                    safe_prefix_len = len(anchor_words) - 1
                    anchor_norm = [_EDGE_PUNCT_RE.sub("", w).lower() for w in anchor_words[:safe_prefix_len]]
                    limit = min(len(anchor_norm), len(curr_norm) - 2)
                    match_len = 0
                    for idx in range(limit):
                        if anchor_norm[idx] != curr_norm[idx]:
                            break
                        match_len = idx + 1
                    if match_len >= 2:
                        chosen_anchor = (anchor_end_sec, match_len)
                        break

                if chosen_anchor is not None:
                    anchor_end_sec, match_len = chosen_anchor
                    raw_commit = " ".join(curr_words[:match_len]).strip()
                    clean_commit = _deduplicate_overlap_prefix(self.confirmed_text, raw_commit)
                    tail_text = " ".join(curr_words[match_len:]).strip()
                    # Retain >= 3.0s audio overlap before anchor_end_sec so no word boundary is ever skipped
                    next_start_sec = max(self.window_start_sec, anchor_end_sec - 3.0)
                    if next_start_sec > self.window_start_sec + 1.0 and clean_commit:
                        self.confirmed_text = _append_text_segment(self.confirmed_text, clean_commit)
                        self.confirmed_segments.append(
                            SegmentSnapshot(
                                start=round(self.prior_duration_sec + seg_start, 2),
                                end=round(self.prior_duration_sec + anchor_end_sec, 2),
                                text=clean_commit,
                                language=detected_lang,
                            )
                        )
                        self.window_start_sec = next_start_sec
                        self._overlap_retained = True
                        self._window_anchors = [
                            (t, w) for t, w in self._window_anchors if t > next_start_sec + 4.0
                        ]
                        remaining_segments = (
                            [(next_start_sec, seg_end, tail_text)] if tail_text else []
                        )
                        committed_via_boundary = True

            if not committed_via_boundary:
                # Never advance past an unverified word boundary; save anchor for next overlapping pass
                if curr_words:
                    self._window_anchors.append((total_sec, curr_words))
                    self._window_anchors = self._window_anchors[-6:]
                remaining_segments = abs_segments
        else:
            if len(abs_segments) == 1:
                words = abs_segments[0][2].split()
                if len(words) >= 3:
                    self._window_anchors.append((total_sec, words))
                    self._window_anchors = self._window_anchors[-6:]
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
