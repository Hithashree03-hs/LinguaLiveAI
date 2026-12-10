import inspect
import logging
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.transcribe import (
    Segment,
    TranscriptionOptions,
    Word,
    get_suppressed_tokens,
    restore_speech_timestamps,
)
from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

from app.core.config import settings
from app.services.audio_decoder import (
    TARGET_SAMPLE_RATE,
    decode_audio_bytes_to_pcm16k,
    has_audible_speech_frame,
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
HINDI_ANCHOR_MIN_CONFIDENCE = 0.65
HINDI_WORD_MIN_CONFIDENCE = 0.80
SESSION_PRIOR_MIN_CONFIDENCE = 0.50
AUTO_FIRST_WINDOW_MIN_AUDIO_SEC = 3.0
AUTO_MIN_DETECT_SPEECH_SEC = 2.0
OTHER_LANG_MIN_CONFIDENCE = 0.72
OTHER_LANG_MIN_DURATION_SEC = 2.5
_HINDI_SCRIPT_ANCHOR = "आज हम live meeting में discussion कर रहे हैं।"
_PURE_HINDI_SCRIPT_ANCHOR = "यहाँ हिंदी भाषा में स्पष्ट बातचीत हो रही है।"

_DEVA_CONSONANTS = {
    "क": "k", "ख": "k", "क़": "k", "ग": "g", "घ": "g", "ग़": "g",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ज़": "z",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ड़": "r", "ढ़": "r",
    "त": "t", "थ": "t", "द": "d", "ध": "d",
    "न": "n", "ण": "n", "ञ": "n", "ङ": "n", "ं": "n", "ँ": "n",
    "प": "p", "फ": "f", "फ़": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
}

_ROMAN_HINDI_WORDS = frozenset({
    "kya", "kripya", "krupya", "kripaya", "aap", "apna", "apni", "apne", "aapni",
    "abhi", "aaj", "hum", "ham", "hain", "hai", "nahi", "nahin", "kijiye",
    "keejiye", "dijiye", "deejiye", "kare", "karen", "karo", "karna", "kar",
    "raha", "rahe", "rahi", "iska", "iske", "iski", "mein", "aur", "liye",
    "saath", "sath", "namaste", "dosto", "dhanyawad", "bhi", "toh", "woh",
    "yeh", "theek", "thik", "baad", "pehle", "kaam", "samay", "sab", "yahan",
    "wahan", "kuch", "bahut", "achha", "accha", "bataiye", "chaliye", "humne",
    "aapke", "aapka", "apko", "aapko", "meri", "mera", "mere", "tum", "tera",
})

_PROTECTED_HINDI_CONTENT = frozenset({
    "आज", "हम", "हमें", "हमने", "आप", "मैं", "है", "हैं", "था", "थी", "थे",
    "और", "फिर", "कर", "करना", "करते", "करें", "करेंगे", "रहा", "रहे", "रही",
    "नहीं", "नमस्ते", "दोस्तो", "दोस्तों", "जाँच", "जांच", "कृपया", "अभी",
    "अपनी", "अपना", "अपने", "लिए", "साथ", "क्योंकि", "प्रणाली", "सटीकता", "गति",
})

_ENGLISH_TRANSLATION_FILLERS = frozenset({
    "today", "friends", "everyone", "please", "thank", "thanks", "tomorrow",
    "yesterday", "always", "already", "people", "something", "nothing",
    "everything", "enjoying", "celebrating",
})

_SILENCE_HALLUCINATION_PHRASES = frozenset({
    "i'm sorry", "im sorry", "sorry", "thank you", "thank you very much",
    "thanks", "thanks for watching", "thanks for listening", "bye", "bye bye",
    "goodbye", "you", "yeah", "yes", "okay", "ok", "hmm", "uh", "um",
    "you are here", "i'm going to do it", "left on my back",
    "अं", "धन्यवाद", "शुक्रिया",
})


def _is_silence_hallucination_text(text: str) -> bool:
    cleaned = _normalize_segment_text(text)
    if not cleaned:
        return True
    return cleaned in _SILENCE_HALLUCINATION_PHRASES


def _should_drop_silence_segments(
    segments: list,
    un_vaded: bool = False,
    max_dur: float | None = None,
) -> bool:
    """Return True when Whisper output on noise/un-VADed audio is a likely hallucination."""
    if not segments:
        return False
    joined = " ".join((getattr(seg, "text", "") or "").strip() for seg in segments)
    if un_vaded and _is_silence_hallucination_text(joined):
        return True
    no_speech_vals = [
        float(getattr(seg, "no_speech_prob", 0.0) or 0.0) for seg in segments
    ]
    avg_no_speech = sum(no_speech_vals) / len(no_speech_vals)
    if avg_no_speech >= 0.45 and _is_silence_hallucination_text(joined):
        return True
    logprobs = [getattr(seg, "avg_logprob", None) for seg in segments]
    valid_lps = [float(lp) for lp in logprobs if lp is not None]
    avg_lp = (sum(valid_lps) / len(valid_lps)) if valid_lps else None
    if max_dur is not None and max_dur <= 0.9 and avg_no_speech >= 0.40 and avg_lp is not None and avg_lp < -0.75:
        return True
    if avg_no_speech < 0.72:
        return False
    if avg_lp is not None:
        return avg_lp < -0.65
    return un_vaded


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


def _hindi_probability_cluster(
    top_lang: str,
    probabilities: dict[str, float],
) -> float:
    """Combine related Hindi/Hindustani probabilities without treating English as Hindi."""
    hi_prob = probabilities.get("hi", 0.0)
    ur_prob = probabilities.get("ur", 0.0)
    mr_prob = probabilities.get("mr", 0.0)
    ne_prob = probabilities.get("ne", 0.0)
    allow_hi_cluster = top_lang in {"hi", "ur", "mr", "ne"} or hi_prob >= 0.25
    return (
        hi_prob
        + (0.55 * ur_prob if (allow_hi_cluster and (hi_prob >= 0.08 or ur_prob >= 0.20)) else 0.0)
        + (
            0.35 * (mr_prob + ne_prob)
            if (allow_hi_cluster and (hi_prob >= 0.06 or (mr_prob + ne_prob) >= 0.25))
            else 0.0
        )
    )


def _has_hindi_english_probability_support(en_prob: float, hi_cluster_prob: float) -> bool:
    """Identify probability mass split across English and the Hindi cluster."""
    if en_prob >= 0.68 and hi_cluster_prob < 0.22:
        return False
    if hi_cluster_prob >= 0.68 and en_prob < 0.18:
        return False
    return en_prob >= 0.12 and hi_cluster_prob >= 0.12 and en_prob + hi_cluster_prob >= 0.44


def _has_mixed_script(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text) and _LATIN_RE.search(text))


def _consonant_skeleton(text: str) -> str:
    """Reduce Devanagari and Latin words to a rough consonant skeleton for phonetic matching."""
    out: list[str] = []
    for ch in text.lower():
        if ch in _DEVA_CONSONANTS:
            mapped = _DEVA_CONSONANTS[ch]
        elif "a" <= ch <= "z" and ch not in "aeiou":
            if ch == "w":
                mapped = "v"
            elif ch in ("q", "c"):
                mapped = "k"
            elif ch == "z":
                mapped = "j"
            else:
                mapped = ch
        else:
            continue
        if not out or out[-1] != mapped:
            out.append(mapped)
    return "".join(out)


def _lcs_length(seq_a: str, seq_b: str) -> int:
    if not seq_a or not seq_b:
        return 0
    dp = [0] * (len(seq_b) + 1)
    for ch_a in seq_a:
        prev = 0
        for idx, ch_b in enumerate(seq_b):
            cur = dp[idx + 1]
            if ch_a == ch_b:
                dp[idx + 1] = prev + 1
            else:
                dp[idx + 1] = max(dp[idx + 1], dp[idx])
            prev = cur
    return dp[-1]


def _phonetic_similarity(text_a: str, text_b: str) -> float:
    skel_a = _consonant_skeleton(text_a)
    skel_b = _consonant_skeleton(text_b)
    if not skel_a or not skel_b:
        return 0.0
    return (2.0 * _lcs_length(skel_a, skel_b)) / (len(skel_a) + len(skel_b))


def _latin_word_set(words: list[tuple[float, float, str, float | None]]) -> set[str]:
    result: set[str] = set()
    for _, _, word_text, _ in words:
        clean = _EDGE_PUNCT_RE.sub("", word_text).lower()
        if clean and _LATIN_RE.search(clean) and not _DEVANAGARI_RE.search(clean):
            result.add(clean)
    return result


def _group_vad_speech_chunks(
    speech_chunks: list[dict],
    sample_rate: int = TARGET_SAMPLE_RATE,
    min_pause_sec: float = 0.5,
    min_group_sec: float = 0.65,
    max_groups: int = 3,
) -> list[list[dict]]:
    """Group VAD chunks separated by genuine pauses while capping total encoder calls."""
    if len(speech_chunks) <= 1:
        return [speech_chunks] if speech_chunks else []

    groups: list[list[dict]] = []
    for chunk in speech_chunks:
        if not groups or (chunk["start"] - groups[-1][-1]["end"]) / float(sample_rate) >= min_pause_sec:
            groups.append([chunk])
        else:
            groups[-1].append(chunk)

    def _group_speech_sec(group: list[dict]) -> float:
        return sum(max(0, c["end"] - c["start"]) for c in group) / float(sample_rate)

    # Merge tiny sub-clips into their closest neighbor so brief utterances keep context
    while len(groups) > 1:
        tiny_idx = next(
            (idx for idx, grp in enumerate(groups) if _group_speech_sec(grp) < min_group_sec),
            None,
        )
        if tiny_idx is None:
            break
        if tiny_idx == 0:
            groups[0].extend(groups[1])
            groups.pop(1)
        elif tiny_idx == len(groups) - 1:
            groups[-2].extend(groups[-1])
            groups.pop()
        else:
            left_gap = groups[tiny_idx][0]["start"] - groups[tiny_idx - 1][-1]["end"]
            right_gap = groups[tiny_idx + 1][0]["start"] - groups[tiny_idx][-1]["end"]
            if left_gap <= right_gap:
                groups[tiny_idx - 1].extend(groups[tiny_idx])
                groups.pop(tiny_idx)
            else:
                groups[tiny_idx].extend(groups[tiny_idx + 1])
                groups.pop(tiny_idx + 1)

    while len(groups) > max_groups:
        min_gap_idx = min(
            range(len(groups) - 1),
            key=lambda idx: groups[idx + 1][0]["start"] - groups[idx][-1]["end"],
        )
        groups[min_gap_idx].extend(groups[min_gap_idx + 1])
        groups.pop(min_gap_idx + 1)

    return groups


def _fuse_hinglish_with_hi_base(
    hindi_words: list[tuple[float, float, str, float | None]],
    english_words: list[tuple[float, float, str, float | None]],
) -> tuple[list[tuple[float, float, str, float | None]], bool]:
    """Keep Hindi-decoded Devanagari and Latin words, replacing Devanagari
    transliterations of spoken English words only when the English candidate
    matches phonetically with high confidence.

    Phonetic consonant-skeleton matching prevents replacing genuine Hindi
    phrases with English translations (e.g. 'आज' -> 'Today').
    """
    if not hindi_words or not english_words:
        return hindi_words, False

    output: list[tuple[float, float, str, float | None]] = []
    used_en: set[int] = set()
    changed = False
    idx = 0
    total = len(hindi_words)

    while idx < total:
        word = hindi_words[idx]
        if not _DEVANAGARI_RE.search(word[2]):
            output.append(word)
            idx += 1
            continue

        run_end_idx = idx
        while run_end_idx < total and _DEVANAGARI_RE.search(hindi_words[run_end_idx][2]):
            run_end_idx += 1

        cursor = idx
        while cursor < run_end_idx:
            replaced = False
            max_span = min(6, run_end_idx - cursor)
            for span_len in range(max_span, 0, -1):
                sub_hi = hindi_words[cursor : cursor + span_len]
                sub_start, sub_end = sub_hi[0][0], sub_hi[-1][1]
                matching_en: list[tuple[int, tuple[float, float, str, float | None]]] = []
                for en_idx, ew in enumerate(english_words):
                    if en_idx in used_en:
                        continue
                    ov = min(ew[1], sub_end) - max(ew[0], sub_start)
                    en_dur = max(0.05, ew[1] - ew[0])
                    hi_dur = max(0.05, sub_end - sub_start)
                    if ov > 0.0 and (ov / en_dur >= 0.55 or ov / hi_dur >= 0.55):
                        matching_en.append((en_idx, ew))
                if not matching_en:
                    continue

                def _eval_en_slice(
                    cand_en: list[tuple[int, tuple[float, float, str, float | None]]],
                ) -> tuple[bool, float, float, float, float, float, float, int] | None:
                    c_en_str = " ".join(ew[2] for _, ew in cand_en)
                    c_en_probs = [float(ew[3]) for _, ew in cand_en if ew[3] is not None]
                    if not c_en_probs:
                        return None
                    c_norm_tokens = [
                        _EDGE_PUNCT_RE.sub("", ew[2].strip()).lower()
                        for _, ew in cand_en
                    ]
                    if any(tok in _ROMAN_HINDI_WORDS for tok in c_norm_tokens if tok):
                        return None
                    c_en_avg = sum(c_en_probs) / len(c_en_probs)
                    c_sim = _phonetic_similarity(hi_str, c_en_str)
                    c_first_sim = _phonetic_similarity(sub_hi[0][2], cand_en[0][1][2])
                    c_last_sim = _phonetic_similarity(sub_hi[-1][2], cand_en[-1][1][2])
                    b_min = 0.42 if span_len >= 2 else 0.35
                    b_ok = c_first_sim >= b_min and c_last_sim >= b_min
                    return (
                        b_ok,
                        c_sim,
                        c_en_avg,
                        c_first_sim,
                        c_last_sim,
                        float(len(cand_en)),
                        float(len(_consonant_skeleton(c_en_str))),
                        len(cand_en),
                    )

                hi_str = " ".join(x[2] for x in sub_hi)
                hi_probs = [float(x[3]) for x in sub_hi if x[3] is not None]
                hi_avg = sum(hi_probs) / len(hi_probs) if hi_probs else 0.0
                has_mixed_token = any(_LATIN_RE.search(x[2]) for x in sub_hi)

                candidate_slices: list[list[tuple[int, tuple[float, float, str, float | None]]]] = [
                    matching_en
                ]
                if len(matching_en) >= 2:
                    candidate_slices.append(matching_en[:-1])
                    candidate_slices.append(matching_en[1:])
                if len(matching_en) >= 3:
                    candidate_slices.append(matching_en[1:-1])

                best_choice: tuple[
                    tuple[bool, float, float, float, float, float, float, int],
                    list[tuple[int, tuple[float, float, str, float | None]]],
                ] | None = None
                full_metrics = _eval_en_slice(matching_en)
                if full_metrics is not None:
                    best_choice = (full_metrics, matching_en)
                for cand in candidate_slices[1:]:
                    metrics = _eval_en_slice(cand)
                    if metrics is None or not metrics[0]:
                        continue
                    score = (
                        metrics[0],
                        round(metrics[1], 3),
                        round(metrics[2], 3),
                        metrics[7],
                    )
                    if best_choice is None or score > (
                        best_choice[0][0],
                        round(best_choice[0][1], 3),
                        round(best_choice[0][2], 3),
                        best_choice[0][7],
                    ):
                        best_choice = (metrics, cand)

                if best_choice is None:
                    continue
                (
                    boundary_ok,
                    sim,
                    en_avg,
                    first_sim,
                    last_sim,
                    _,
                    en_skel_len_f,
                    en_count,
                ), matching_en = best_choice
                en_skel_len = int(en_skel_len_f)
                en_clean_tokens = [
                    _EDGE_PUNCT_RE.sub("", ew[2].strip())
                    for _, ew in matching_en
                ]
                en_lower_tokens = [tok.lower() for tok in en_clean_tokens if tok]
                hi_clean_tokens = [
                    _EDGE_PUNCT_RE.sub("", x[2].strip())
                    for x in sub_hi
                ]
                has_protected_hi = any(
                    tok in _PROTECTED_HINDI_CONTENT and float(w[3] or 0.0) >= 0.45
                    for w, tok in zip(sub_hi, hi_clean_tokens)
                    if tok
                )
                matched_en_dur = sum(max(0.05, ew[1] - ew[0]) for _, ew in matching_en)
                sub_hi_dur = max(0.05, sub_end - sub_start)
                en_span_cov = matched_en_dur / sub_hi_dur

                is_low_hi_strong_en_phrase = (
                    span_len >= 2
                    and en_count >= 2
                    and hi_avg < 0.38
                    and en_avg >= 0.75
                    and not has_protected_hi
                    and en_span_cov >= 0.55
                    and not any(tok in _ENGLISH_TRANSLATION_FILLERS for tok in en_lower_tokens)
                    and len(en_clean_tokens) >= 2
                    and all(len(tok) >= 6 for tok in en_clean_tokens if tok)
                )

                if (boundary_ok and en_avg >= 0.68 and (span_len == 1 or en_span_cov >= 0.55)) or is_low_hi_strong_en_phrase:
                    is_mixed_subword = has_mixed_token and sim >= 0.45
                    is_translit_phrase = (not has_protected_hi) and (
                        (
                            hi_avg < 0.55
                            and sim >= 0.52
                            and (en_count >= 2 or en_skel_len >= 4)
                        )
                        or (
                            en_count >= 3
                            and en_skel_len >= 12
                            and en_avg >= 0.78
                            and hi_avg < 0.72
                            and sim >= 0.45
                        )
                    )
                    is_crisp_tech_term = sim >= 0.72 and en_avg >= 0.78 and en_skel_len >= 5
                    if (
                        is_mixed_subword
                        or is_translit_phrase
                        or is_crisp_tech_term
                        or is_low_hi_strong_en_phrase
                    ):
                        for en_idx, ew in matching_en:
                            used_en.add(en_idx)
                            output.append(ew)
                        cursor += span_len
                        replaced = True
                        changed = True
                        break
            if not replaced:
                output.append(hindi_words[cursor])
                cursor += 1
        idx = run_end_idx

    return (output, True) if changed else (hindi_words, False)


def _merge_mixed_hypothesis_words(
    primary_words: list[tuple[float, float, str, float | None]],
    hindi_words: list[tuple[float, float, str, float | None]],
) -> tuple[list[tuple[float, float, str, float | None]], bool]:
    """Keep English-decoded words, replacing aligned Latin transliterations only
    when the Hindi-constrained hypothesis supplies a Devanagari word with strong
    evidence or phonetic/script alignment.

    The language-constrained pass is a candidate, never a whole-window result:
    only timestamp-aligned Devanagari words can replace primary output. This
    preserves English technical terms and avoids adding unsupported Hindi text.
    """
    if not primary_words or not hindi_words:
        return primary_words, False

    removed_primary: set[int] = set()
    replacements: list[tuple[float, float, str, float | None]] = []
    for hindi_word in hindi_words:
        start, end, text, hindi_probability = hindi_word
        if not _DEVANAGARI_RE.search(text) or hindi_probability is None:
            continue

        overlaps = [
            idx
            for idx, (primary_start, primary_end, _, _) in enumerate(primary_words)
            if min(end, primary_end) > max(start, primary_start)
        ]
        if not overlaps:
            continue
        primary_probabilities = [primary_words[idx][3] for idx in overlaps]
        if any(probability is None for probability in primary_probabilities):
            continue
        primary_probability = sum(
            float(probability) for probability in primary_probabilities if probability is not None
        ) / len(primary_probabilities)
        primary_span_text = " ".join(primary_words[idx][2] for idx in overlaps)
        phonetic_match = _phonetic_similarity(primary_span_text, text)
        # Word probabilities from separate language-constrained decodes are
        # not calibrated against one another. A strong Devanagari candidate or
        # a Devanagari word matching a Romanized Hindi transliteration should
        # recover Hindi without overwriting high-confidence English words.
        if (
            hindi_probability >= primary_probability
            or hindi_probability >= HINDI_WORD_MIN_CONFIDENCE
            or (phonetic_match >= 0.60 and hindi_probability >= 0.42 and primary_probability < 0.85)
        ):
            removed_primary.update(overlaps)
            replacements.append(hindi_word)

    if not replacements:
        return primary_words, False
    merged = [word for idx, word in enumerate(primary_words) if idx not in removed_primary]
    merged.extend(replacements)
    merged.sort(key=lambda word: (word[0], word[1]))
    return merged, True


def _segments_from_timed_words(
    words: list[tuple[float, float, str, float | None]],
) -> list[tuple[float, float, str]]:
    """Group selected words into timestamped phrases without flattening scripts."""
    if not words:
        return []
    segments: list[tuple[float, float, str]] = []
    start, end, first_text, _ = words[0]
    phrase_text = first_text.strip()
    previous_text = first_text.strip()
    for word_start, word_end, word_text, _ in words[1:]:
        clean_text = word_text.strip()
        sentence_ended = previous_text.endswith((".", "!", "?", "\u0964", "\u0965"))
        if word_start - end > 0.65 or sentence_ended:
            if phrase_text:
                segments.append((start, end, phrase_text))
            start, phrase_text = word_start, clean_text
        else:
            phrase_text = _append_text_segment(phrase_text, clean_text)
        end = max(end, word_end)
        previous_text = clean_text
    if phrase_text:
        segments.append((start, end, phrase_text))
    return segments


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
    hi_cluster_prob = _hindi_probability_cluster(norm_top, prob_map)

    if norm_top in PRIMARY_LANGUAGES:
        # Preserve Hindi session continuity when English loanwords appear in Hinglish,
        # without allowing a weak prior to suppress a clear English detection.
        if (
            session_prior_lang == "hi"
            and norm_top == "en"
            and en_prob >= 0.65
            and en_prob >= hi_cluster_prob + 0.15
        ):
            return "en", en_prob, True
        if (
            session_prior_lang == "hi"
            and norm_top == "en"
            and en_prob < 0.70
            and hi_cluster_prob >= 0.18
            and not (en_prob >= 0.60 and hi_cluster_prob < 0.22)
        ):
            hi_keep_prob = hi_prob if hi_prob >= 0.08 else max(hi_cluster_prob, 0.25)
            return "hi", hi_keep_prob, False
        if prob >= PRIMARY_MIN_CONFIDENCE:
            return norm_top, prob, True
        # Code-switched Hinglish splits Whisper mass across hi & en
        if (en_prob + hi_cluster_prob) >= 0.44 and min(en_prob, hi_cluster_prob) >= 0.12:
            if hi_cluster_prob > en_prob and hi_prob >= PRIMARY_MIN_CONFIDENCE:
                return "hi", hi_prob, True
            if en_prob >= 0.28 and en_prob >= hi_cluster_prob:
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

    # Clustered South Asian probabilities can recover Hindi when they clearly
    # outrank English; a close 0.28 Hindi candidate remains ambiguous.
    can_recover_hi = hi_prob >= PRIMARY_MIN_CONFIDENCE or (
        norm_top in {"ur", "mr", "ne"}
        and hi_cluster_prob >= 0.40
        and hi_cluster_prob >= en_prob + 0.35
    )
    if hi_cluster_prob > en_prob and can_recover_hi:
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
    allow_script_inference: bool = True,
) -> tuple[str, list[str]]:
    """
    Detect whether the session is English, Hindi, mixed Hindi-English (hi-en),
    or another Whisper-detected language while preserving actual spoken script.
    """
    has_devanagari = allow_script_inference and bool(_DEVANAGARI_RE.search(text))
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

    if fallback_lang and (fallback_lang in PRIMARY_LANGUAGES or fallback_lang == "hi-en"):
        return fallback_lang, [fallback_lang] if fallback_lang in PRIMARY_LANGUAGES else []

    return "auto", []


class SpeechEngine:
    """Thread-safe singleton manager for Faster-Whisper model loading and inference."""

    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._non_hindi_suppress_cache: dict[int, list[int]] = {}

    def get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=3,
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

    def _supports_encoder_reuse(self, model: object) -> bool:
        inner = getattr(model, "model", None)
        return (
            hasattr(model, "encode")
            and hasattr(model, "feature_extractor")
            and hasattr(model, "generate_segments")
            and hasattr(model, "hf_tokenizer")
            and inner is not None
            and callable(getattr(inner, "detect_language", None))
        )

    def _get_non_hindi_suppress_tokens(self, model: WhisperModel) -> list[int]:
        model_key = id(model)
        cached = self._non_hindi_suppress_cache.get(model_key)
        if cached is not None:
            return cached
        tok = model.hf_tokenizer
        bad: list[int] = []
        for tid in range(tok.get_vocab_size()):
            piece = tok.decode([tid])
            if any(
                "\u0600" <= ch <= "\u06FF"
                or "\u0750" <= ch <= "\u077F"
                or "\u08A0" <= ch <= "\u08FF"
                or "\uFB50" <= ch <= "\uFDFF"
                or "\uFE70" <= ch <= "\uFEFF"
                or "\uAC00" <= ch <= "\uD7AF"
                or "\u4E00" <= ch <= "\u9FFF"
                or "\u0980" <= ch <= "\u0DFF"
                for ch in piece
            ):
                bad.append(tid)
        self._non_hindi_suppress_cache[model_key] = bad
        return bad

    def _decode_with_encoder(
        self,
        model: WhisperModel,
        encoder_output,
        features: np.ndarray,
        decode_lang: str,
        initial_prompt: str | None,
        suppress_ids: list[int],
        beam_size: int,
        allow_vad_fallback: bool,
        collect_words: bool,
        max_dur: float,
    ) -> tuple[list, list[tuple[float, float, str, float | None]], float]:
        tokenizer = Tokenizer(
            model.hf_tokenizer,
            model.model.is_multilingual,
            task="transcribe",
            language=decode_lang,
        )
        options = TranscriptionOptions(
            beam_size=beam_size,
            best_of=1,
            patience=1.0,
            length_penalty=1.0,
            repetition_penalty=1.05,
            no_repeat_ngram_size=4,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
            prompt_reset_on_temperature=0.5,
            temperatures=[0.0, 0.2] if allow_vad_fallback else [0.0],
            initial_prompt=initial_prompt,
            prefix=None,
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tokenizer, suppress_ids),
            without_timestamps=False,
            max_initial_timestamp=1.0,
            word_timestamps=collect_words,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            multilingual=False,
            max_new_tokens=None,
            clip_timestamps="0",
            hallucination_silence_threshold=None,
            hotwords=None,
        )
        content_frames = max(0, features.shape[-1] - 1)
        feat_extractor = getattr(model, "feature_extractor", None)
        nb_max_frames = getattr(feat_extractor, "nb_max_frames", 3000)
        time_per_frame = getattr(feat_extractor, "time_per_frame", 0.01)
        content_duration = float(content_frames * time_per_frame)

        raw_segments: list = []
        handled_single_window = False
        if 0 < content_frames <= nb_max_frames and hasattr(
            model, "generate_with_fallback"
        ):
            initial_tokens: list[int] = []
            if options.initial_prompt is not None:
                if isinstance(options.initial_prompt, str):
                    initial_tokens = tokenizer.encode(
                        " " + options.initial_prompt.strip()
                    )
                else:
                    initial_tokens = list(options.initial_prompt)
            prompt = model.get_prompt(
                tokenizer,
                initial_tokens,
                without_timestamps=options.without_timestamps,
                prefix=options.prefix,
                hotwords=options.hotwords,
            )
            (
                result,
                avg_logprob_single,
                temperature,
                compression_ratio,
            ) = model.generate_with_fallback(
                encoder_output, prompt, tokenizer, options
            )

            should_skip = False
            if options.no_speech_threshold is not None:
                should_skip = result.no_speech_prob > options.no_speech_threshold
                if (
                    result.no_speech_prob < 0.72
                    and options.log_prob_threshold is not None
                    and avg_logprob_single > options.log_prob_threshold
                ):
                    should_skip = False

            if should_skip:
                handled_single_window = True
            else:
                tokens = list(result.sequences_ids[0])
                current_segments, seek_after_split, single_ts_end = (
                    model._split_segments_by_timestamps(
                        tokenizer=tokenizer,
                        tokens=tokens,
                        time_offset=0.0,
                        segment_size=content_frames,
                        segment_duration=content_duration,
                        seek=0,
                    )
                )
                # Only fall back to full multi-seek generate_segments when Whisper genuinely
                # stopped midway through a long clip with >1.8s still unfinished after a split.
                unfinished_mid_window = (
                    not single_ts_end
                    and seek_after_split < content_frames
                    and (content_frames - seek_after_split) > 180
                    and len(current_segments) > 0
                )
                if not unfinished_mid_window:
                    handled_single_window = True
                    # Preserve short final tokens if _split_segments_by_timestamps left a dangling
                    # segment after consecutive timestamps within the last <=1.8s of audio.
                    if (
                        not single_ts_end
                        and current_segments
                        and seek_after_split < content_frames
                        and tokens
                    ):
                        last_ts_idx = max(
                            (
                                i
                                for i in range(len(tokens) - 1, -1, -1)
                                if i > 0
                                and tokens[i] >= tokenizer.timestamp_begin
                                and tokens[i - 1] >= tokenizer.timestamp_begin
                            ),
                            default=-1,
                        )
                        if 0 <= last_ts_idx < len(tokens) - 1:
                            tail_tokens = tokens[last_ts_idx:]
                            start_ts = tail_tokens[0] - tokenizer.timestamp_begin
                            start_t = start_ts * model.time_precision
                            if content_duration > start_t and tokenizer.decode(
                                tail_tokens
                            ).strip():
                                current_segments.append(
                                    dict(
                                        seek=0,
                                        start=start_t,
                                        end=content_duration,
                                        tokens=tail_tokens,
                                    )
                                )

                    if collect_words and current_segments:
                        model.add_word_timestamps(
                            [current_segments],
                            tokenizer,
                            encoder_output,
                            content_frames,
                            options.prepend_punctuations,
                            options.append_punctuations,
                            last_speech_timestamp=0.0,
                        )
                    for idx, segment in enumerate(current_segments, start=1):
                        seg_text = tokenizer.decode(segment["tokens"])
                        if segment["start"] == segment["end"] or not seg_text.strip():
                            continue
                        words = segment.get("words") if collect_words else None
                        raw_segments.append(
                            Segment(
                                id=idx,
                                seek=0,
                                start=segment["start"],
                                end=segment["end"],
                                text=seg_text,
                                tokens=segment["tokens"],
                                avg_logprob=avg_logprob_single,
                                compression_ratio=compression_ratio,
                                no_speech_prob=result.no_speech_prob,
                                words=(
                                    [Word(**w) for w in words]
                                    if words is not None
                                    else None
                                ),
                                temperature=temperature,
                            )
                        )

        if not handled_single_window:
            raw_segments = list(
                model.generate_segments(
                    features,
                    tokenizer,
                    options,
                    False,
                    encoder_output=encoder_output,
                )
            )
        if _should_drop_silence_segments(raw_segments, max_dur=max_dur):
            raw_segments = []

        avg_lp = (
            sum(float(getattr(seg, "avg_logprob", 0.0)) for seg in raw_segments) / len(raw_segments)
            if raw_segments
            else 0.0
        )
        raw_words: list[tuple[float, float, str, float | None]] = []
        if collect_words:
            for seg in raw_segments:
                for w in getattr(seg, "words", None) or []:
                    w_txt = (getattr(w, "word", "") or "").strip()
                    if not w_txt:
                        continue
                    w_start = float(w.start)
                    w_end = float(w.end)
                    if w_start > max_dur + 0.35:
                        continue
                    if w_end - w_start > 5.0 and w_end > max_dur + 1.0:
                        continue
                    prob = getattr(w, "probability", None)
                    raw_words.append(
                        (
                            max(0.0, w_start),
                            max(0.0, min(w_end, max_dur + 0.25)),
                            w_txt,
                            float(prob) if prob is not None else None,
                        )
                    )
        return raw_segments, raw_words, avg_lp

    def _run_encoder_group(
        self,
        model: WhisperModel,
        group_audio: np.ndarray,
        group_chunks: list[dict] | None,
        original_duration: float,
        lang_arg: str | None,
        prompt_arg: str | None,
        initial_prompt: str | None,
        beam_size: int,
        allow_vad_fallback: bool,
        session_prior_lang: str | None,
        use_word_timestamps: bool,
    ) -> tuple[
        list[tuple[float, float, str]],
        str,
        float,
        list[tuple[float, float, str]],
        bool,
    ]:
        group_dur = round(float(group_audio.size) / float(TARGET_SAMPLE_RATE), 2)
        features = model.feature_extractor(group_audio)
        encode_started = time.perf_counter()
        encoder_output = model.encode(pad_or_trim(features))
        encode_ms = (time.perf_counter() - encode_started) * 1000.0

        decode_lang = lang_arg
        resolved_lang_override: str | None = None
        resolved_prob_override: float | None = None
        resolved_confident_override = False
        is_mixed_window = False
        is_final_recovery = False
        prob_map: dict[str, float] = {}
        en_prob = 0.0
        hi_cluster_prob = 0.0
        raw_lang_normalized = "unknown"
        raw_prob = 0.0

        if lang_arg is None:
            detect_started = time.perf_counter()
            results = model.model.detect_language(encoder_output)[0]
            all_probs = [(token[2:-2], float(p)) for (token, p) in results]
            raw_lang, raw_prob = all_probs[0]
            detect_ms = (time.perf_counter() - detect_started) * 1000.0
            logger.info(
                "Whisper encoder + language detection finished: audio_dur=%.2fs encode_ms=%.1f detect_ms=%.1f top=%s (%.2f)",
                group_dur,
                encode_ms,
                detect_ms,
                raw_lang,
                raw_prob,
            )
            for code, p in all_probs:
                norm_code = (code or "").strip().lower()
                if norm_code:
                    prob_map[norm_code] = float(p or 0.0)
            en_prob = prob_map.get("en", 0.0)
            hi_cluster_prob = _hindi_probability_cluster(
                (raw_lang or "").strip().lower(),
                prob_map,
            )
            raw_lang_normalized = (raw_lang or "").strip().lower()
            has_bilingual_support = _has_hindi_english_probability_support(
                en_prob,
                hi_cluster_prob,
            )
            is_mixed_window = has_bilingual_support and (
                raw_lang_normalized in PRIMARY_LANGUAGES or en_prob >= 0.28
            )
            resolved_lang, resolved_prob, resolved_confident = resolve_auto_language(
                top_lang=raw_lang,
                top_prob=raw_prob,
                all_language_probs=all_probs,
                audio_duration_sec=group_dur,
                session_prior_lang=None if is_mixed_window else session_prior_lang,
            )
            if (
                resolved_lang == "hi"
                and not resolved_confident
                and session_prior_lang != "hi"
                and prob_map.get("hi", 0.0) < PRIMARY_MIN_CONFIDENCE
            ):
                resolved_lang = "unknown"
            if (
                resolved_lang in PRIMARY_LANGUAGES
                and not resolved_confident
                and session_prior_lang != resolved_lang
                and prob_map.get(resolved_lang, resolved_prob) < PRIMARY_MIN_CONFIDENCE
            ):
                resolved_lang = "unknown"

            if resolved_lang != "unknown":
                decode_lang = resolved_lang
                resolved_lang_override = resolved_lang
                resolved_prob_override = resolved_prob
                resolved_confident_override = resolved_confident
                if is_mixed_window:
                    decode_lang = "hi" if hi_cluster_prob > en_prob else "en"
            else:
                if not allow_vad_fallback and not is_mixed_window:
                    logger.info(
                        "Deferring unresolved auto window (dur=%.2fs raw_lang=%s prob=%.2f).",
                        group_dur,
                        raw_lang,
                        float(raw_prob or 0.0),
                    )
                    return [], "unknown", 0.0, [], True
                decode_lang = "en" if is_mixed_window else (
                    raw_lang_normalized if raw_lang_normalized in model.supported_languages else "en"
                )
                resolved_lang_override = "unknown"
                resolved_prob_override = 0.0
                if not is_mixed_window:
                    is_final_recovery = True
        else:
            logger.info(
                "Whisper encoder finished: language=%s audio_dur=%.2fs encode_ms=%.1f",
                lang_arg,
                group_dur,
                encode_ms,
            )

        non_hi_suppress = self._get_non_hindi_suppress_tokens(model)
        base_suppress = [-1]

        def _restore_and_collect(raw_segs, collect_w: bool):
            if group_chunks:
                restored_iter = restore_speech_timestamps(
                    (
                        SimpleNamespace(
                            start=seg.start,
                            end=seg.end,
                            text=seg.text,
                            words=[SimpleNamespace(start=w.start, end=w.end, word=w.word, probability=w.probability) for w in (seg.words or [])]
                            if getattr(seg, "words", None)
                            else None,
                        )
                        for seg in raw_segs
                    ),
                    group_chunks,
                    TARGET_SAMPLE_RATE,
                )
                segs_list = list(restored_iter)
            else:
                segs_list = raw_segs

            out_segs: list[tuple[float, float, str]] = []
            out_words: list[tuple[float, float, str, float | None]] = []
            for seg in segs_list:
                txt = (getattr(seg, "text", "") or "").strip()
                if not txt:
                    continue
                s_start = max(0.0, min(original_duration, float(seg.start)))
                s_end = max(s_start, min(original_duration, float(seg.end)))
                out_segs.append((s_start, s_end, txt))
                if collect_w:
                    for w in getattr(seg, "words", None) or []:
                        w_txt = (getattr(w, "word", "") or "").strip()
                        if not w_txt:
                            continue
                        w_start = float(w.start)
                        w_end = float(w.end)
                        if w_start > original_duration + 0.35:
                            continue
                        if w_end - w_start > 5.0 and w_end > original_duration + 1.0:
                            continue
                        prob = getattr(w, "probability", None)
                        out_words.append(
                            (
                                max(0.0, min(original_duration, w_start)),
                                max(0.0, min(original_duration, w_end)),
                                w_txt,
                                float(prob) if prob is not None else None,
                            )
                        )
            return out_segs, out_words

        def _hindi_prompt() -> str:
            # Always keep the well-formed script anchor instead of recycling potentially
            # noisy interim transcript text, which can cause repetitive decoding loops.
            return _HINDI_SCRIPT_ANCHOR

        # Use greedy beam_size=1 on compact Whisper models (tiny/base) to halve
        # decoder latency and avoid beam-search Romanized/translated drift.
        effective_beam = 1 if settings.WHISPER_MODEL_SIZE in {"tiny", "base"} else beam_size
        collect_w = use_word_timestamps or is_mixed_window or (
            decode_lang == "hi" and (allow_vad_fallback or lang_arg is None)
        )

        if decode_lang == "hi" and not is_mixed_window:
            hi_prompt = _hindi_prompt() if (
                lang_arg == "hi"
                or (
                    not is_final_recovery
                    and resolved_confident_override
                    and float(resolved_prob_override or 0.0) >= HINDI_ANCHOR_MIN_CONFIDENCE
                )
                or prob_map.get("hi", 0.0) >= PRIMARY_MIN_CONFIDENCE
            ) else _HINDI_SCRIPT_ANCHOR

            dec_started = time.perf_counter()
            raw_hi_segs, _, hi_avg_lp = self._decode_with_encoder(
                model=model,
                encoder_output=encoder_output,
                features=features,
                decode_lang="hi",
                initial_prompt=hi_prompt,
                suppress_ids=base_suppress + non_hi_suppress,
                beam_size=effective_beam,
                allow_vad_fallback=allow_vad_fallback,
                collect_words=collect_w,
                max_dur=group_dur,
            )
            collected, hi_words = _restore_and_collect(raw_hi_segs, collect_w)
            logger.info(
                "Whisper primary decode finished: language=hi audio_dur=%.2fs segments=%d elapsed_ms=%.1f",
                group_dur,
                len(collected),
                (time.perf_counter() - dec_started) * 1000.0,
            )
            collected_words = [w[:3] for w in hi_words] if use_word_timestamps else []

            hi_text = " ".join(s[2] for s in collected)
            hi_probs = [float(w[3]) for w in hi_words if w[3] is not None]
            hi_avg_prob = sum(hi_probs) / len(hi_probs) if hi_probs else 1.0
            has_mixed_subword = any(_DEVANAGARI_RE.search(w[2]) and _LATIN_RE.search(w[2]) for w in hi_words)
            needs_en_rescue = (
                bool(hi_words)
                and (allow_vad_fallback or lang_arg is None)
                and (
                    bool(_LATIN_RE.search(hi_text))
                    or has_mixed_subword
                    or (
                        lang_arg is None
                        and (
                            en_prob >= 0.004
                            or hi_avg_prob < (0.50 if allow_vad_fallback else 0.55)
                        )
                    )
                )
            )
            if needs_en_rescue:
                en_started = time.perf_counter()
                raw_en_segs, _, _ = self._decode_with_encoder(
                    model=model,
                    encoder_output=encoder_output,
                    features=features,
                    decode_lang="en",
                    initial_prompt=None,
                    suppress_ids=base_suppress,
                    beam_size=1,
                    allow_vad_fallback=allow_vad_fallback,
                    collect_words=True,
                    max_dur=group_dur,
                )
                _, en_words = _restore_and_collect(raw_en_segs, True)
                logger.info(
                    "Whisper English candidate decode finished: audio_dur=%.2fs words=%d elapsed_ms=%.1f",
                    group_dur,
                    len(en_words),
                    (time.perf_counter() - en_started) * 1000.0,
                )
                hi_lat = _latin_word_set(hi_words)
                en_lat = _latin_word_set(en_words)
                non_en_latin = [w for w in hi_lat if w not in en_lat and len(w) >= 2]
                deva_word_count = sum(1 for _, _, wt, _ in hi_words if _DEVANAGARI_RE.search(wt))
                has_roman_hindi = any(w in _ROMAN_HINDI_WORDS for w in hi_lat)
                if allow_vad_fallback and (
                    (not _DEVANAGARI_RE.search(hi_text) and raw_lang_normalized == "hi" and raw_prob >= 0.80)
                    or (len(non_en_latin) >= 3 and (has_roman_hindi or deva_word_count < 2))
                ):
                    pure_segs_raw, _, pure_avg_lp = self._decode_with_encoder(
                        model=model,
                        encoder_output=encoder_output,
                        features=features,
                        decode_lang="hi",
                        initial_prompt=_PURE_HINDI_SCRIPT_ANCHOR,
                        suppress_ids=base_suppress + non_hi_suppress,
                        beam_size=1,
                        allow_vad_fallback=allow_vad_fallback,
                        collect_words=True,
                        max_dur=group_dur,
                    )
                    pure_segs, pure_words = _restore_and_collect(pure_segs_raw, True)
                    pure_txt = " ".join(s[2] for s in pure_segs)
                    pure_unique = len({_EDGE_PUNCT_RE.sub("", w[2]).lower() for w in pure_words if w[2].strip()})
                    if (
                        _DEVANAGARI_RE.search(pure_txt)
                        and len(_latin_word_set(pure_words)) < len(hi_lat)
                        and len(pure_words) >= max(2, int(len(hi_words) * 0.65))
                        and pure_unique >= max(2, int(len(pure_words) * 0.60))
                        and pure_avg_lp >= hi_avg_lp - 0.15
                        and _phonetic_similarity(hi_text, pure_txt) >= 0.45
                    ):
                        hi_words = pure_words
                        collected = pure_segs

                fused_words, changed = _fuse_hinglish_with_hi_base(hi_words, en_words)
                if changed:
                    collected = _segments_from_timed_words(fused_words)
                    if use_word_timestamps:
                        collected_words = [w[:3] for w in fused_words]

        elif is_mixed_window:
            en_started = time.perf_counter()
            raw_en_segs, _, _ = self._decode_with_encoder(
                model=model,
                encoder_output=encoder_output,
                features=features,
                decode_lang="en",
                initial_prompt=None,
                suppress_ids=base_suppress,
                beam_size=effective_beam,
                allow_vad_fallback=allow_vad_fallback,
                collect_words=True,
                max_dur=group_dur,
            )
            en_segs, en_words = _restore_and_collect(raw_en_segs, True)
            logger.info(
                "Whisper primary decode finished: language=en audio_dur=%.2fs segments=%d elapsed_ms=%.1f",
                group_dur,
                len(en_segs),
                (time.perf_counter() - en_started) * 1000.0,
            )

            hi_started = time.perf_counter()
            raw_hi_segs, _, _ = self._decode_with_encoder(
                model=model,
                encoder_output=encoder_output,
                features=features,
                decode_lang="hi",
                initial_prompt=_HINDI_SCRIPT_ANCHOR,
                suppress_ids=base_suppress + non_hi_suppress,
                beam_size=effective_beam,
                allow_vad_fallback=allow_vad_fallback,
                collect_words=True,
                max_dur=group_dur,
            )
            hi_segs, hi_words = _restore_and_collect(raw_hi_segs, True)
            logger.info(
                "Whisper Hindi candidate decode finished: audio_dur=%.2fs words=%d elapsed_ms=%.1f",
                group_dur,
                len(hi_words),
                (time.perf_counter() - hi_started) * 1000.0,
            )

            if hi_cluster_prob > en_prob and hi_words:
                selected_words, _ = _fuse_hinglish_with_hi_base(hi_words, en_words)
                collected = _segments_from_timed_words(selected_words) or hi_segs
            elif en_words and hi_words:
                selected_words, changed = _merge_mixed_hypothesis_words(en_words, hi_words)
                collected = _segments_from_timed_words(selected_words) if changed else en_segs
            else:
                selected_words = en_words or hi_words
                collected = en_segs or hi_segs
            collected_words = [w[:3] for w in selected_words] if use_word_timestamps else []

        else:
            # Clear English or other non-Hindi language -> single fast decode on cached encoder
            effective_prompt = prompt_arg if decode_lang == lang_arg else None
            dec_started = time.perf_counter()
            raw_segs, _, _ = self._decode_with_encoder(
                model=model,
                encoder_output=encoder_output,
                features=features,
                decode_lang=decode_lang or "en",
                initial_prompt=effective_prompt,
                suppress_ids=base_suppress,
                beam_size=effective_beam,
                allow_vad_fallback=allow_vad_fallback,
                collect_words=use_word_timestamps,
                max_dur=group_dur,
            )
            collected, primary_words = _restore_and_collect(raw_segs, use_word_timestamps)
            logger.info(
                "Whisper primary decode finished: language=%s audio_dur=%.2fs segments=%d elapsed_ms=%.1f",
                decode_lang or "auto",
                group_dur,
                len(collected),
                (time.perf_counter() - dec_started) * 1000.0,
            )
            collected_words = [w[:3] for w in primary_words] if use_word_timestamps else []

        if group_chunks is None and collected and _is_silence_hallucination_text(" ".join(s[2] for s in collected)):
            collected = []
            collected_words = []

        if lang_arg is not None:
            lang = lang_arg
            prob = 1.0
        elif not collected:
            lang = "unknown"
            prob = 0.0
        elif resolved_lang_override is not None:
            lang = resolved_lang_override
            prob = float(resolved_prob_override or 0.0)
        else:
            lang = decode_lang or "unknown"
            prob = raw_prob

        return collected, lang, prob, collected_words, False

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
        Reuses a single Whisper encoder output across language detection and
        bilingual candidate decodes whenever possible.
        """
        if audio_pcm.size == 0 or is_audio_effectively_silent(audio_pcm):
            return [], "unknown", 0.0

        lang_arg = None if not language_hint or language_hint in ("auto", "hi-en") else language_hint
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
        has_encoder_reuse = self._supports_encoder_reuse(model)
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
            resolved_confident_override = False
            is_mixed_window = False
            prob_map: dict[str, float] = {}
            detect_dur = original_duration
            detect_target_audio = audio_pcm
            is_final_recovery = False
            speech_chunks: list[dict] | None = None
            vad_audio_for_transcription: np.ndarray | None = None
            transcribe_audio = (
                np.concatenate(
                    [audio_pcm, np.zeros(int(0.4 * TARGET_SAMPLE_RATE), dtype=np.float32)]
                )
                if allow_vad_fallback
                else audio_pcm
            )

            if use_vad and has_native_detect:
                vad_started = time.perf_counter()
                vad_opts = VadOptions(min_speech_duration_ms=180, **vad_params)
                speech_chunks = get_speech_timestamps(
                    transcribe_audio,
                    vad_opts,
                )
                if not speech_chunks:
                    logger.info(
                        "Whisper VAD prepared: audio_dur=%.2fs elapsed_ms=%.1f segments=0",
                        original_duration,
                        (time.perf_counter() - vad_started) * 1000.0,
                    )
                    return [], "unknown", 0.0, 0.0, [], False
                # Use the same VAD intervals for language detection and Whisper's
                # primary/Hindi candidates. This avoids rerunning Silero VAD inside
                # each model.transcribe() call while retaining the detected speech.
                vad_chunks, _ = collect_chunks(audio_pcm, speech_chunks)
                vad_audio = (
                    np.concatenate(vad_chunks, axis=0)
                    if vad_chunks
                    else np.empty(0, dtype=np.float32)
                )
                asr_vad_chunks, _ = collect_chunks(transcribe_audio, speech_chunks)
                vad_audio_for_transcription = (
                    np.concatenate(asr_vad_chunks, axis=0)
                    if asr_vad_chunks
                    else np.empty(0, dtype=np.float32)
                )
                detect_dur = round(float(vad_audio.size) / float(TARGET_SAMPLE_RATE), 2)
                logger.info(
                    "Whisper VAD prepared: audio_dur=%.2fs speech_dur=%.2fs segments=%d elapsed_ms=%.1f",
                    original_duration,
                    detect_dur,
                    len(speech_chunks),
                    (time.perf_counter() - vad_started) * 1000.0,
                )
                if detect_dur <= 0.0:
                    return [], "unknown", 0.0, 0.0, [], False
                if (
                    lang_arg is None
                    and not allow_vad_fallback
                    and session_prior_lang is None
                    and detect_dur < AUTO_MIN_DETECT_SPEECH_SEC
                ):
                    logger.info(
                        "Deferring auto detection until %.2fs speech arrives (audio_dur=%.2fs speech_dur=%.2fs).",
                        AUTO_MIN_DETECT_SPEECH_SEC,
                        original_duration,
                        detect_dur,
                    )
                    return [], "unknown", 0.0, detect_dur, [], True
                # Give detect_language unchopped window context when VAD leaves a brief snippet
                detect_target_audio = (
                    audio_pcm
                    if (detect_dur < 1.6 and original_duration >= 2.0)
                    else vad_audio
                )

            if (
                has_encoder_reuse
                and (vad_audio_for_transcription is not None or not use_vad)
            ):
                max_samples = 30 * TARGET_SAMPLE_RATE
                can_split_groups = (
                    use_vad
                    and speech_chunks
                    and lang_arg is None
                    and allow_vad_fallback
                )
                if can_split_groups:
                    groups = _group_vad_speech_chunks(speech_chunks, TARGET_SAMPLE_RATE)
                elif use_vad and speech_chunks:
                    groups = [speech_chunks]
                else:
                    groups = []

                groups_fit_window = bool(groups) and all(
                    0 < sum(max(0, c["end"] - c["start"]) for c in grp) <= max_samples
                    for grp in groups
                )
                if groups and len(groups) > 1 and groups_fit_window:
                    all_segs: list[tuple[float, float, str]] = []
                    all_words: list[tuple[float, float, str]] = []
                    lang_votes: Counter[str] = Counter()
                    best_prob = 0.0
                    running_prior = session_prior_lang
                    for grp in groups:
                        grp_chunks, _ = collect_chunks(transcribe_audio, grp)
                        grp_audio = (
                            np.concatenate(grp_chunks, axis=0)
                            if grp_chunks
                            else np.empty(0, dtype=np.float32)
                        )
                        if grp_audio.size == 0:
                            continue
                        g_segs, g_lang, g_prob, g_words, g_skip = self._run_encoder_group(
                            model=model,
                            group_audio=grp_audio,
                            group_chunks=grp,
                            original_duration=original_duration,
                            lang_arg=lang_arg,
                            prompt_arg=prompt_arg,
                            initial_prompt=initial_prompt,
                            beam_size=beam_size,
                            allow_vad_fallback=allow_vad_fallback,
                            session_prior_lang=running_prior,
                            use_word_timestamps=use_word_timestamps,
                        )
                        if not g_skip and g_segs:
                            all_segs.extend(g_segs)
                            all_words.extend(g_words)
                            if g_lang not in ("unknown", "auto"):
                                lang_votes[g_lang] += 1
                                best_prob = max(best_prob, g_prob)
                                if g_lang in PRIMARY_LANGUAGES and g_prob >= SESSION_PRIOR_MIN_CONFIDENCE:
                                    running_prior = g_lang
                    dur_after_vad_val = round(
                        float(vad_audio_for_transcription.size) / float(TARGET_SAMPLE_RATE),
                        2,
                    ) if vad_audio_for_transcription is not None else original_duration
                    combined_text = " ".join(s[2] for s in all_segs)
                    if _has_mixed_script(combined_text) or ("hi" in lang_votes and "en" in lang_votes):
                        final_lang = "hi-en"
                    elif lang_votes:
                        final_lang = lang_votes.most_common(1)[0][0]
                    else:
                        final_lang = "unknown"
                    logger.info(
                        "Whisper pass (vad=%s, groups=%d): audio_dur=%.2fs duration_after_vad=%.2fs segments=%d lang=%s (%.2f)",
                        use_vad,
                        len(groups),
                        original_duration,
                        dur_after_vad_val,
                        len(all_segs),
                        final_lang,
                        best_prob,
                    )
                    return all_segs, final_lang, best_prob, dur_after_vad_val, all_words, False

                single_audio = (
                    vad_audio_for_transcription
                    if vad_audio_for_transcription is not None
                    else transcribe_audio
                )
                if 0 < single_audio.size <= max_samples:
                    s_segs, s_lang, s_prob, s_words, s_skip = self._run_encoder_group(
                        model=model,
                        group_audio=single_audio,
                        group_chunks=speech_chunks if use_vad else None,
                        original_duration=original_duration,
                        lang_arg=lang_arg,
                        prompt_arg=prompt_arg,
                        initial_prompt=initial_prompt,
                        beam_size=beam_size,
                        allow_vad_fallback=allow_vad_fallback,
                        session_prior_lang=session_prior_lang,
                        use_word_timestamps=use_word_timestamps,
                    )
                    dur_after_vad_val = round(
                        float(single_audio.size) / float(TARGET_SAMPLE_RATE),
                        2,
                    )
                    logger.info(
                        "Whisper pass (vad=%s): audio_dur=%.2fs duration_after_vad=%.2fs segments=%d lang=%s (%.2f)",
                        use_vad,
                        original_duration,
                        dur_after_vad_val,
                        len(s_segs),
                        s_lang,
                        s_prob,
                    )
                    return s_segs, s_lang, s_prob, dur_after_vad_val, s_words, s_skip

            if lang_arg is None and has_native_detect:
                detect_started = time.perf_counter()
                raw_lang, raw_prob, all_probs = model.detect_language(
                    audio=detect_target_audio,
                    vad_filter=False,
                )
                logger.info(
                    "Whisper language detection finished: audio_dur=%.2fs elapsed_ms=%.1f",
                    detect_dur,
                    (time.perf_counter() - detect_started) * 1000.0,
                )
                if all_probs:
                    for code, p in all_probs:
                        norm_code = (code or "").strip().lower()
                        if norm_code:
                            prob_map[norm_code] = float(p or 0.0)
                en_prob = prob_map.get("en", 0.0)
                hi_cluster_prob = _hindi_probability_cluster(
                    (raw_lang or "").strip().lower(),
                    prob_map,
                )
                raw_lang_normalized = (raw_lang or "").strip().lower()
                has_bilingual_support = _has_hindi_english_probability_support(
                    en_prob,
                    hi_cluster_prob,
                )
                # Primary top-labels can use the established low split-mass
                # threshold. For related/unsupported top labels (e.g. Urdu),
                # require stronger English evidence so ambiguous Hindi audio
                # still takes the final language-neutral recovery path.
                is_mixed_window = has_bilingual_support and (
                    raw_lang_normalized in PRIMARY_LANGUAGES or en_prob >= 0.28
                )
                resolved_lang, resolved_prob, resolved_confident = resolve_auto_language(
                    top_lang=raw_lang,
                    top_prob=raw_prob,
                    all_language_probs=all_probs,
                    audio_duration_sec=detect_dur,
                    session_prior_lang=None if is_mixed_window else session_prior_lang,
                )
                if (
                    resolved_lang == "hi"
                    and not resolved_confident
                    and session_prior_lang != "hi"
                    and prob_map.get("hi", 0.0) < PRIMARY_MIN_CONFIDENCE
                ):
                    resolved_lang = "unknown"
                if (
                    resolved_lang in PRIMARY_LANGUAGES
                    and not resolved_confident
                    and session_prior_lang != resolved_lang
                    and prob_map.get(resolved_lang, resolved_prob) < PRIMARY_MIN_CONFIDENCE
                ):
                    resolved_lang = "unknown"
                if resolved_lang != "unknown":
                    decode_lang = resolved_lang
                    resolved_lang_override = resolved_lang
                    resolved_prob_override = resolved_prob
                    resolved_confident_override = resolved_confident
                    if is_mixed_window:
                        # Use a deterministic English candidate below; a Hindi
                        # candidate is decoded separately and script-fused by
                        # word timestamps. language=None would simply rerun
                        # whole-window language detection and often pick English.
                        decode_lang = "en"
                else:
                    if not allow_vad_fallback and not is_mixed_window:
                        logger.info(
                            "Deferring unresolved auto window (dur=%.2fs raw_lang=%s prob=%.2f).",
                            detect_dur,
                            raw_lang,
                            float(raw_prob or 0.0),
                        )
                        return [], "unknown", 0.0, detect_dur, [], True
                    decode_lang = "en" if is_mixed_window else None
                    resolved_lang_override = "unknown"
                    resolved_prob_override = 0.0
                    if not is_mixed_window:
                        logger.info(
                            "Final auto window indeterminate; retrying without a language constraint "
                            "(dur=%.2fs raw_lang=%s prob=%.2f).",
                            detect_dur,
                            raw_lang,
                            float(raw_prob or 0.0),
                        )
                        is_final_recovery = True

            effective_prompt = prompt_arg
            use_hindi_prompt = decode_lang == "hi" and (
                lang_arg == "hi"
                or (
                    not is_final_recovery
                    and resolved_confident_override
                    and float(resolved_prob_override or 0.0) >= HINDI_ANCHOR_MIN_CONFIDENCE
                )
            )
            if is_mixed_window:
                # Keep the English candidate free of a Hindi prompt.
                # A separate Hindi-constrained hypothesis below receives the
                # bilingual script cue and can only replace aligned words.
                effective_prompt = None
            elif use_hindi_prompt:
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
                "vad_filter": use_vad and vad_audio_for_transcription is None,
                "word_timestamps": use_word_timestamps or is_mixed_window,
                "condition_on_previous_text": False,
                "repetition_penalty": 1.02,
                "no_repeat_ngram_size": 6,
                "initial_prompt": effective_prompt,
                "no_speech_threshold": 0.6,
                "log_prob_threshold": -1.0,
            }
            if use_vad and vad_audio_for_transcription is None:
                kwargs["vad_parameters"] = vad_params

            model_audio = (
                vad_audio_for_transcription
                if vad_audio_for_transcription is not None
                else transcribe_audio
            )

            def _collect_hypothesis(segments_iter):
                hypothesis_segments: list[tuple[float, float, str]] = []
                hypothesis_words: list[tuple[float, float, str, float | None]] = []
                for seg in segments_iter:
                    seg_text = (seg.text or "").strip()
                    if not seg_text:
                        continue
                    seg_start = max(0.0, min(original_duration, float(seg.start)))
                    seg_end = max(seg_start, min(original_duration, float(seg.end)))
                    hypothesis_segments.append((seg_start, seg_end, seg_text))
                    if use_word_timestamps or is_mixed_window:
                        seg_words = getattr(seg, "words", None) or []
                        for word in seg_words:
                            word_text = (getattr(word, "word", "") or "").strip()
                            if not word_text:
                                continue
                            probability = getattr(word, "probability", None)
                            hypothesis_words.append(
                                (
                                    max(0.0, min(original_duration, float(word.start))),
                                    max(0.0, min(original_duration, float(word.end))),
                                    word_text,
                                    float(probability) if probability is not None else None,
                                )
                            )
                return hypothesis_segments, hypothesis_words

            primary_decode_started = time.perf_counter()
            segments_iter, info = model.transcribe(model_audio, **kwargs)
            raw_segment_list = list(segments_iter)
            if _should_drop_silence_segments(raw_segment_list, un_vaded=not use_vad):
                collected, primary_words = [], []
            else:
                if speech_chunks and vad_audio_for_transcription is not None:
                    raw_segment_list = list(
                        restore_speech_timestamps(
                            (
                                segment
                                if hasattr(segment, "words")
                                else SimpleNamespace(
                                    start=segment.start,
                                    end=segment.end,
                                    text=segment.text,
                                    words=None,
                                )
                                for segment in raw_segment_list
                            ),
                            speech_chunks,
                            TARGET_SAMPLE_RATE,
                        )
                    )
                collected, primary_words = _collect_hypothesis(raw_segment_list)
            logger.info(
                "Whisper primary decode finished: language=%s audio_dur=%.2fs segments=%d elapsed_ms=%.1f",
                decode_lang or "auto",
                original_duration,
                len(collected),
                (time.perf_counter() - primary_decode_started) * 1000.0,
            )
            collected_words = [word[:3] for word in primary_words] if use_word_timestamps else []

            if is_mixed_window and primary_words:
                hindi_kwargs = dict(kwargs)
                hindi_kwargs["language"] = "hi"
                hindi_kwargs["initial_prompt"] = _HINDI_SCRIPT_ANCHOR
                try:
                    hindi_decode_started = time.perf_counter()
                    hindi_iter, _ = model.transcribe(model_audio, **hindi_kwargs)
                    if speech_chunks and vad_audio_for_transcription is not None:
                        hindi_iter = restore_speech_timestamps(
                            (
                                segment
                                if hasattr(segment, "words")
                                else SimpleNamespace(
                                    start=segment.start,
                                    end=segment.end,
                                    text=segment.text,
                                    words=None,
                                )
                                for segment in hindi_iter
                            ),
                            speech_chunks,
                            TARGET_SAMPLE_RATE,
                        )
                    _, hindi_words = _collect_hypothesis(hindi_iter)
                    logger.info(
                        "Whisper Hindi candidate decode finished: audio_dur=%.2fs words=%d elapsed_ms=%.1f",
                        original_duration,
                        len(hindi_words),
                        (time.perf_counter() - hindi_decode_started) * 1000.0,
                    )
                    selected_words, changed = _merge_mixed_hypothesis_words(
                        primary_words,
                        hindi_words,
                    )
                    if changed:
                        collected = _segments_from_timed_words(selected_words)
                        collected_words = [word[:3] for word in selected_words]
                except Exception:
                    logger.warning(
                        "Hindi candidate decode failed for mixed Auto-Detect window; keeping the English candidate transcript.",
                        exc_info=True,
                    )

            if vad_audio_for_transcription is not None:
                dur_after_vad_val = round(
                    float(vad_audio_for_transcription.size) / float(TARGET_SAMPLE_RATE),
                    2,
                )
            else:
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
                    if is_final_recovery and decode_lang is None:
                        raw_lang = getattr(info, "language", None) or "unknown"
                        raw_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
                        resolved_lang, resolved_prob, _ = resolve_auto_language(
                            top_lang=raw_lang,
                            top_prob=raw_prob,
                            all_language_probs=getattr(info, "all_language_probs", None),
                            audio_duration_sec=(
                                dur_after_vad_val
                                if dur_after_vad_val is not None
                                else original_duration
                            ),
                            session_prior_lang=session_prior_lang,
                        )
                        if resolved_lang != "unknown":
                            lang = resolved_lang
                            prob = resolved_prob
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

        infer_lock_requested = time.perf_counter()
        with self._infer_lock:
            infer_lock_wait_ms = (time.perf_counter() - infer_lock_requested) * 1000.0
            if infer_lock_wait_ms >= 100.0 or allow_vad_fallback:
                logger.info(
                    "Whisper inference lock acquired: final=%s wait_ms=%.1f audio_dur=%.2fs",
                    allow_vad_fallback,
                    infer_lock_wait_ms,
                    original_duration,
                )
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
                and has_audible_speech_frame(audio_pcm)
            ):
                logger.info(
                    "VAD removed speech on final audio (audio=%.2fs, after_vad=%s); retrying once without VAD.",
                    original_duration,
                    f"{duration_after_vad:.2f}s" if duration_after_vad is not None else "n/a",
                )
                segment_tuples, detected_lang, lang_prob, _, final_words, _ = _run_transcribe(False)
            elif (
                allow_vad_fallback
                and not segment_tuples
                and not skipped_for_noise
                and vad_heavily_stripped
            ):
                logger.info(
                    "Skipping un-VADed final retry on silent audio (audio=%.2fs, after_vad=%s).",
                    original_duration,
                    f"{duration_after_vad:.2f}s" if duration_after_vad is not None else "n/a",
                )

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
        self._last_decode_monotonic: float = 0.0
        self._inferring: bool = False
        self._decode_lock = threading.Lock()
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
        self.last_language: str = (
            self.language_hint
            if self.language_hint in PRIMARY_LANGUAGES or self.language_hint == "hi-en"
            else "auto"
        )
        self.last_language_probability: float = 0.0
        self.is_paused: bool = False
        self.finalized: bool = False

    @property
    def _is_auto_or_bilingual(self) -> bool:
        return self.language_hint in ("auto", "hi-en")

    def is_inferring(self) -> bool:
        return self._inferring

    def has_undecoded_bytes(self) -> bool:
        with self._data_lock:
            return len(self._raw_stream) > self._decoded_raw_len

    def finalization_audio_progress(self) -> tuple[int, int, float]:
        """Return safe byte and duration counters for finalization diagnostics."""
        with self._data_lock:
            return (
                len(self._raw_stream),
                self._decoded_raw_len,
                float(self._pcm.size) / float(TARGET_SAMPLE_RATE),
            )

    def should_decode_accumulated_audio(self) -> bool:
        """Throttle growing-container reparses while keeping all bytes for final decode."""
        with self._data_lock:
            if not self._raw_stream or len(self._raw_stream) <= self._decoded_raw_len:
                return False
            pending_bytes = len(self._raw_stream) - self._decoded_raw_len
            if self._decoded_raw_len and pending_bytes >= self._decoded_raw_len / 2:
                return True
            if self.last_transcribed_audio_sec == 0.0:
                startup_min_audio = settings.STREAM_MIN_AUDIO_SEC
                if self._is_auto_or_bilingual:
                    startup_min_audio = max(
                        startup_min_audio,
                        AUTO_FIRST_WINDOW_MIN_AUDIO_SEC,
                    )
                if self._pcm.size / float(TARGET_SAMPLE_RATE) < startup_min_audio:
                    return True
            if self._last_decode_monotonic <= 0.0:
                return True
            return (
                time.monotonic() - self._last_decode_monotonic
                >= settings.STREAM_INFERENCE_INTERVAL_SEC
            )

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
        with self._decode_lock:
            with self._data_lock:
                self._raw_stream.clear()
                self._pcm = np.empty(0, dtype=np.float32)
                self._decoded_raw_len = 0
                self._decoded_final = False
                self._last_decode_monotonic = 0.0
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
        decode_started = time.perf_counter()
        with self._decode_lock:
            with self._data_lock:
                if not self._raw_stream:
                    return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
                raw_len = len(self._raw_stream)
                if raw_len == self._decoded_raw_len:
                    # The decoder receives identical bytes and its final flag only changes
                    # error handling, not frame/resampler flushing. Mark the buffer final
                    # without reparsing the entire WebM/Opus stream on Stop.
                    if is_final:
                        self._decoded_final = True
                        logger.info(
                            "Speech finalization decode skipped: raw_bytes=%d audio_seconds=%.2f reason=unchanged_buffer",
                            raw_len,
                            float(self._pcm.size) / float(TARGET_SAMPLE_RATE),
                        )
                    return float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
                raw_snapshot = bytes(self._raw_stream)

            decoded_pcm = decode_audio_bytes_to_pcm16k(raw_snapshot, is_final=is_final)
            del raw_snapshot
            with self._data_lock:
                if decoded_pcm.size >= self._pcm.size:
                    self._pcm = decoded_pcm
                if decoded_pcm.size > 0 or is_final:
                    self._decoded_raw_len = raw_len
                self._last_decode_monotonic = time.monotonic()
                if is_final:
                    self._decoded_final = True
                audio_seconds = float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
            if is_final:
                logger.info(
                    "Speech finalization decode complete: raw_bytes=%d audio_seconds=%.2f elapsed_ms=%.1f",
                    raw_len,
                    audio_seconds,
                    (time.perf_counter() - decode_started) * 1000.0,
                )
            return audio_seconds

    def should_run_inference(self) -> bool:
        """Return True when enough new audio has arrived to justify a Whisper pass."""
        total_sec = self.current_stream_duration_sec
        window_dur = total_sec - self.window_start_sec
        is_first_auto_window = (
            self._is_auto_or_bilingual and self.last_transcribed_audio_sec == 0.0
        )
        min_audio = (
            max(settings.STREAM_MIN_AUDIO_SEC, AUTO_FIRST_WINDOW_MIN_AUDIO_SEC)
            if is_first_auto_window
            else settings.STREAM_MIN_AUDIO_SEC
        )
        if window_dur < min_audio:
            return False

        interval = settings.STREAM_INFERENCE_INTERVAL_SEC
        if is_first_auto_window:
            interval = max(interval, AUTO_FIRST_WINDOW_MIN_AUDIO_SEC)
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
        return self._build_state(
            is_final=True,
            has_speech=bool(self.confirmed_text),
            allow_script_inference=(
                self.language_hint in ("hi", "hi-en")
                or bool(self.lang_counts)
                or _has_mixed_script(self.confirmed_text)
            ),
        )

    def process_window(self, force: bool = False, is_final: bool = False) -> TranscriptStateUpdate | None:
        """
        Decode buffered audio and run Faster-Whisper over [window_start_sec : end].
        Commits complete stabilized segments at natural pause boundaries or verified
        word timestamps / overlapping anchors so words are never lost or duplicated.
        """
        self._inferring = True
        word_timestamps_rel: list[tuple[float, float, str]] = []
        final_transcribe_started: float | None = None
        final_transcribe_completed = False
        try:
            self.decode_accumulated_audio(is_final=is_final)
            with self._data_lock:
                total_sec = float(self._pcm.size) / float(TARGET_SAMPLE_RATE)
                first_auto_window_too_short = (
                    self._is_auto_or_bilingual
                    and self.last_transcribed_audio_sec == 0.0
                    and total_sec - self.window_start_sec < AUTO_FIRST_WINDOW_MIN_AUDIO_SEC
                )
                if not is_final and first_auto_window_too_short:
                    return None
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
            if self._is_auto_or_bilingual and self.lang_counts:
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

            if is_final:
                final_transcribe_started = time.perf_counter()
            seg_tuples, detected_lang, lang_prob = self.engine.transcribe_window(**transcribe_kwargs)
            final_transcribe_completed = True
        finally:
            self._inferring = False
            if is_final and final_transcribe_started is not None:
                logger.info(
                    "Speech finalization Whisper pass finished: audio_seconds=%.2f elapsed_ms=%.1f completed=%s",
                    window_dur,
                    (time.perf_counter() - final_transcribe_started) * 1000.0,
                    final_transcribe_completed,
                )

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
            if not self._is_auto_or_bilingual:
                accept_lang = True
            elif detected_lang in PRIMARY_LANGUAGES and lang_prob >= SESSION_PRIOR_MIN_CONFIDENCE:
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

        hypothesis_text = " ".join(s[2] for s in abs_segments)
        hypothesis_lang = detected_lang
        if self._is_auto_or_bilingual and _has_mixed_script(hypothesis_text):
            hypothesis_lang = "hi-en"
        elif self._is_auto_or_bilingual and _DEVANAGARI_RE.search(hypothesis_text):
            hypothesis_lang = "hi"

        # Preserve prior stabilized segment(s) in their native script when a
        # cross-language switch occurs (e.g. English intro followed by Hindi)
        # so Whisper does not drop or phonetically transliterate the earlier segment.
        # If the new hypothesis already has mixed script (e.g. "hi-en") or still
        # starts with the previous script, do not treat it as an overwritten
        # single-script translation or spawn a redundant second tail pass.
        if (
            self._is_auto_or_bilingual
            and self.prev_hypothesis_segments
            and self.prev_hypothesis_lang not in ("unknown", "", "hi-en", hypothesis_lang)
            and hypothesis_lang not in ("unknown", "")
        ):
            has_mixed = hypothesis_lang == "hi-en" or _has_mixed_script(hypothesis_text)
            first_seg_text = abs_segments[0][2]
            first_preserves_prev_script = has_mixed or (
                (
                    self.prev_hypothesis_lang == "en"
                    and bool(_LATIN_RE.search(first_seg_text))
                )
                or (
                    self.prev_hypothesis_lang == "hi"
                    and bool(_DEVANAGARI_RE.search(first_seg_text))
                )
            )
            safe_switch_cutoff = total_sec - 1.5
            preserved: list[tuple[float, float, str]] = []
            for p_start, p_end, p_text in self.prev_hypothesis_segments:
                if p_end <= safe_switch_cutoff:
                    # Preserve if skipped in new pass OR overlaps an early segment whose script was lost
                    overlaps_later_only = abs_segments[0][0] >= p_end - 0.3
                    replaced_multi = (
                        not first_preserves_prev_script
                        and len(abs_segments) >= 2
                        and abs_segments[0][1] <= p_end + 0.5
                    )
                    replaced_single_span = (
                        not first_preserves_prev_script
                        and len(abs_segments) == 1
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
                                if not self._is_auto_or_bilingual
                                and detected_lang in PRIMARY_LANGUAGES
                                else self.language_hint
                            ),
                            "initial_prompt": None,
                            "beam_size": beam_size,
                            "allow_vad_fallback": True,
                        }
                        if (
                            self._supports_prior_lang_kw
                            and not self._is_auto_or_bilingual
                            and detected_lang in PRIMARY_LANGUAGES
                        ):
                            tail_kwargs["session_prior_lang"] = detected_lang
                        tail_segs, tail_lang, tail_prob = self.engine.transcribe_window(
                            **tail_kwargs
                        )
                        if tail_lang and tail_lang not in ("unknown", "auto"):
                            detected_lang = tail_lang
                            lang_prob = tail_prob
                            tail_accept = (
                                not self._is_auto_or_bilingual
                                or (
                                    tail_lang in PRIMARY_LANGUAGES
                                    and tail_prob >= SESSION_PRIOR_MIN_CONFIDENCE
                                )
                                or tail_prob >= OTHER_LANG_MIN_CONFIDENCE
                            )
                            if tail_accept:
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
            self.prev_hypothesis_lang = hypothesis_lang
            self.window_start_sec = total_sec
            self._overlap_retained = False
            self._window_anchors = []
            self.finalized = True
            return self._build_state(
                is_final=True,
                has_speech=True,
                allow_script_inference=accept_lang or _has_mixed_script(self.confirmed_text),
            )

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
        self.prev_hypothesis_lang = (
            hypothesis_lang
            if accept_lang
            or (detected_lang in PRIMARY_LANGUAGES and lang_prob >= PRIMARY_MIN_CONFIDENCE)
            or hypothesis_lang == "hi-en"
            else "unknown"
        )
        self.interim_text = " ".join(s[2] for s in remaining_segments).strip()
        return self._build_state(
            is_final=False,
            has_speech=True,
            allow_script_inference=accept_lang
            or _has_mixed_script(_append_text_segment(self.confirmed_text, self.interim_text)),
        )

    def _build_state(
        self,
        is_final: bool,
        has_speech: bool,
        allow_script_inference: bool | None = None,
    ) -> TranscriptStateUpdate:
        full_text = _append_text_segment(self.confirmed_text, self.interim_text)
        if allow_script_inference is None:
            allow_script_inference = (
                self.language_hint in ("hi", "hi-en")
                or bool(self.lang_counts)
                or _has_mixed_script(full_text)
            )
        primary_lang, detected_langs = classify_mixed_language(
            text=full_text,
            lang_counts=self.lang_counts,
            fallback_lang=self.last_language,
            allow_script_inference=allow_script_inference,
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
