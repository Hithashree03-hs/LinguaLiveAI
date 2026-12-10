import io
import logging

import av
import numpy as np

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000


class AudioDecodeError(Exception):
    """Raised when an incoming audio stream cannot be decoded."""


def _looks_like_supported_container(data: bytes) -> bool:
    if len(data) < 4:
        return False
    if data.startswith(b"\x1a\x45\xdf\xa3"):  # EBML / WebM / Matroska
        return True
    if data.startswith(b"OggS"):
        return True
    if data.startswith(b"RIFF") or data.startswith(b"RF64"):
        return True
    if data.startswith(b"ID3") or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return True
    if len(data) >= 8 and data[4:8] == b"ftyp":  # MP4 / M4A
        return True
    return False


def decode_audio_bytes_to_pcm16k(raw_bytes: bytes, is_final: bool = False) -> np.ndarray:
    """
    Decode encoded audio bytes (WebM/Opus, Ogg, MP4, WAV, MP3) into
    mono 16kHz float32 PCM samples in [-1.0, 1.0].

    Gracefully returns an empty array if the stream header is still incomplete
    during early streaming chunks, and raises AudioDecodeError on invalid data.
    """
    if not raw_bytes:
        return np.empty(0, dtype=np.float32)

    if len(raw_bytes) < 64 and not is_final:
        return np.empty(0, dtype=np.float32)

    if not _looks_like_supported_container(raw_bytes) and len(raw_bytes) >= 256:
        raise AudioDecodeError("Unsupported or corrupted audio stream format.")

    buffer = io.BytesIO(raw_bytes)
    resampler = av.AudioResampler(
        format="flt",
        layout="mono",
        rate=TARGET_SAMPLE_RATE,
    )
    chunks: list[np.ndarray] = []

    try:
        with av.open(buffer, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                if is_final or len(raw_bytes) > 8192:
                    raise AudioDecodeError("No audio stream found in received media.")
                return np.empty(0, dtype=np.float32)

            try:
                for frame in container.decode(audio=0):
                    resampled_frames = resampler.resample(frame)
                    for resampled in resampled_frames:
                        arr = resampled.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr.reshape(-1)
                        chunks.append(arr.astype(np.float32, copy=False))
            except (av.EOFError, av.InvalidDataError) as partial_exc:
                # Growing MediaRecorder streams can end mid-packet on the final byte;
                # retain any complete frames decoded before the truncated tail.
                if not chunks and (is_final or len(raw_bytes) > 16384):
                    raise AudioDecodeError(
                        f"Could not decode audio payload: {partial_exc}"
                    ) from partial_exc
                logger.debug("Partial tail ignored during incremental decode: %s", partial_exc)

            # Flush resampler tail
            try:
                for flushed in resampler.resample(None):
                    arr = flushed.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr.reshape(-1)
                    chunks.append(arr.astype(np.float32, copy=False))
            except Exception:
                pass

    except AudioDecodeError:
        raise
    except av.FFmpegError as exc:
        if not is_final and len(raw_bytes) < 4096 and _looks_like_supported_container(raw_bytes):
            return np.empty(0, dtype=np.float32)
        raise AudioDecodeError(f"Failed to decode audio container: {exc}") from exc
    except Exception as exc:
        raise AudioDecodeError(f"Unexpected audio decoding error: {exc}") from exc

    if not chunks:
        return np.empty(0, dtype=np.float32)

    pcm = np.concatenate(chunks)
    if pcm.size == 0:
        return pcm

    pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32, copy=False)
    np.clip(pcm, -1.0, 1.0, out=pcm)
    return pcm


def _abs_and_rms(pcm: np.ndarray) -> tuple[np.ndarray, float, float]:
    if pcm.size == 0:
        return np.empty(0, dtype=np.float32), 0.0, 0.0
    abs_pcm = np.abs(pcm)
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
    return abs_pcm, rms, float(np.max(abs_pcm))


def is_audio_effectively_silent(pcm: np.ndarray, rms_threshold: float = 0.0012) -> bool:
    """Return True when PCM buffer contains negligible acoustic energy or only a tiny click."""
    if pcm.size == 0:
        return True
    abs_pcm, rms, peak = _abs_and_rms(pcm)
    if rms >= rms_threshold:
        return False
    if peak < 0.005:
        return True
    p98 = float(np.percentile(abs_pcm, 98))
    return p98 < 0.004


def has_audible_speech_frame(
    pcm: np.ndarray,
    frame_rms_threshold: float = 0.0045,
    frame_samples: int = 3200,
) -> bool:
    """Return True if any 200ms frame holds enough energy to justify an un-VADed final retry."""
    if pcm.size == 0:
        return False
    abs_pcm, rms, _ = _abs_and_rms(pcm)
    if rms >= frame_rms_threshold:
        return True
    if pcm.size <= frame_samples:
        return rms >= frame_rms_threshold
    step = max(1, frame_samples // 2)
    for offset in range(0, pcm.size - frame_samples + 1, step):
        frame = abs_pcm[offset : offset + frame_samples]
        if float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))) >= frame_rms_threshold:
            return True
    tail = abs_pcm[-frame_samples:]
    return float(np.sqrt(np.mean(np.square(tail, dtype=np.float64)))) >= frame_rms_threshold
