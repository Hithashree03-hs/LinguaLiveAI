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


def is_audio_effectively_silent(pcm: np.ndarray, rms_threshold: float = 0.0012) -> bool:
    """Return True when PCM buffer contains negligible acoustic energy."""
    if pcm.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
    peak = float(np.max(np.abs(pcm)))
    return rms < rms_threshold and peak < 0.005
