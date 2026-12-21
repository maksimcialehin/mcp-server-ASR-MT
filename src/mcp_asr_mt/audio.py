"""Audio arriving in a tool call (a local file path or inline base64), and its decoding."""

from __future__ import annotations

import base64
import binascii
import shutil
import subprocess
import tempfile
from pathlib import Path

import anyio
import anyio.to_thread
import numpy as np

from mcp_asr_mt.config import AudioConfig

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm"})
SAMPLE_RATE = 16_000  # what Whisper and the ECAPA language ID expect
DECODE_TIMEOUT_S = 120


class AudioInputError(ValueError):
    """Bad audio argument; the message is meant for the model."""


class AudioClip:
    """Raw audio file content, decoded to 16 kHz mono float32 on first use.

    One tool call may need the samples twice (language ID, then transcription); they are
    decoded once.
    """

    def __init__(self, data: bytes, max_duration_s: float = float("inf")):
        self.data = data
        self.max_duration_s = max_duration_s
        self._samples: np.ndarray | None = None
        self._lock = anyio.Lock()

    async def samples(self) -> np.ndarray:
        async with self._lock:
            if self._samples is None:
                samples = await anyio.to_thread.run_sync(decode_audio, self.data)
                if len(samples) > self.max_duration_s * SAMPLE_RATE:
                    raise AudioInputError(
                        f"Audio is longer than {self.max_duration_s:g} s; send a shorter clip."
                    )
                self._samples = samples
        return self._samples


def decode_audio(data: bytes) -> np.ndarray:
    """Any format ffmpeg reads → 16 kHz mono float32. Blocking."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioInputError("ffmpeg is not installed on the server; it is needed to read audio.")
    # A temporary file, not a pipe: ffmpeg cannot read m4a / mp4 with the index at the end
    # (common for phone recordings) from a pipe.
    with tempfile.NamedTemporaryFile() as file:
        file.write(data)
        file.flush()
        command = [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", file.name,
            "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
        ]  # fmt: skip
        try:
            result = subprocess.run(
                command, capture_output=True, timeout=DECODE_TIMEOUT_S, check=False
            )
        except subprocess.TimeoutExpired as e:
            raise AudioInputError(f"Decoding took longer than {DECODE_TIMEOUT_S} s.") from e
    if result.returncode != 0:
        reason = result.stderr.decode(errors="replace").strip().splitlines()
        raise AudioInputError(
            f"Could not decode the audio: {reason[-1] if reason else 'unknown error'}"
        )
    # A writable copy: torch.from_numpy warns on (and must not write to) read-only buffers.
    samples = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise AudioInputError("The audio contains no samples.")
    return samples


def read_audio(path: str | None, data_base64: str | None, config: AudioConfig) -> bytes:
    """Return the raw audio file content from exactly one of `path` and `data_base64`."""
    if path is not None and data_base64 is None:
        audio = _read_file(path, config)
    elif data_base64 is not None and path is None:
        audio = _decode(data_base64, config)
    else:
        raise AudioInputError("Pass exactly one of audio_path and audio_base64.")
    if not audio:
        raise AudioInputError("Audio is empty.")
    return audio


def _limit(config: AudioConfig) -> str:
    return f"{config.max_bytes // (1024 * 1024)} MiB"


def _read_file(path: str, config: AudioConfig) -> bytes:
    if not config.allow_paths:
        raise AudioInputError("This server does not read files by path; send audio_base64.")
    file = Path(path).expanduser()
    if file.suffix.lower() not in AUDIO_SUFFIXES:
        raise AudioInputError(
            f"Unsupported audio file type {file.suffix!r}; "
            f"expected one of {', '.join(sorted(AUDIO_SUFFIXES))}."
        )
    if not file.is_file():
        raise AudioInputError(f"Audio file not found: {file}")
    if file.stat().st_size > config.max_bytes:
        raise AudioInputError(f"Audio file is larger than {_limit(config)}.")
    return file.read_bytes()


def _decode(data_base64: str, config: AudioConfig) -> bytes:
    # Check the encoded size first so an oversized payload is never decoded.
    if len(data_base64) * 3 // 4 > config.max_bytes:
        raise AudioInputError(f"Audio is larger than {_limit(config)}.")
    try:
        return base64.b64decode(data_base64, validate=True)
    except binascii.Error as e:
        raise AudioInputError("audio_base64 is not valid base64.") from e
