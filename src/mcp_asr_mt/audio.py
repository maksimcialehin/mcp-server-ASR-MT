"""Audio arriving in a tool call: a local file path or inline base64."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path

from mcp_asr_mt.config import AudioConfig

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm"})


class AudioInputError(ValueError):
    """Bad audio argument; the message is meant for the model."""


def read_audio(path: str | None, data_base64: str | None, config: AudioConfig) -> bytes:
    """Return the raw audio file content from exactly one of `path` and `data_base64`."""
    if (path is None) == (data_base64 is None):
        raise AudioInputError("Pass exactly one of audio_path and audio_base64.")
    limit = f"{config.max_bytes // (1024 * 1024)} MiB"

    if path is not None:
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
            raise AudioInputError(f"Audio file is larger than {limit}.")
        audio = file.read_bytes()
    else:
        # Check the encoded size first so an oversized payload is never decoded.
        if len(data_base64) * 3 // 4 > config.max_bytes:
            raise AudioInputError(f"Audio is larger than {limit}.")
        try:
            audio = base64.b64decode(data_base64, validate=True)
        except binascii.Error as e:
            raise AudioInputError("audio_base64 is not valid base64.") from e

    if not audio:
        raise AudioInputError("Audio is empty.")
    return audio
