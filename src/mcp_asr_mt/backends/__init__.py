"""Backends behind the tools: `fake`, local models, or HTTP services."""

from mcp_asr_mt.backends.base import (
    AudioLanguageDetector,
    BackendError,
    Detection,
    TermHint,
    TextLanguageDetector,
    Transcriber,
    Transcription,
    Translator,
)
from mcp_asr_mt.backends.factory import Backends, build_backends

__all__ = [
    "AudioLanguageDetector",
    "BackendError",
    "Backends",
    "Detection",
    "TermHint",
    "TextLanguageDetector",
    "Transcriber",
    "Transcription",
    "Translator",
    "build_backends",
]
