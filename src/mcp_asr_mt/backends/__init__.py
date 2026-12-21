"""Backends behind the tools: `fake`, local models, or HTTP services."""

from mcp_asr_mt.backends.base import (
    BackendError,
    Detection,
    LanguageDetector,
    TermHint,
    Transcriber,
    Transcription,
    Translator,
)
from mcp_asr_mt.backends.factory import Backends, build_backends

__all__ = [
    "BackendError",
    "Backends",
    "Detection",
    "LanguageDetector",
    "TermHint",
    "Transcriber",
    "Transcription",
    "Translator",
    "build_backends",
]
