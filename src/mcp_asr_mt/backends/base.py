"""Backend interfaces. The MCP layer depends only on these, never on a concrete model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from mcp_asr_mt.languages import LanguageCode


class BackendError(Exception):
    """An expected backend failure (service down, unsupported input).

    The message is shown to the model, so it should say what went wrong and what to try.
    """


class Detection(NamedTuple):
    language: LanguageCode
    confidence: float


class Transcription(NamedTuple):
    text: str
    language: LanguageCode


class Translator(Protocol):
    name: str

    async def translate(
        self, text: str, source_lang: LanguageCode, target_lang: LanguageCode
    ) -> str: ...


class Transcriber(Protocol):
    name: str

    async def transcribe(self, audio: bytes, language: LanguageCode | None) -> Transcription:
        """`audio` is the raw file content; `language=None` means detect it."""
        ...


class LanguageDetector(Protocol):
    name: str

    async def detect_text(self, text: str, candidates: Sequence[LanguageCode]) -> Detection: ...

    async def detect_audio(self, audio: bytes, candidates: Sequence[LanguageCode]) -> Detection: ...
