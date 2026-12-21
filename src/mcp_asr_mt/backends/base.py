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
    confidence: float | None  # None: the backend gives no score


class Transcription(NamedTuple):
    text: str
    language: LanguageCode


class TermHint(NamedTuple):
    """An approved translation of a term that occurs in the text being translated."""

    source: str
    target: str


class Translator(Protocol):
    name: str
    # Whether `terms` affect the output. The server passes and reports them only if so.
    uses_glossary: bool

    async def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        terms: Sequence[TermHint] = (),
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
