"""Backend interfaces. The MCP layer depends only on these, never on a concrete model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Protocol

from mcp_asr_mt.audio import AudioClip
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
    model: str | None = None  # which model, when the backend picks one per language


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

    async def transcribe(self, audio: AudioClip, language: LanguageCode) -> Transcription:
        """The server detects the language first when the caller does not give it."""
        ...


class TextLanguageDetector(Protocol):
    name: str

    async def detect_text(self, text: str, candidates: Sequence[LanguageCode]) -> Detection: ...


class AudioLanguageDetector(Protocol):
    name: str

    async def detect_audio(
        self, audio: AudioClip, candidates: Sequence[LanguageCode]
    ) -> Detection: ...
