"""Deterministic stand-ins for tests, CI and wiring up an MCP client without any models."""

from __future__ import annotations

from collections.abc import Sequence

from mcp_asr_mt.audio import AudioClip
from mcp_asr_mt.backends.base import Detection, TermHint, Transcription
from mcp_asr_mt.languages import LanguageCode

# Letters that set a language apart, checked in order: Ukrainian before Belarusian,
# since both use "і".
_MARKERS: dict[LanguageCode, str] = {
    "uk": "їєґ",
    "be": "ўі",
    "pl": "ąćęłńśźż",
    "de": "äöüß",
}


class FakeTranslator:
    name = "fake"
    uses_glossary = False

    async def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        terms: Sequence[TermHint] = (),
    ) -> str:
        return f"[{source_lang}→{target_lang}] {text}"


class FakeTranscriber:
    """Never decodes the audio, so tests need neither ffmpeg nor real audio."""

    name = "fake"

    async def transcribe(self, audio: AudioClip, language: LanguageCode) -> Transcription:
        return Transcription(f"fake transcript of {len(audio.data)} bytes", language)


class FakeTextLanguageDetector:
    """Guesses by script and marker letters, so tests read naturally (Polish text → pl)."""

    name = "fake"

    async def detect_text(self, text: str, candidates: Sequence[LanguageCode]) -> Detection:
        letters = set(text.lower())
        for lang, markers in _MARKERS.items():
            if lang in candidates and letters & set(markers):
                return Detection(lang, 1.0)
        cyrillic = any("а" <= ch <= "я" for ch in letters)
        for lang in candidates:
            if (lang in ("be", "ru", "uk")) == cyrillic:
                return Detection(lang, 0.5)
        return Detection(candidates[0], 0.0)


class FakeAudioLanguageDetector:
    name = "fake"

    async def detect_audio(self, audio: AudioClip, candidates: Sequence[LanguageCode]) -> Detection:
        return Detection(candidates[0], 1.0)
