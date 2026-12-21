"""Structured tool results. Their JSON schemas are published to MCP clients as output schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field

from mcp_asr_mt.languages import LanguageCode


class TranslationResult(BaseModel):
    text: str = Field(description="Translated text")
    source_lang: LanguageCode
    target_lang: LanguageCode
    source_detected: bool = Field(description="True if source_lang was detected, not given")
    glossary_terms: list[str] = Field(
        description="Terms in the text whose approved translations the backend was given"
    )
    backend: str


class LanguageDetectionResult(BaseModel):
    language: LanguageCode
    confidence: float | None = Field(ge=0, le=1, description="None if the backend gives no score")
    candidates: list[LanguageCode] = Field(description="Languages the detector chose from")
    backend: str


class TranscriptionResult(BaseModel):
    text: str
    language: LanguageCode
    language_detected: bool = Field(description="True if the language was detected, not given")
    backend: str
    model: str | None = Field(None, description="Model used, for backends with one per language")


class GlossaryEntry(BaseModel):
    term: str
    lang: LanguageCode = Field(description="Language of `term`")
    translations: dict[LanguageCode, list[str]] = Field(
        description="Approved translations, preferred one first"
    )
    note: str | None = None


class GlossaryMatches(BaseModel):
    query: str
    entries: list[GlossaryEntry]
