"""Terminology glossary: approved translations of domain terms, loaded from YAML."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from mcp_asr_mt.languages import LanguageCode
from mcp_asr_mt.schemas import GlossaryEntry

log = logging.getLogger(__name__)


class _GlossaryFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: list[GlossaryEntry] = []


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


class Glossary:
    def __init__(self, entries: list[GlossaryEntry]):
        self.entries = entries
        # Every spelling of an entry (its term and each translation) points back to it.
        self._index: dict[str, list[GlossaryEntry]] = {}
        for entry in entries:
            spellings = {entry.term, *(t for ts in entry.translations.values() for t in ts)}
            for spelling in spellings:
                self._index.setdefault(_normalize(spelling), []).append(entry)

    @classmethod
    def load(cls, path: Path) -> Glossary:
        if not path.exists():
            log.warning("glossary file %s not found; the glossary is empty", path)
            return cls([])
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls(_GlossaryFile.model_validate(data).entries)

    def lookup(self, query: str, target_lang: LanguageCode | None = None) -> list[GlossaryEntry]:
        """Entries whose term or any translation equals `query` (case and spaces ignored)."""
        matches = self._index.get(_normalize(query), [])
        if target_lang is None:
            return list(matches)
        return [
            entry.model_copy(update={"translations": {target_lang: translations}})
            for entry in matches
            if (translations := entry.translations.get(target_lang))
        ]
