"""Terminology glossary: approved translations of domain terms, loaded from YAML."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from mcp_asr_mt.backends.base import TermHint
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

    def find_in_text(
        self, text: str, source_lang: LanguageCode, target_lang: LanguageCode
    ) -> list[TermHint]:
        """Approved `target_lang` translations of the terms that occur in `text`.

        Matches whole words, ignoring case and spacing. Inflected forms ("rozpoznawania mowy")
        are not matched yet.
        """
        haystack = _normalize(text)
        hints = []
        for entry in self.entries:
            target = entry.term if entry.lang == target_lang else None
            target = target or next(iter(entry.translations.get(target_lang, [])), None)
            if target is None:
                continue
            spellings = list(entry.translations.get(source_lang, []))
            if entry.lang == source_lang:
                spellings.insert(0, entry.term)
            for spelling in spellings:
                if re.search(rf"(?<!\w){re.escape(_normalize(spelling))}(?!\w)", haystack):
                    hints.append(TermHint(spelling, target))
                    break
        return hints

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
