"""Languages the tools accept, with the names and codes each backend needs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

# ISO 639-1. The focus is en / pl / be; ru, uk and de are here as common neighbours
# (and as the languages Belarusian is most often confused with).
LanguageCode = Literal["en", "pl", "be", "ru", "uk", "de"]


@dataclass(frozen=True)
class Language:
    name: str  # English name, used in LLM prompts
    nllb: str  # FLORES-200 code used by NLLB


LANGUAGES: dict[str, Language] = {
    "en": Language("English", "eng_Latn"),
    "pl": Language("Polish", "pol_Latn"),
    "be": Language("Belarusian", "bel_Cyrl"),
    "ru": Language("Russian", "rus_Cyrl"),
    "uk": Language("Ukrainian", "ukr_Cyrl"),
    "de": Language("German", "deu_Latn"),
}

assert set(LANGUAGES) == set(get_args(LanguageCode))
