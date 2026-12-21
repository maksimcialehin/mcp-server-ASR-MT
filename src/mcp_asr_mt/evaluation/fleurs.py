"""FLEURS from the Hugging Face cache: aligned sentences for MT, utterances for ASR.

FLEURS sentences come from FLORES, and a sentence keeps its `id` in every language, so the
transcripts of one id form a translation test set. Several speakers read each sentence; one
recording per id is used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from mcp_asr_mt.languages import LanguageCode

FLEURS_REPO = "google/fleurs"
CONFIGS: dict[LanguageCode, str] = {
    "en": "en_us",
    "pl": "pl_pl",
    "be": "be_by",
    "ru": "ru_ru",
    "uk": "uk_ua",
    "de": "de_de",
}


@dataclass(frozen=True)
class Utterance:
    id: int
    text: str  # raw transcription, with case and punctuation
    audio: bytes  # WAV file content
    duration_s: float


def parquet_path(lang: LanguageCode, split: str, download: bool = False) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    filename = f"parquet-data/{CONFIGS[lang]}/{split}-00000-of-00001.parquet"
    try:
        path = hf_hub_download(
            FLEURS_REPO, filename, repo_type="dataset", local_files_only=not download
        )
    except LocalEntryNotFoundError as e:
        raise FileNotFoundError(
            f"FLEURS {CONFIGS[lang]}/{split} is not in the HF cache; pass --download "
            "(the file holds the audio too: hundreds of MB)"
        ) from e
    return Path(path)


def _first_per_id(rows: list[dict]) -> list[dict]:
    seen: set[int] = set()
    unique = []
    for row in rows:
        if row["id"] not in seen:
            seen.add(row["id"])
            unique.append(row)
    return unique


def aligned_sentences(
    langs: Sequence[LanguageCode], split: str, download: bool = False
) -> list[tuple[int, dict[LanguageCode, str]]]:
    """(id, {language: sentence}) for every id present in all `langs`, sorted by id."""
    import pyarrow.parquet as pq

    texts: dict[LanguageCode, dict[int, str]] = {}
    for lang in langs:
        table = pq.read_table(
            parquet_path(lang, split, download), columns=["id", "raw_transcription"]
        )
        texts[lang] = {r["id"]: r["raw_transcription"] for r in _first_per_id(table.to_pylist())}
    common = sorted(set.intersection(*(set(t) for t in texts.values())))
    return [(i, {lang: texts[lang][i] for lang in langs}) for i in common]


def utterances(
    lang: LanguageCode, split: str, limit: int | None = None, download: bool = False
) -> list[Utterance]:
    """One recording per sentence id, in file order."""
    import pyarrow.parquet as pq

    table = pq.read_table(
        parquet_path(lang, split, download),
        columns=["id", "raw_transcription", "audio", "num_samples"],
    )
    rows = _first_per_id(table.to_pylist())[:limit]
    return [
        Utterance(r["id"], r["raw_transcription"], r["audio"]["bytes"], r["num_samples"] / 16_000)
        for r in rows
    ]
