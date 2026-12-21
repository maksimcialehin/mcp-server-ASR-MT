"""Evaluation code on synthetic data: no FLEURS or models needed."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mcp_asr_mt.backends.fake import FakeTranslator
from mcp_asr_mt.evaluation import fleurs, mt
from mcp_asr_mt.evaluation.__main__ import markdown_table, parse_direction
from mcp_asr_mt.evaluation.metrics import (
    char_error_rate,
    chrf,
    normalize,
    word_error_rate,
)

pytest.importorskip("sacrebleu")
pytest.importorskip("jiwer")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello, World!", "hello world"),
        ("Дэль Потра меў перавагу, аднак 6-6.", "дэль потра меў перавагу аднак 6 6"),
        ("пер’е і пер'е", "пер'е і пер'е"),
        ("'quoted' — text…", "quoted text"),
        ("Zażółć  GĘŚLĄ", "zażółć gęślą"),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


def test_error_rates_ignore_case_and_punctuation():
    assert word_error_rate(["Ala ma kota."], ["ala ma kota"]) == 0.0
    assert word_error_rate(["ala ma kota"], ["ala ma psa"]) == pytest.approx(1 / 3)
    assert char_error_rate(["abcd"], ["abce"]) == pytest.approx(0.25)


def test_empty_references_are_skipped():
    assert word_error_rate(["", "ala ma kota"], ["coś", "ala ma kota"]) == 0.0


def test_chrf_orders_systems():
    references = ["The cat sat on the mat."]
    assert chrf(references, references) == pytest.approx(100.0)
    assert chrf(references, ["The cat sat on a mat."]) > chrf(references, ["Dogs run."])


def test_parse_direction():
    assert parse_direction("en-be") == ("en", "be")
    with pytest.raises(Exception, match="expected"):
        parse_direction("en-xx")


def write_fleurs(root: Path, config: str, rows: list[dict]) -> None:
    path = root / "parquet-data" / config / "validation-00000-of-00001.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def fake_fleurs(tmp_path, monkeypatch):
    def row(i, text):
        audio = {"bytes": b"RIFF", "path": f"{i}.wav"}
        return {"id": i, "raw_transcription": text, "audio": audio, "num_samples": 32_000}

    write_fleurs(tmp_path, "en_us", [row(1, "One."), row(1, "One again."), row(2, "Two.")])
    write_fleurs(tmp_path, "pl_pl", [row(2, "Dwa."), row(1, "Jeden."), row(3, "Trzy.")])
    monkeypatch.setattr(
        fleurs,
        "parquet_path",
        lambda lang, split, download=False: (
            tmp_path / "parquet-data" / fleurs.CONFIGS[lang] / f"{split}-00000-of-00001.parquet"
        ),
    )


def test_aligned_sentences_join_on_id_and_keep_the_first_reading(fake_fleurs):
    assert fleurs.aligned_sentences(["en", "pl"], "validation") == [
        (1, {"en": "One.", "pl": "Jeden."}),
        (2, {"en": "Two.", "pl": "Dwa."}),
    ]


def test_utterances_one_per_id(fake_fleurs):
    utterances = fleurs.utterances("en", "validation")

    assert [(u.id, u.text) for u in utterances] == [(1, "One."), (2, "Two.")]
    assert utterances[0].duration_s == 2.0


@pytest.mark.anyio
async def test_mt_run_save_and_summarize(tmp_path):
    sentences: mt.Sentences = [
        (1, {"en": "One.", "pl": "Jeden."}),
        (2, {"en": "Two.", "pl": "Dwa."}),
    ]

    segments, meta = await mt.translate_all(
        FakeTranslator(), "fake", sentences, [("en", "pl"), ("pl", "en")]
    )
    mt.save_run(tmp_path, "fake", segments, meta)
    rows = mt.summarize(tmp_path)

    assert [s.hypothesis for s in segments[:2]] == ["[en→pl] One.", "[en→pl] Two."]
    assert meta["rss_model_mb"] >= 0
    assert [(r["direction"], r["n"], r["errors"]) for r in rows] == [
        ("en→pl", 2, 0),
        ("pl→en", 2, 0),
    ]
    assert "| fake | en→pl | 2 | 0 |" in markdown_table(rows)
