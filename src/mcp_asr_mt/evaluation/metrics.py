"""Metrics: chrF (sacrebleu), WER / CER (jiwer)."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence

_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'"})


def normalize(text: str) -> str:
    """For WER: casefold, unify apostrophes, drop punctuation and symbols, collapse spaces.

    Apostrophes inside words stay (Belarusian "пер'е"); dashes become spaces.
    """
    text = text.casefold().translate(_APOSTROPHES)
    chars = []
    for ch in text:
        category = unicodedata.category(ch)
        if ch == "'" or not category.startswith(("P", "S")):
            chars.append(ch)
        else:
            chars.append(" ")
    words = [w.strip("'") for w in "".join(chars).split()]
    return " ".join(w for w in words if w)


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    import jiwer

    refs, hyps = _normalized_pairs(references, hypotheses)
    return float(jiwer.wer(refs, hyps))


def char_error_rate(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    import jiwer

    refs, hyps = _normalized_pairs(references, hypotheses)
    return float(jiwer.cer(refs, hyps))


def _normalized_pairs(
    references: Sequence[str], hypotheses: Sequence[str]
) -> tuple[list[str], list[str]]:
    pairs = [(normalize(r), normalize(h)) for r, h in zip(references, hypotheses, strict=True)]
    pairs = [(r, h) for r, h in pairs if r]  # an empty reference has no defined error rate
    return [r for r, _ in pairs], [h for _, h in pairs]


def chrf(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf(list(hypotheses), [list(references)]).score
