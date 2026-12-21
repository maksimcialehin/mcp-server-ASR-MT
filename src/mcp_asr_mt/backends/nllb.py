"""`nllb` translation backend: NLLB-200 converted to CTranslate2, in the server process.

Tokenization uses SentencePiece directly, so inference needs no transformers or torch; the
token format matches transformers' NllbTokenizer (checked in tests/test_models.py).
Note: NLLB weights are CC-BY-NC-4.0.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from mcp_asr_mt.backends.base import BackendError, TermHint
from mcp_asr_mt.backends.local import LocalModel
from mcp_asr_mt.config import NLLBSettings
from mcp_asr_mt.languages import LANGUAGES, LanguageCode

SPM_FILE = "sentencepiece.bpe.model"
# NLLB was trained on single sentences; longer inputs get truncated or drift.
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
MAX_DECODING_LENGTH = 512


class _Model(NamedTuple):
    translator: Any  # ctranslate2.Translator
    spm: Any  # sentencepiece.SentencePieceProcessor


def split_sentences(text: str) -> list[list[str]]:
    """Lines of sentences; an empty line stays an empty list, so paragraphs survive."""
    return [[s for s in _SENTENCE_END.split(line.strip()) if s] for line in text.split("\n")]


def join_sentences(lines: list[list[str]]) -> str:
    return "\n".join(" ".join(sentences) for sentences in lines)


class NLLBTranslator:
    name = "nllb"
    uses_glossary = False  # NLLB has no way to take term hints

    def __init__(self, settings: NLLBSettings):
        self.settings = settings
        self._model = LocalModel(self._load)

    async def translate(
        self,
        text: str,
        source_lang: LanguageCode,
        target_lang: LanguageCode,
        terms: Sequence[TermHint] = (),
    ) -> str:
        lines = split_sentences(text)
        sentences = [s for line in lines for s in line]
        source, target = LANGUAGES[source_lang].nllb, LANGUAGES[target_lang].nllb
        beam_size = self.settings.beam_size
        translated = iter(
            await self._model.run(
                lambda m: translate_batch(m, sentences, source, target, beam_size)
            )
        )
        return join_sentences([[next(translated) for _ in line] for line in lines])

    def _load(self) -> _Model:
        model_dir = self.settings.model_dir
        if not (model_dir / "model.bin").is_file() or not (model_dir / SPM_FILE).is_file():
            raise BackendError(
                f"NLLB model not found in {model_dir}. Convert it once with "
                "`uv run --extra convert mcp-asr-mt download nllb`."
            )
        try:
            import ctranslate2
            import sentencepiece
        except ImportError as e:
            raise BackendError("The nllb backend needs the nmt extra: uv sync --extra nmt") from e
        translator = ctranslate2.Translator(
            str(model_dir),
            device=self.settings.device,
            compute_type=self.settings.compute_type,
            intra_threads=self.settings.n_threads,
        )
        spm = sentencepiece.SentencePieceProcessor(model_file=str(model_dir / SPM_FILE))
        return _Model(translator, spm)


def translate_batch(
    model: _Model, sentences: list[str], source: str, target: str, beam_size: int
) -> list[str]:
    """Blocking. `source` / `target` are FLORES-200 codes such as pol_Latn."""
    if not sentences:
        return []
    tokens = [[source, *model.spm.encode(s, out_type=str), "</s>"] for s in sentences]
    results = model.translator.translate_batch(
        tokens,
        target_prefix=[[target]] * len(tokens),
        beam_size=beam_size,
        max_decoding_length=MAX_DECODING_LENGTH,
        max_batch_size=32,
    )
    translations = []
    for result in results:
        hypothesis = result.hypotheses[0]
        if hypothesis[:1] == [target]:
            hypothesis = hypothesis[1:]
        translations.append(model.spm.decode(hypothesis))
    return translations
