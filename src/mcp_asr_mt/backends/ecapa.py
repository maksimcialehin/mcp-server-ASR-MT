"""`ecapa` spoken language ID: SpeechBrain ECAPA-TDNN trained on VoxLingua107, on CPU.

~21M parameters and tens of milliseconds per clip. In voice-agent it recognized Belarusian
in 97-100% of FLEURS clips, where Whisper's own language detection never did.
Adapted from voice-agent's asr/lid.py and asr/language.py.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mcp_asr_mt.audio import SAMPLE_RATE, AudioClip
from mcp_asr_mt.backends.base import BackendError, Detection
from mcp_asr_mt.backends.local import LocalModel
from mcp_asr_mt.config import EcapaSettings
from mcp_asr_mt.languages import LanguageCode

# The first 30 s decide the language as well as the whole clip, at a fraction of the cost.
MAX_SAMPLES = 30 * SAMPLE_RATE
CHECKPOINT = "embedding_model.ckpt"


def pick_language(
    probs: Mapping[str, float], candidates: Sequence[LanguageCode]
) -> tuple[LanguageCode, float]:
    """The most likely candidate, with its probability renormalized over the candidates.

    Belarusian speech often scores higher as Russian or Ukrainian. Restricting the choice
    turns "ru 0.55 / be 0.30" into "be", which is what the tools can handle.
    """
    scores = {lang: float(probs.get(lang, 0.0)) for lang in candidates}
    lang = max(scores, key=lambda code: scores[code])
    total = sum(scores.values())
    return lang, (scores[lang] / total if total > 0 else 0.0)


class EcapaLanguageDetector:
    name = "ecapa"

    def __init__(self, settings: EcapaSettings):
        self.settings = settings
        self._model = LocalModel(self._load)

    async def detect_audio(self, audio: AudioClip, candidates: Sequence[LanguageCode]) -> Detection:
        samples = (await audio.samples())[:MAX_SAMPLES]
        probs = await self._model.run(lambda model: model.probs(samples))
        return Detection(*pick_language(probs, candidates))

    def _load(self) -> _Ecapa:
        model_dir = self.settings.model_dir
        if not (model_dir / CHECKPOINT).exists():
            raise BackendError(
                f"ECAPA language ID model not found in {model_dir}. "
                "Download it with `uv run mcp-asr-mt download ecapa`."
            )
        return _Ecapa(str(model_dir))


class _Ecapa:
    def __init__(self, model_dir: str):
        try:
            import torch
            from speechbrain.inference.classifiers import EncoderClassifier
        except ImportError as e:
            raise BackendError("The ecapa backend needs the lid extra: uv sync --extra lid") from e
        # speechbrain logs a harmless label-encoder warning while loading.
        logging.getLogger("speechbrain").setLevel(logging.ERROR)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Loads offline, never downloads at serve time: the source is the local directory,
            # and so is `pretrained_path`, which the model's hyperparams.yaml points at the Hub.
            self._model: Any = EncoderClassifier.from_hparams(
                source=model_dir,
                savedir=model_dir,
                run_opts={"device": "cpu"},
                overrides={"pretrained_path": model_dir},
            )
        self._torch = torch
        labels = self._model.hparams.label_encoder.ind2lab
        # Labels look like "be: Belarusian".
        self._codes = [labels[i].split(":")[0] for i in range(len(labels))]

    def probs(self, samples: np.ndarray) -> dict[str, float]:
        """Language code → probability. Blocking."""
        with self._torch.inference_mode():
            log_probs = self._model.classify_batch(self._torch.from_numpy(samples)[None])[0][0]
        return dict(zip(self._codes, log_probs.exp().tolist(), strict=True))
