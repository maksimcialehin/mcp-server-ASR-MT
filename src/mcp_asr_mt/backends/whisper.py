"""`whisper` transcription backend: whisper.cpp through pywhispercpp, in the server process.

Adapted from voice-agent's asr/whisper_cpp.py, without its reduced encoder windows (they
repeated sentences on real speech).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from mcp_asr_mt.audio import SAMPLE_RATE, AudioClip
from mcp_asr_mt.backends.base import BackendError, Transcription
from mcp_asr_mt.backends.local import LocalModel
from mcp_asr_mt.config import WhisperSettings
from mcp_asr_mt.languages import LanguageCode

log = logging.getLogger(__name__)

# whisper.cpp refuses inputs shorter than ~1 s; short clips are padded with silence.
MIN_SAMPLES = SAMPLE_RATE + SAMPLE_RATE // 10


def pad(samples: np.ndarray) -> np.ndarray:
    if len(samples) >= MIN_SAMPLES:
        return samples
    return np.pad(samples, (0, MIN_SAMPLES - len(samples)))


class WhisperTranscriber:
    name = "whisper"

    def __init__(self, settings: WhisperSettings):
        self.settings = settings
        # One per model file, each loaded on the first call in its language.
        self._models: dict[Path, LocalModel[Any]] = {}

    async def transcribe(self, audio: AudioClip, language: LanguageCode) -> Transcription:
        model_path = self.settings.model_for(language).model_path
        samples = pad(await audio.samples())
        text = await self._local_model(model_path).run(
            lambda model: transcribe_samples(model, samples, language)
        )
        return Transcription(text, language, model_path.name)

    def _local_model(self, model_path: Path) -> LocalModel[Any]:
        if model_path not in self._models:
            self._models[model_path] = LocalModel(lambda: self._load(model_path))
        return self._models[model_path]

    def _load(self, model_path: Path) -> Any:
        if not model_path.is_file():
            raise BackendError(
                f"Whisper model not found: {model_path}. "
                "Download it with `uv run mcp-asr-mt download whisper`."
            )
        try:
            from pywhispercpp.model import Model
        except ImportError as e:
            raise BackendError(
                "The whisper backend needs the asr extra: uv sync --extra asr"
            ) from e
        # pywhispercpp logs every call at INFO.
        logging.getLogger("pywhispercpp").setLevel(logging.WARNING)
        use_gpu = self.settings.use_gpu
        if use_gpu and "CUDA" not in Model.system_info():
            log.warning(
                "whisper.use_gpu is set, but pywhispercpp was built without CUDA: running on CPU. "
                "See README, 'Whisper on the GPU'."
            )
        model = Model(
            str(model_path),
            redirect_whispercpp_logs_to=None,
            n_threads=self.settings.n_threads,
            print_progress=False,
            print_realtime=False,
            no_context=True,
            context_params={"use_gpu": use_gpu, "flash_attn": use_gpu},
        )
        # Warm-up allocates the compute buffers, so the first real call is not slower.
        model.transcribe(np.zeros(MIN_SAMPLES, dtype=np.float32), language="en")
        return model


def transcribe_samples(model: Any, samples: np.ndarray, language: LanguageCode) -> str:
    """Blocking. Segments are joined into one text."""
    segments = model.transcribe(samples, language=language)
    return " ".join(segment.text.strip() for segment in segments).strip()
