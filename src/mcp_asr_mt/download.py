"""`mcp-asr-mt download`: fetch or convert the model files the local backends read.

The server itself never downloads: a backend whose files are missing answers with an error
that points here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from mcp_asr_mt.backends.ecapa import CHECKPOINT
from mcp_asr_mt.backends.nllb import SPM_FILE
from mcp_asr_mt.config import Config, EcapaSettings, NLLBSettings, WhisperSettings


class DownloadError(Exception):
    pass


def download_whisper(settings: WhisperSettings) -> list[Path]:
    """Every ggml file the settings name: the default model and the per-language ones."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    paths = []
    for model in settings.all_models():
        path = model.model_path
        if not path.is_file():
            try:
                hf_hub_download(model.hf_repo, path.name, local_dir=path.parent)
            except (EntryNotFoundError, RepositoryNotFoundError) as e:
                raise DownloadError(
                    f"{path.name} is not in the Hugging Face repo {model.hf_repo}: upload it there "
                    "(README, 'A Whisper model per language') or fix the config."
                ) from e
        paths.append(path)
    return paths


def download_ecapa(settings: EcapaSettings) -> Path:
    model_dir = settings.model_dir
    if not (model_dir / CHECKPOINT).exists():
        from huggingface_hub import snapshot_download

        snapshot_download(
            settings.hf_model,
            local_dir=model_dir,
            allow_patterns=["hyperparams.yaml", "*.ckpt", "label_encoder.txt"],
        )
    return model_dir


def download_nllb(settings: NLLBSettings) -> Path:
    """Download the Hugging Face model and convert it to CTranslate2 (~2.5 GB download)."""
    model_dir = settings.model_dir
    if (model_dir / "model.bin").is_file() and (model_dir / SPM_FILE).is_file():
        return model_dir
    try:
        from ctranslate2.converters import TransformersConverter
    except ImportError as e:
        raise DownloadError(
            "Converting NLLB needs the nmt and convert extras: uv sync --extra nmt --extra convert"
        ) from e
    try:
        converter = TransformersConverter(settings.hf_model, copy_files=[SPM_FILE])
        converter.convert(str(model_dir), quantization=settings.quantization, force=True)
    except ImportError as e:  # transformers or torch missing
        raise DownloadError(
            f"Converting NLLB needs the convert extra: uv sync --extra convert ({e})"
        ) from e
    return model_dir


MODELS: dict[str, Callable[[Config], Path | list[Path]]] = {
    "whisper": lambda config: download_whisper(config.transcribe.whisper),
    "ecapa": lambda config: download_ecapa(config.detect_language.ecapa),
    "nllb": lambda config: download_nllb(config.translate.nllb),
}


def models_in_use(config: Config) -> list[str]:
    """The local models the config's backends need."""
    used = {
        "whisper": config.transcribe.backend == "whisper",
        "ecapa": config.detect_language.audio_backend == "ecapa",
        "nllb": config.translate.backend == "nllb",
    }
    return [name for name, needed in used.items() if needed]


def download(config: Config, names: Sequence[str], log: Callable[[str], None] = print) -> None:
    for name in names:
        log(f"{name}: preparing…")
        result = MODELS[name](config)
        for path in result if isinstance(result, list) else [result]:
            log(f"{name}: ready in {path}")
