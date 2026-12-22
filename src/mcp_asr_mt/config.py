"""Server configuration: which backend each tool uses, and its settings.

The YAML file is the single source of truth. Relative paths in it are resolved against the
file's own directory, because MCP clients start the server from any working directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationInfo

from mcp_asr_mt.languages import LanguageCode

DEFAULT_CONFIG = Path("configs/config.yaml")
CONFIG_ENV = "MCP_ASR_MT_CONFIG"
DEFAULT_CANDIDATES: tuple[LanguageCode, ...] = ("en", "pl", "be")


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    value = value.expanduser()
    base_dir = (info.context or {}).get("base_dir")
    if base_dir is None or value.is_absolute():
        return value
    return (base_dir / value).resolve()


ConfigPath = Annotated[Path, AfterValidator(_resolve_path)]


class _Section(BaseModel):
    # validate_default: defaults go through the same validators, so default paths resolve too.
    model_config = ConfigDict(extra="forbid", validate_default=True)


class LLMSettings(_Section):
    """OpenAI-compatible server (e.g. llama-server), shared by every tool whose backend is `llm`."""

    # 8081, as in voice-agent's llama_server.sh: 8080 is often taken by web UIs.
    base_url: str = "http://127.0.0.1:8081/v1"
    model: str = "local"
    api_key: str = "not-needed"
    temperature: float = 0.0
    # A reply that hits this limit is treated as a failure: small models sometimes loop.
    max_tokens: int = Field(2048, ge=1)
    timeout_s: float = Field(60.0, gt=0)
    # Retries cover connection errors and 5xx (llama-server answers 503 while loading a model).
    max_retries: int = Field(2, ge=0)


class NLLBSettings(_Section):
    """NLLB converted to CTranslate2 (`mcp-asr-mt download nllb`)."""

    hf_model: str = "facebook/nllb-200-distilled-600M"  # converted from this
    model_dir: ConfigPath = Path("../models/nllb-200-distilled-600M-ct2-int8")
    quantization: str = "int8"  # weights stored at conversion
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: str = "int8"  # computation at inference
    beam_size: int = Field(4, ge=1)
    n_threads: int = Field(4, ge=1)


WHISPER_CPP_REPO = "ggerganov/whisper.cpp"


class WhisperModel(_Section):
    """A whisper.cpp ggml file; `download` fetches the file of that name from `hf_repo`."""

    model_path: ConfigPath
    hf_repo: str = WHISPER_CPP_REPO


class WhisperSettings(_Section):
    """whisper.cpp models (`mcp-asr-mt download whisper`)."""

    model_path: ConfigPath = Path("../models/whisper/ggml-large-v3-turbo-q5_0.bin")
    hf_repo: str = WHISPER_CPP_REPO
    # Models for single languages, such as one fine-tuned for Belarusian. The language is known
    # before transcription (given, or detected from the audio), so it picks the model.
    language_models: dict[LanguageCode, WhisperModel] = Field(default_factory=dict)
    use_gpu: bool = True  # needs a CUDA build of pywhispercpp; otherwise warns and uses CPU
    n_threads: int = Field(4, ge=1)

    @property
    def default_model(self) -> WhisperModel:
        return WhisperModel(model_path=self.model_path, hf_repo=self.hf_repo)

    def model_for(self, language: LanguageCode) -> WhisperModel:
        return self.language_models.get(language, self.default_model)

    def all_models(self) -> list[WhisperModel]:
        return [self.default_model, *self.language_models.values()]


class EcapaSettings(_Section):
    """SpeechBrain ECAPA language ID, VoxLingua107 (`mcp-asr-mt download ecapa`)."""

    hf_model: str = "speechbrain/lang-id-voxlingua107-ecapa"
    model_dir: ConfigPath = Path("../models/lid/voxlingua107-ecapa")


class TranslateConfig(_Section):
    backend: Literal["fake", "llm", "nllb"] = "fake"
    # Pass approved glossary terms found in the text to backends that can use them (llm).
    use_glossary: bool = True
    nllb: NLLBSettings = Field(default_factory=dict)


class TranscribeConfig(_Section):
    backend: Literal["fake", "whisper"] = "fake"
    whisper: WhisperSettings = Field(default_factory=dict)


class DetectLanguageConfig(_Section):
    # Text and speech need different models, so each has its own backend.
    text_backend: Literal["fake", "llm"] = "fake"
    audio_backend: Literal["fake", "ecapa"] = "fake"
    # Restricting the candidates is what made Belarusian detectable in voice-agent.
    languages: list[LanguageCode] = Field(
        default_factory=lambda: list(DEFAULT_CANDIDATES), min_length=1
    )
    ecapa: EcapaSettings = Field(default_factory=dict)


class GlossaryConfig(_Section):
    path: ConfigPath = Path("../data/glossary.yaml")


class AudioConfig(_Section):
    max_bytes: int = Field(25 * 1024 * 1024, ge=1)
    # Checked after decoding: a small compressed file can still hold hours of audio.
    max_duration_s: float = Field(600, gt=0)
    # Lets tools read audio files by path. Fine for stdio (the client runs on this machine);
    # turn it off when serving over HTTP, so remote clients can only send audio inline.
    allow_paths: bool = True


LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]


class ServerConfig(_Section):
    name: str = "asr-mt"
    transport: Literal["stdio", "streamable-http"] = "stdio"
    # streamable-http only:
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1, le=65535)
    path: str = "/mcp"
    # DNS rebinding protection: the Host header must match one of these (`:*` = any port).
    # Add the names clients use to reach the server, e.g. a compose service name.
    allowed_hosts: list[str] = Field(default_factory=lambda: list(LOCAL_HOSTS))
    # Browser origins allowed to call the server (requests without Origin are not affected).
    allowed_origins: list[str] = Field(
        default_factory=lambda: [f"http://{host}" for host in LOCAL_HOSTS]
    )


class Config(_Section):
    server: ServerConfig = Field(default_factory=dict)
    llm: LLMSettings = Field(default_factory=dict)
    translate: TranslateConfig = Field(default_factory=dict)
    transcribe: TranscribeConfig = Field(default_factory=dict)
    detect_language: DetectLanguageConfig = Field(default_factory=dict)
    glossary: GlossaryConfig = Field(default_factory=dict)
    audio: AudioConfig = Field(default_factory=dict)


def default_config_path() -> Path:
    return Path(os.environ.get(CONFIG_ENV, DEFAULT_CONFIG))


def load_config(path: str | Path | None = None) -> Config:
    """Read and validate a config file; relative paths resolve against its directory."""
    path = Path(path) if path is not None else default_config_path()
    path = path.expanduser().resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Config.model_validate(data, context={"base_dir": path.parent})
