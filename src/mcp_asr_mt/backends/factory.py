"""Build the backends a config asks for."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from mcp_asr_mt.backends.base import (
    AudioLanguageDetector,
    TextLanguageDetector,
    Transcriber,
    Translator,
)
from mcp_asr_mt.backends.ecapa import EcapaLanguageDetector
from mcp_asr_mt.backends.fake import (
    FakeAudioLanguageDetector,
    FakeTextLanguageDetector,
    FakeTranscriber,
    FakeTranslator,
)
from mcp_asr_mt.backends.llm import ChatClient, LLMLanguageDetector, LLMTranslator
from mcp_asr_mt.backends.nllb import NLLBTranslator
from mcp_asr_mt.backends.whisper import WhisperTranscriber
from mcp_asr_mt.config import Config


@dataclass
class Backends:
    translator: Translator
    transcriber: Transcriber
    text_detector: TextLanguageDetector
    audio_detector: AudioLanguageDetector

    async def aclose(self) -> None:
        """Release connections. Safe to call twice."""
        for backend in vars(self).values():
            close = getattr(backend, "aclose", None)
            if close is not None:
                await close()


def build_backends(config: Config) -> Backends:
    """Cheap: local models load on their first call, not here."""
    chat: ChatClient | None = None

    def llm_client() -> ChatClient:
        # One connection pool for every `llm` backend.
        nonlocal chat
        if chat is None:
            chat = ChatClient(config.llm)
        return chat

    detect = config.detect_language
    translators: dict[str, Callable[[], Translator]] = {
        "fake": FakeTranslator,
        "llm": lambda: LLMTranslator(llm_client()),
        "nllb": lambda: NLLBTranslator(config.translate.nllb),
    }
    transcribers: dict[str, Callable[[], Transcriber]] = {
        "fake": FakeTranscriber,
        "whisper": lambda: WhisperTranscriber(config.transcribe.whisper),
    }
    text_detectors: dict[str, Callable[[], TextLanguageDetector]] = {
        "fake": FakeTextLanguageDetector,
        "llm": lambda: LLMLanguageDetector(llm_client()),
    }
    audio_detectors: dict[str, Callable[[], AudioLanguageDetector]] = {
        "fake": FakeAudioLanguageDetector,
        "ecapa": lambda: EcapaLanguageDetector(detect.ecapa),
    }
    return Backends(
        translator=_pick("translate", config.translate.backend, translators),
        transcriber=_pick("transcribe", config.transcribe.backend, transcribers),
        text_detector=_pick("detect_language (text)", detect.text_backend, text_detectors),
        audio_detector=_pick("detect_language (audio)", detect.audio_backend, audio_detectors),
    )


def _pick[T](tool: str, backend: str, registry: Mapping[str, Callable[[], T]]) -> T:
    if backend not in registry:
        raise ValueError(f"{tool}: unknown backend {backend!r}; available: {sorted(registry)}")
    return registry[backend]()
