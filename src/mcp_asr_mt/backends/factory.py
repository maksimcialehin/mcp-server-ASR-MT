"""Build the backends a config asks for."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from mcp_asr_mt.backends.base import LanguageDetector, Transcriber, Translator
from mcp_asr_mt.backends.fake import FakeLanguageDetector, FakeTranscriber, FakeTranslator
from mcp_asr_mt.backends.llm import ChatClient, LLMLanguageDetector, LLMTranslator
from mcp_asr_mt.config import Config


@dataclass
class Backends:
    translator: Translator
    transcriber: Transcriber
    detector: LanguageDetector

    async def aclose(self) -> None:
        """Release connections and models. Safe to call twice."""
        for backend in (self.translator, self.transcriber, self.detector):
            close = getattr(backend, "aclose", None)
            if close is not None:
                await close()


def build_backends(config: Config) -> Backends:
    chat: ChatClient | None = None

    def llm_client() -> ChatClient:
        # One connection pool for every `llm` backend.
        nonlocal chat
        if chat is None:
            chat = ChatClient(config.llm)
        return chat

    translators: dict[str, Callable[[], Translator]] = {
        "fake": FakeTranslator,
        "llm": lambda: LLMTranslator(llm_client()),
    }
    transcribers: dict[str, Callable[[], Transcriber]] = {"fake": FakeTranscriber}
    detectors: dict[str, Callable[[], LanguageDetector]] = {
        "fake": FakeLanguageDetector,
        "llm": lambda: LLMLanguageDetector(llm_client()),
    }
    return Backends(
        translator=_pick("translate", config.translate.backend, translators),
        transcriber=_pick("transcribe", config.transcribe.backend, transcribers),
        detector=_pick("detect_language", config.detect_language.backend, detectors),
    )


def _pick[T](tool: str, backend: str, registry: Mapping[str, Callable[[], T]]) -> T:
    if backend not in registry:
        raise ValueError(
            f"{tool}: backend {backend!r} is not implemented yet; available: {sorted(registry)}"
        )
    return registry[backend]()
