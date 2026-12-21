"""Build the backends a config asks for."""

from __future__ import annotations

from dataclasses import dataclass

from mcp_asr_mt.backends.base import LanguageDetector, Transcriber, Translator
from mcp_asr_mt.backends.fake import FakeLanguageDetector, FakeTranscriber, FakeTranslator
from mcp_asr_mt.config import Config


@dataclass
class Backends:
    translator: Translator
    transcriber: Transcriber
    detector: LanguageDetector


def build_backends(config: Config) -> Backends:
    return Backends(
        translator=_build("translate", config.translate.backend, {"fake": FakeTranslator}),
        transcriber=_build("transcribe", config.transcribe.backend, {"fake": FakeTranscriber}),
        detector=_build(
            "detect_language", config.detect_language.backend, {"fake": FakeLanguageDetector}
        ),
    )


def _build(tool: str, backend: str, registry: dict) -> object:
    if backend not in registry:
        raise ValueError(
            f"{tool}: backend {backend!r} is not implemented yet; available: {sorted(registry)}"
        )
    return registry[backend]()
