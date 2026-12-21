import pytest

from mcp_asr_mt.backends import build_backends
from mcp_asr_mt.backends.ecapa import EcapaLanguageDetector
from mcp_asr_mt.backends.fake import FakeTextLanguageDetector
from mcp_asr_mt.backends.nllb import NLLBTranslator
from mcp_asr_mt.backends.whisper import WhisperTranscriber
from mcp_asr_mt.config import Config

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "text, candidates, expected",
    [
        ("Hello, how are you?", ["en", "pl", "be"], "en"),
        ("Dzień dobry", ["en", "pl", "be"], "pl"),
        ("Як справы? Усё добра.", ["en", "pl", "be"], "be"),
        ("Як справи? Все добре, дякую. Їжак", ["en", "uk", "be"], "uk"),
        ("Привет, как дела?", ["en", "pl", "ru"], "ru"),
        ("Привет, как дела?", ["en", "pl"], "en"),  # no Cyrillic candidate: first one
    ],
)
async def test_fake_detector(text, candidates, expected):
    detection = await FakeTextLanguageDetector().detect_text(text, candidates)

    assert detection.language == expected


def test_factory_builds_fake_backends():
    backends = build_backends(Config())

    assert {b.name for b in vars(backends).values()} == {"fake"}


def test_factory_builds_local_backends_without_loading_models(tmp_path):
    # Model paths that do not exist: building must not touch them.
    config = Config.model_validate(
        {
            "translate": {"backend": "nllb", "nllb": {"model_dir": str(tmp_path / "x")}},
            "transcribe": {"backend": "whisper"},
            "detect_language": {"audio_backend": "ecapa"},
        }
    )

    backends = build_backends(config)

    assert isinstance(backends.translator, NLLBTranslator)
    assert isinstance(backends.transcriber, WhisperTranscriber)
    assert isinstance(backends.audio_detector, EcapaLanguageDetector)
