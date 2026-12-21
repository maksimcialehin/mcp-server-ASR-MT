import pytest

from mcp_asr_mt.backends import build_backends
from mcp_asr_mt.backends.fake import FakeLanguageDetector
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
    detection = await FakeLanguageDetector().detect_text(text, candidates)

    assert detection.language == expected


def test_factory_builds_fake_backends():
    backends = build_backends(Config())

    assert {b.name for b in vars(backends).values()} == {"fake"}


def test_factory_names_unimplemented_backend():
    config = Config.model_validate({"translate": {"backend": "nllb"}})

    with pytest.raises(ValueError, match=r"translate: backend 'nllb' is not implemented yet"):
        build_backends(config)
