from pathlib import Path

import pytest

from mcp_asr_mt.config import Config, load_config
from mcp_asr_mt.glossary import Glossary
from mcp_asr_mt.schemas import GlossaryEntry

REPO_ROOT = Path(__file__).parent.parent
REPO_CONFIG = REPO_ROOT / "configs" / "config.yaml"


@pytest.fixture
def anyio_backend() -> str:
    # anyio's plugin, not pytest-asyncio: it keeps an async fixture and its test in one task,
    # which the MCP client's cancel scopes require.
    return "asyncio"


@pytest.fixture
def config() -> Config:
    """The repository's own config: fake backends everywhere."""
    return load_config(REPO_CONFIG)


@pytest.fixture
def glossary() -> Glossary:
    return Glossary(
        [
            GlossaryEntry(
                term="speech recognition",
                lang="en",
                translations={"pl": ["rozpoznawanie mowy"], "be": ["распазнаванне маўлення"]},
            ),
            GlossaryEntry(
                term="dataset",
                lang="en",
                translations={"ru": ["набор данных", "датасет"]},
                note="prefer the first form",
            ),
        ]
    )
