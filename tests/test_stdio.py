"""End to end over stdio: the server runs as a subprocess, as an MCP client starts it."""

import sys

import pytest
from mcp import Client, StdioServerParameters

from tests.conftest import REPO_CONFIG

pytestmark = pytest.mark.anyio


async def test_serve_over_stdio(tmp_path):
    # A different working directory checks that config paths do not depend on it.
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_asr_mt.cli", "-c", str(REPO_CONFIG), "serve"],
        cwd=tmp_path,
    )
    async with Client(params) as client:
        tools = {tool.name for tool in (await client.list_tools()).tools}
        result = await client.call_tool("glossary_lookup", {"term": "machine translation"})

    assert "translate" in tools
    assert result.structured_content["entries"][0]["translations"]["be"] == ["машынны пераклад"]
