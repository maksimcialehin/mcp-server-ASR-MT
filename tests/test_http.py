"""End to end over streamable HTTP: the server runs as a subprocess, as in a container."""

import base64
import socket
import subprocess
import sys
import time

import httpx
import pytest
import yaml
from mcp import Client

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.anyio


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def http_server(tmp_path_factory):
    port = free_port()
    config = tmp_path_factory.mktemp("http") / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "server": {"transport": "streamable-http", "port": port},
                "glossary": {"path": str(REPO_ROOT / "data" / "glossary.yaml")},
                "audio": {"allow_paths": False, "max_bytes": 8 * 1024 * 1024},
            }
        )
    )
    process = subprocess.Popen(
        [sys.executable, "-m", "mcp_asr_mt.cli", "-c", str(config), "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if httpx.get(f"{base}/health").status_code == 200:
                    break
            except httpx.ConnectError:
                pass
            if process.poll() is not None:
                pytest.fail(process.stderr.read().decode() if process.stderr else "exited")
            time.sleep(0.1)
        yield base
    finally:
        process.terminate()
        process.wait(timeout=10)


def test_health_lists_backends(http_server):
    body = httpx.get(f"{http_server}/health").json()

    assert body["status"] == "ok"
    assert body["backends"]["translate"] == "fake"


async def test_tools_over_http(http_server):
    async with Client(f"{http_server}/mcp") as client:
        translated = await client.call_tool(
            "translate", {"text": "Dzień dobry", "target_lang": "en"}
        )
        refused = await client.call_tool("transcribe", {"audio_path": "/etc/hostname"})

    assert translated.structured_content["source_lang"] == "pl"
    assert refused.is_error  # reading by path is off for HTTP


async def test_audio_larger_than_the_sdk_default_body_limit(http_server):
    # 5 MB of audio is ~6.7 MB of base64: over the SDK's 4 MiB default, under our limit.
    audio = base64.b64encode(b"RIFF" + bytes(5_000_000)).decode()

    async with Client(f"{http_server}/mcp") as client:
        result = await client.call_tool("transcribe", {"audio_base64": audio, "language": "pl"})

    assert result.structured_content["text"] == "fake transcript of 5000004 bytes"


def test_foreign_host_header_is_rejected(http_server):
    response = httpx.post(
        f"{http_server}/mcp",
        headers={"Host": "attacker.example", "Content-Type": "application/json"},
        content=b"{}",
    )

    assert response.status_code in (403, 421)
