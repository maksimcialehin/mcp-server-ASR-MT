"""Demo: speech in one language → text → translations, through the MCP tools.

    uv run python examples/demo.py --audio speech.wav --to en pl
    uv run python examples/demo.py --fleurs be --to en pl          # a FLEURS clip from the HF cache
    uv run python examples/demo.py --stdio -c my.yaml --fleurs pl --to en   # server as a subprocess

By default it talks to the server over streamable HTTP (docker compose up). Audio is sent
inline as base64, as any remote client would.
"""

from __future__ import annotations

import argparse
import base64
import sys
import time
from pathlib import Path

import anyio
from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent


def show(title: str, result: CallToolResult, seconds: float) -> dict:
    if result.is_error:
        text = " ".join(c.text for c in result.content if isinstance(c, TextContent))
        sys.exit(f"{title} failed: {text}")
    data = result.structured_content or {}
    print(f"\n{title}  ({seconds:.2f} s)")
    for key, value in data.items():
        print(f"  {key}: {value}")
    return data


async def call(client: Client, title: str, tool: str, arguments: dict) -> dict:
    start = time.perf_counter()
    result = await client.call_tool(tool, arguments)
    return show(title, result, time.perf_counter() - start)


def load_audio(args: argparse.Namespace) -> tuple[bytes, str | None]:
    if args.audio:
        return args.audio.read_bytes(), None
    from mcp_asr_mt.evaluation.fleurs import utterances

    split = "test" if args.fleurs == "be" else "validation"
    clip = utterances(args.fleurs, split, limit=args.index + 1)[args.index]
    return clip.audio, clip.text


async def main(args: argparse.Namespace) -> None:
    audio, reference = load_audio(args)
    audio_base64 = base64.b64encode(audio).decode()
    config = ["-c", str(args.config.resolve())] if args.config else []
    server = (
        StdioServerParameters(command="mcp-asr-mt", args=[*config, "serve"])
        if args.stdio
        else args.url
    )
    async with Client(server, read_timeout_seconds=300) as client:
        where = "stdio" if args.stdio else args.url
        info = client.server_info
        print(f"Connected to {info.name} {info.version} over {where}" if info else where)
        if reference:
            print(f"Reference: {reference}")

        detection = await call(
            client, "detect_language", "detect_language", {"audio_base64": audio_base64}
        )
        transcript = await call(
            client,
            "transcribe",
            "transcribe",
            {"audio_base64": audio_base64, "language": detection["language"]},
        )
        for target in args.to:
            if target == transcript["language"]:
                continue
            await call(
                client,
                f"translate → {target}",
                "translate",
                {
                    "text": transcript["text"],
                    "source_lang": transcript["language"],
                    "target_lang": target,
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--audio", type=Path, help="any audio file ffmpeg reads")
    source.add_argument("--fleurs", choices=["en", "pl", "be"], help="a FLEURS clip (HF cache)")
    parser.add_argument("--index", type=int, default=0, help="which FLEURS clip")
    parser.add_argument("--to", nargs="+", default=["en"], help="target languages")
    parser.add_argument("--url", default="http://127.0.0.1:8765/mcp")
    parser.add_argument("--stdio", action="store_true", help="start the server as a subprocess")
    parser.add_argument("-c", "--config", type=Path, help="server config, with --stdio")
    anyio.run(main, parser.parse_args())
