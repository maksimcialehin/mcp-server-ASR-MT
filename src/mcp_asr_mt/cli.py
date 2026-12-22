"""Command line entry point: `mcp-asr-mt`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from mcp_asr_mt.config import CONFIG_ENV, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mcp-asr-mt", description="MCP server with ASR, language ID and MT tools."
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help=f"config file (default: ${CONFIG_ENV} or configs/config.yaml)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("config", help="validate the config and print it with resolved paths")
    commands.add_parser("serve", help="run the MCP server on the transport set in the config")
    download = commands.add_parser(
        "download", help="fetch / convert the models local backends need (paths from the config)"
    )
    download.add_argument(
        "models",
        nargs="*",
        choices=["whisper", "ecapa", "nllb"],
        help="default: the models the config's backends use",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.command == "config":
        dumped = config.model_dump(mode="json")
        print(yaml.safe_dump(dumped, sort_keys=False, allow_unicode=True), end="")
    elif args.command == "serve":
        # Imported here so `config` stays fast and works without the server's dependencies.
        from mcp_asr_mt.server import create_server, http_options

        # httpx logs every LLM request at INFO; keep the client's server log readable.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        server = create_server(config)
        if config.server.transport == "stdio":
            # stdout is the protocol channel from here on: nothing else may print to it.
            server.run("stdio")
        else:
            if config.audio.allow_paths:
                logging.getLogger(__name__).warning(
                    "audio.allow_paths is on over HTTP: clients can make the server read any "
                    "audio file it can access. Turn it off unless the clients are trusted."
                )
            server.run("streamable-http", **http_options(config))
    elif args.command == "download":
        from mcp_asr_mt.download import DownloadError, download, models_in_use

        names = args.models or models_in_use(config)
        if not names:
            parser.exit(message="The config uses no local backends; name the models to download.\n")
        try:
            download(config, names)
        except DownloadError as e:
            parser.exit(1, f"error: {e}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
