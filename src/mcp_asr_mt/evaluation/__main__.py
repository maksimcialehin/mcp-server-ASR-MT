"""CLI: `python -m mcp_asr_mt.evaluation {mt,asr,report}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast, get_args

import anyio

from mcp_asr_mt.backends import build_backends
from mcp_asr_mt.config import Config, load_config
from mcp_asr_mt.evaluation import asr, fleurs, mt
from mcp_asr_mt.languages import LanguageCode

LANGUAGES = get_args(LanguageCode)
DEFAULT_DIRECTIONS = ["en-pl", "pl-en", "en-be", "be-en", "pl-be", "be-pl"]
# What the HF cache held when this was written; any FLEURS split works with --download.
DEFAULT_ASR_SPLITS = {"en": "validation", "pl": "validation", "be": "test"}


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def parse_direction(value: str) -> mt.Direction:
    source, _, target = value.partition("-")
    if source not in LANGUAGES or target not in LANGUAGES or source == target:
        raise argparse.ArgumentTypeError(f"expected <src>-<tgt> with codes {LANGUAGES}")
    return cast(LanguageCode, source), cast(LanguageCode, target)


async def run_mt(config: Config, args: argparse.Namespace) -> None:
    directions: list[mt.Direction] = args.directions
    langs = list(dict.fromkeys(lang for pair in directions for lang in pair))
    sentences = fleurs.aligned_sentences(langs, args.split, args.download)[: args.limit]
    name = args.name or args.system
    log(f"{len(sentences)} sentences × {len(directions)} directions, run {name}")
    config.translate.backend = args.system
    backends = build_backends(config)
    try:
        segments, meta = await mt.translate_all(
            backends.translator, name, sentences, directions, log
        )
    finally:
        await backends.aclose()
    meta |= {"backend": args.system, "split": args.split, "sentences": len(sentences)}
    if args.system == "nllb":
        nllb = config.translate.nllb
        meta |= {"device": nllb.device, "compute_type": nllb.compute_type, "beam": nllb.beam_size}
    else:
        meta |= {"llm_model": config.llm.model}
    mt.save_run(args.out, name, segments, meta)
    log(f"saved {args.out / name}.jsonl; {meta}")


async def run_asr(config: Config, args: argparse.Namespace) -> None:
    whisper = config.transcribe.whisper
    if args.whisper_model:
        whisper.model_path = args.whisper_model.resolve()
        whisper.language_models = {}
    config.transcribe.backend = "whisper"
    config.detect_language.audio_backend = "ecapa" if args.lid else "fake"
    backends = build_backends(config)
    data = {
        lang: fleurs.utterances(lang, args.splits.get(lang, "test"), args.limit, args.download)
        for lang in args.languages
    }
    segments = await asr.transcribe_all(
        args.name,
        backends.transcriber,
        backends.audio_detector if args.lid else None,
        config.detect_language.languages,
        data,
        log,
    )
    asr.save_run(args.out, args.name, segments)
    log(f"saved {args.out / args.name}.jsonl")


def markdown_table(rows: list[dict]) -> str:
    if not rows:
        return "(no results)"
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}"
        return "" if value is None else str(value)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row.get(c)) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mcp_asr_mt.evaluation")
    parser.add_argument("-c", "--config", type=Path, default=None)
    parser.add_argument("--download", action="store_true", help="fetch missing FLEURS files")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("mt", help="translate FLEURS sentences with one backend")
    p.add_argument("--system", choices=["nllb", "llm"], required=True)
    p.add_argument(
        "--directions",
        nargs="+",
        type=parse_direction,
        default=[parse_direction(d) for d in DEFAULT_DIRECTIONS],
    )
    p.add_argument("--name", default=None, help="run name (default: the system)")
    p.add_argument("--split", default="validation")
    p.add_argument("--limit", type=int, default=None, help="sentences per direction")
    p.add_argument("--out", type=Path, default=Path("results/mt"))

    p = commands.add_parser("asr", help="Whisper WER and ECAPA LID on FLEURS")
    p.add_argument("--languages", nargs="+", choices=LANGUAGES, default=["en", "pl", "be"])
    p.add_argument(
        "--splits",
        nargs="*",
        default=[f"{k}={v}" for k, v in DEFAULT_ASR_SPLITS.items()],
        help="lang=split pairs",
    )
    p.add_argument("--limit", type=int, default=100, help="utterances per language")
    p.add_argument(
        "--whisper-model", type=Path, default=None, help="one ggml model for every language"
    )
    p.add_argument("--name", default="whisper", help="run name (results file)")
    p.add_argument("--no-lid", dest="lid", action="store_false")
    p.add_argument("--out", type=Path, default=Path("results/asr"))

    p = commands.add_parser("report", help="markdown tables of the saved results")
    p.add_argument("--mt", type=Path, default=Path("results/mt"))
    p.add_argument("--asr", type=Path, default=Path("results/asr"))

    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "mt":
        anyio.run(run_mt, config, args)
    elif args.command == "asr":
        args.splits = dict(pair.split("=", 1) for pair in args.splits)
        anyio.run(run_asr, config, args)
    else:
        print("## Translation\n\n" + markdown_table(mt.summarize(args.mt)) + "\n")
        print("## Speech\n\n" + markdown_table(asr.summarize(args.asr)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
