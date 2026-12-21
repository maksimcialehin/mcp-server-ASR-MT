"""Translation evaluation: run a backend over FLEURS sentences, then score with chrF."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mcp_asr_mt.backends import BackendError, Translator
from mcp_asr_mt.evaluation.metrics import chrf
from mcp_asr_mt.evaluation.resources import gpu_memory_mb, peak_rss_mb, rss_mb
from mcp_asr_mt.languages import LanguageCode

Direction = tuple[LanguageCode, LanguageCode]
Sentences = Sequence[tuple[int, dict[LanguageCode, str]]]


@dataclass
class MTSegment:
    system: str
    id: int
    source_lang: LanguageCode
    target_lang: LanguageCode
    source: str
    reference: str
    hypothesis: str
    latency_s: float
    error: str | None = None

    @property
    def key(self) -> str:
        return f"{self.source_lang}-{self.target_lang}:{self.id}"


async def translate_all(
    translator: Translator,
    system: str,
    sentences: Sentences,
    directions: Sequence[Direction],
    progress: Callable[[str], None] = lambda _: None,
) -> tuple[list[MTSegment], dict]:
    """One sentence per call, in sequence, so latencies are per request with nothing queued."""
    rss_before = rss_mb()
    start = time.perf_counter()
    await translator.translate("Hello.", "en", directions[0][1])  # loads a local model
    load_s = time.perf_counter() - start
    rss_loaded = rss_mb()

    segments = []
    for source_lang, target_lang in directions:
        for index, (sentence_id, texts) in enumerate(sentences, 1):
            start = time.perf_counter()
            error = None
            try:
                hypothesis = await translator.translate(
                    texts[source_lang], source_lang, target_lang
                )
            except BackendError as e:
                hypothesis, error = "", str(e)
            segments.append(
                MTSegment(
                    system,
                    sentence_id,
                    source_lang,
                    target_lang,
                    texts[source_lang],
                    texts[target_lang],
                    hypothesis,
                    time.perf_counter() - start,
                    error,
                )
            )
            if index % 25 == 0:
                progress(f"{system} {source_lang}→{target_lang}: {index}/{len(sentences)}")
    meta = {
        "system": system,
        "load_s": round(load_s, 2),
        "rss_model_mb": round(rss_loaded - rss_before),
        "peak_rss_mb": round(peak_rss_mb()),
        "gpu_mb_self": gpu_memory_mb(),
        "gpu_mb_llama_server": gpu_memory_mb("llama-server"),
    }
    return segments, meta


def save_run(out_dir: Path, system: str, segments: list[MTSegment], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{system}.jsonl").open("w", encoding="utf-8") as file:
        for segment in segments:
            file.write(json.dumps(asdict(segment), ensure_ascii=False) + "\n")
    (out_dir / f"{system}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def load_runs(out_dir: Path) -> dict[str, list[MTSegment]]:
    runs = {}
    for path in sorted(out_dir.glob("*.jsonl")):
        lines = path.read_text(encoding="utf-8").splitlines()
        runs[path.stem] = [MTSegment(**json.loads(line)) for line in lines]
    return runs


def summarize(out_dir: Path) -> list[dict]:
    """A row per system and direction."""
    runs = load_runs(out_dir)
    rows = []
    for system, segments in runs.items():
        directions = dict.fromkeys((s.source_lang, s.target_lang) for s in segments)
        for source_lang, target_lang in directions:
            part = [
                s for s in segments if (s.source_lang, s.target_lang) == (source_lang, target_lang)
            ]
            latencies = sorted(s.latency_s for s in part)
            row = {
                "system": system,
                "direction": f"{source_lang}→{target_lang}",
                "n": len(part),
                "errors": sum(s.error is not None for s in part),
                "chrF": chrf([s.reference for s in part], [s.hypothesis for s in part]),
                "latency_p50_s": latencies[len(latencies) // 2],
                "latency_p95_s": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
            }
            rows.append(row)
    return rows
