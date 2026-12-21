"""Speech evaluation: Whisper WER / CER and ECAPA language ID accuracy on FLEURS."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from mcp_asr_mt.audio import AudioClip
from mcp_asr_mt.backends import AudioLanguageDetector, Transcriber
from mcp_asr_mt.evaluation.fleurs import Utterance
from mcp_asr_mt.evaluation.metrics import char_error_rate, word_error_rate
from mcp_asr_mt.languages import LanguageCode


@dataclass
class ASRSegment:
    run: str
    model: str | None
    lang: LanguageCode
    id: int
    reference: str
    hypothesis: str
    latency_s: float
    duration_s: float
    detected: LanguageCode | None = None


async def transcribe_all(
    run: str,
    transcriber: Transcriber,
    detector: AudioLanguageDetector | None,
    candidates: Sequence[LanguageCode],
    data: dict[LanguageCode, list[Utterance]],
    progress: Callable[[str], None] = lambda _: None,
) -> list[ASRSegment]:
    """Transcription gets the true language, so WER measures ASR alone; LID is scored apart."""
    segments = []
    for lang, utterances in data.items():
        for index, utterance in enumerate(utterances, 1):
            clip = AudioClip(utterance.audio)
            await clip.samples()  # decoding is not part of the model latency
            detected = None
            if detector is not None:
                detected = (await detector.detect_audio(clip, candidates)).language
            start = time.perf_counter()
            transcription = await transcriber.transcribe(clip, lang)
            segments.append(
                ASRSegment(
                    run,
                    transcription.model,
                    lang,
                    utterance.id,
                    utterance.text,
                    transcription.text,
                    time.perf_counter() - start,
                    utterance.duration_s,
                    detected,
                )
            )
            if index % 10 == 0:
                progress(f"{run} {lang}: {index}/{len(utterances)}")
    return segments


def save_run(out_dir: Path, run: str, segments: list[ASRSegment]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{run}.jsonl").open("w", encoding="utf-8") as file:
        for segment in segments:
            file.write(json.dumps(asdict(segment), ensure_ascii=False) + "\n")


def summarize(out_dir: Path) -> list[dict]:
    """A row per run, language and model."""
    rows = []
    for path in sorted(out_dir.glob("*.jsonl")):
        segments = [ASRSegment(**json.loads(line)) for line in path.read_text().splitlines()]
        groups = dict.fromkeys((s.lang, s.model) for s in segments)
        for lang, model in groups:
            part = [s for s in segments if (s.lang, s.model) == (lang, model)]
            refs, hyps = [s.reference for s in part], [s.hypothesis for s in part]
            row = {
                "run": path.stem,
                "lang": lang,
                "model": model,
                "n": len(part),
                "WER": word_error_rate(refs, hyps),
                "CER": char_error_rate(refs, hyps),
                "RTF": sum(s.latency_s for s in part) / sum(s.duration_s for s in part),
            }
            if all(s.detected is not None for s in part):
                row["LID_accuracy"] = sum(s.detected == lang for s in part) / len(part)
            rows.append(row)
    return rows
