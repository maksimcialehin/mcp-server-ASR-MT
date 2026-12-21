"""Local backends without their models: loading, errors and the glue around the model calls."""

import anyio
import huggingface_hub
import numpy as np
import pytest
from huggingface_hub.errors import EntryNotFoundError
from mcp import Client
from mcp.types import TextContent

from mcp_asr_mt.audio import AudioClip
from mcp_asr_mt.backends import BackendError, build_backends
from mcp_asr_mt.backends import whisper as whisper_backend
from mcp_asr_mt.backends.ecapa import EcapaLanguageDetector, pick_language
from mcp_asr_mt.backends.local import LocalModel
from mcp_asr_mt.backends.nllb import (
    NLLBTranslator,
    _Model,
    join_sentences,
    split_sentences,
    translate_batch,
)
from mcp_asr_mt.backends.whisper import MIN_SAMPLES, WhisperTranscriber, pad, transcribe_samples
from mcp_asr_mt.config import Config, EcapaSettings, NLLBSettings, WhisperSettings
from mcp_asr_mt.download import DownloadError, download_whisper
from mcp_asr_mt.server import create_server

pytestmark = pytest.mark.anyio


async def test_local_model_loads_lazily_and_once():
    loads = []

    def load():
        loads.append(1)
        return "model"

    model = LocalModel(load)
    assert not model.loaded and loads == []

    results = [await model.run(lambda m, i=i: f"{m}:{i}") for i in range(3)]

    assert results == ["model:0", "model:1", "model:2"]
    assert loads == [1]


async def test_local_model_runs_one_call_at_a_time():
    active, peak = 0, 0

    def call(_model):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        anyio.from_thread.run(anyio.sleep, 0.01)
        active -= 1

    model = LocalModel(lambda: None)
    async with anyio.create_task_group() as tg:
        for _ in range(4):
            tg.start_soon(model.run, call)

    assert peak == 1


async def test_failed_load_is_retried_on_the_next_call():
    attempts = []

    def load():
        attempts.append(1)
        if len(attempts) == 1:
            raise BackendError("not yet")
        return "model"

    model = LocalModel(load)
    with pytest.raises(BackendError):
        await model.run(lambda m: m)

    assert await model.run(lambda m: m) == "model"


@pytest.mark.parametrize(
    "backend, call, hint",
    [
        (
            NLLBTranslator(NLLBSettings(model_dir="/nonexistent")),
            lambda b: b.translate("Hi", "en", "pl"),
            "download nllb",
        ),
        (
            WhisperTranscriber(WhisperSettings(model_path="/nonexistent/ggml.bin")),
            lambda b: b.transcribe(samples_clip(1.0), "en"),
            "download whisper",
        ),
        (
            EcapaLanguageDetector(EcapaSettings(model_dir="/nonexistent")),
            lambda b: b._model.run(lambda m: m),
            "download ecapa",
        ),
    ],
)
async def test_missing_model_files_point_to_download(backend, call, hint):
    with pytest.raises(BackendError, match=hint):
        await call(backend)


async def test_missing_model_is_a_tool_error_and_other_tools_keep_working(glossary):
    config = Config.model_validate(
        {"translate": {"backend": "nllb", "nllb": {"model_dir": "/nonexistent"}}}
    )
    server = create_server(config, backends=build_backends(config), glossary=glossary)

    async with Client(server) as client:
        failed = await client.call_tool(
            "translate", {"text": "Hi", "source_lang": "en", "target_lang": "pl"}
        )
        working = await client.call_tool("detect_language", {"text": "Dzień dobry"})

    assert failed.is_error
    assert isinstance(failed.content[0], TextContent)
    assert "download nllb" in failed.content[0].text
    assert not working.is_error


def test_sentences_round_trip_keeps_lines_and_paragraphs():
    text = "First sentence. Second one!\n\nNew paragraph? Yes."

    lines = split_sentences(text)

    assert lines == [["First sentence.", "Second one!"], [], ["New paragraph?", "Yes."]]
    assert join_sentences(lines) == text


class FakeSpm:
    def encode(self, text, out_type):
        return [f"▁{word}" for word in text.split()]

    def decode(self, pieces):
        return " ".join(piece.lstrip("▁") for piece in pieces)


class FakeCT2:
    def __init__(self):
        self.calls = []

    def translate_batch(self, tokens, **options):
        self.calls.append((tokens, options))

        class Result:
            def __init__(self, hypothesis):
                self.hypotheses = [hypothesis]

        prefix = options["target_prefix"][0]
        return [Result([*prefix, *[t.upper() for t in source[1:-1]]]) for source in tokens]


def test_translate_batch_token_format():
    ct2 = FakeCT2()

    out = translate_batch(_Model(ct2, FakeSpm()), ["Hi there", "Bye"], "eng_Latn", "pol_Latn", 2)

    assert out == ["HI THERE", "BYE"]
    [(tokens, options)] = ct2.calls
    # NllbTokenizer format: language code first, </s> last; the target code as a prefix.
    assert tokens == [["eng_Latn", "▁Hi", "▁there", "</s>"], ["eng_Latn", "▁Bye", "</s>"]]
    assert options["target_prefix"] == [["pol_Latn"], ["pol_Latn"]]
    assert options["beam_size"] == 2


def test_translate_batch_of_nothing():
    assert translate_batch(_Model(FakeCT2(), FakeSpm()), [], "eng_Latn", "pol_Latn", 4) == []


def samples_clip(seconds: float) -> AudioClip:
    clip = AudioClip(b"")
    clip._samples = np.zeros(int(seconds * 16_000), dtype=np.float32)
    return clip


async def test_whisper_picks_the_model_by_language(monkeypatch, tmp_path):
    settings = WhisperSettings.model_validate(
        {
            "model_path": str(tmp_path / "ggml-turbo.bin"),
            "language_models": {"be": {"model_path": str(tmp_path / "ggml-small-be.bin")}},
        }
    )
    transcriber = WhisperTranscriber(settings)
    loaded = []

    def fake_load(path):
        loaded.append(path.name)
        return path.name

    monkeypatch.setattr(transcriber, "_load", fake_load)
    monkeypatch.setattr(
        whisper_backend,
        "transcribe_samples",
        lambda model, samples, language: f"{model}/{language}",
    )

    results = [
        await transcriber.transcribe(samples_clip(1.0), language) for language in ("be", "pl", "be")
    ]

    assert [r.text for r in results] == [
        "ggml-small-be.bin/be",
        "ggml-turbo.bin/pl",
        "ggml-small-be.bin/be",
    ]
    assert [r.model for r in results] == [
        "ggml-small-be.bin",
        "ggml-turbo.bin",
        "ggml-small-be.bin",
    ]
    assert loaded == ["ggml-small-be.bin", "ggml-turbo.bin"]  # each loaded once


def test_download_whisper_fetches_every_model(monkeypatch, tmp_path):
    settings = WhisperSettings.model_validate(
        {
            "model_path": str(tmp_path / "ggml-turbo.bin"),
            "language_models": {
                "be": {"model_path": str(tmp_path / "be" / "ggml-be.bin"), "hf_repo": "me/be"}
            },
        }
    )
    calls = []
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda repo, name, local_dir: calls.append((repo, name))
    )

    download_whisper(settings)

    assert calls == [("ggerganov/whisper.cpp", "ggml-turbo.bin"), ("me/be", "ggml-be.bin")]


def test_download_whisper_explains_a_missing_upload(monkeypatch, tmp_path):
    settings = WhisperSettings.model_validate(
        {"model_path": str(tmp_path / "ggml.bin"), "hf_repo": "me/not-uploaded"}
    )

    def missing(repo, name, local_dir):
        raise EntryNotFoundError("404")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing)

    with pytest.raises(DownloadError, match="not in the Hugging Face repo me/not-uploaded"):
        download_whisper(settings)


def test_short_audio_is_padded_for_whisper():
    assert len(pad(np.zeros(100, dtype=np.float32))) == MIN_SAMPLES
    long = np.zeros(MIN_SAMPLES + 5, dtype=np.float32)
    assert pad(long) is long


def test_whisper_segments_are_joined():
    class FakeWhisper:
        def transcribe(self, samples, language):
            class Segment:
                def __init__(self, text):
                    self.text = text

            return [Segment(" Dzień dobry. "), Segment(" Jak się masz?")]

    text = transcribe_samples(FakeWhisper(), np.zeros(10, dtype=np.float32), "pl")

    assert text == "Dzień dobry. Jak się masz?"


def test_pick_language_restricts_and_renormalizes():
    probs = {"ru": 0.55, "be": 0.30, "pl": 0.05, "en": 0.05}

    language, confidence = pick_language(probs, ["en", "pl", "be"])

    assert language == "be"
    assert confidence == pytest.approx(0.30 / 0.40)


def test_pick_language_without_any_probability_mass():
    assert pick_language({"fr": 1.0}, ["en", "pl"]) == ("en", 0.0)
