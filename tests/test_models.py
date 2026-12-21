"""Real local models. Each test is skipped unless its model is on disk (`mcp-asr-mt download`).

Point at models elsewhere with MCP_ASR_MT_TEST_CONFIG=path/to/config.yaml.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from mcp_asr_mt.audio import SAMPLE_RATE, AudioClip
from mcp_asr_mt.backends.ecapa import CHECKPOINT, EcapaLanguageDetector
from mcp_asr_mt.backends.nllb import SPM_FILE, NLLBTranslator
from mcp_asr_mt.backends.whisper import WhisperTranscriber
from mcp_asr_mt.config import load_config
from tests.conftest import REPO_CONFIG

pytestmark = pytest.mark.anyio

CONFIG = load_config(Path(os.environ.get("MCP_ASR_MT_TEST_CONFIG", REPO_CONFIG)))
NLLB = CONFIG.translate.nllb
WHISPER = CONFIG.transcribe.whisper
ECAPA = CONFIG.detect_language.ecapa

needs_nllb = pytest.mark.skipif(
    not (NLLB.model_dir / "model.bin").is_file(), reason=f"no NLLB model in {NLLB.model_dir}"
)
needs_whisper = pytest.mark.skipif(
    not WHISPER.model_path.is_file(), reason=f"no Whisper model at {WHISPER.model_path}"
)
needs_ecapa = pytest.mark.skipif(
    not (ECAPA.model_dir / CHECKPOINT).exists(), reason=f"no ECAPA model in {ECAPA.model_dir}"
)


def silence_clip(seconds: float) -> AudioClip:
    clip = AudioClip(b"")
    clip._samples = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)  # no ffmpeg needed
    return clip


@needs_nllb
@pytest.mark.parametrize(
    "text, source, target, expected",
    [
        ("Good morning!", "en", "pl", "dzień dobry"),
        ("The capital of Poland is Warsaw.", "en", "be", "варшава"),
        ("Dziękuję bardzo.", "pl", "en", "thank you"),
    ],
)
async def test_nllb_translates(text, source, target, expected):
    translation = await NLLBTranslator(NLLB).translate(text, source, target)

    assert expected in translation.lower()


@needs_nllb
async def test_nllb_keeps_paragraphs():
    text = "Hello. How are you?\n\nSee you tomorrow."

    translation = await NLLBTranslator(NLLB).translate(text, "en", "pl")

    assert translation.count("\n") == 2
    assert translation.split("\n")[1] == ""


@needs_nllb
def test_nllb_tokens_match_transformers_tokenizer():
    transformers = pytest.importorskip("transformers")
    sentencepiece = pytest.importorskip("sentencepiece")
    try:
        reference = transformers.AutoTokenizer.from_pretrained(
            NLLB.hf_model, src_lang="pol_Latn", local_files_only=True
        )
    except OSError:
        pytest.skip(f"{NLLB.hf_model} tokenizer is not in the HF cache")
    assert reference is not None
    spm = sentencepiece.SentencePieceProcessor(model_file=str(NLLB.model_dir / SPM_FILE))
    text = "Zażółć gęślą jaźń, proszę."

    ours = ["pol_Latn", *spm.encode(text, out_type=str), "</s>"]

    assert ours == reference.convert_ids_to_tokens(reference(text).input_ids)


@needs_whisper
async def test_whisper_on_silence_returns_text_without_failing():
    transcription = await WhisperTranscriber(WHISPER).transcribe(silence_clip(0.3), "en")

    assert isinstance(transcription.text, str)
    assert transcription.language == "en"


@needs_ecapa
async def test_ecapa_picks_from_candidates():
    detection = await EcapaLanguageDetector(ECAPA).detect_audio(silence_clip(2), ["pl", "be"])

    assert detection.language in ("pl", "be")
    assert detection.confidence is not None and 0.5 <= detection.confidence <= 1.0


@needs_ecapa
@needs_whisper
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
async def test_fleurs_clip_end_to_end():
    """One Polish FLEURS clip, if FLEURS is in the HF cache: ECAPA → Whisper."""
    hf_hub = pytest.importorskip("huggingface_hub")
    pyarrow = pytest.importorskip("pyarrow.parquet")
    try:
        path = hf_hub.hf_hub_download(
            "google/fleurs",
            "parquet-data/pl_pl/validation-00000-of-00001.parquet",
            repo_type="dataset",
            local_files_only=True,
        )
    except Exception:
        pytest.skip("FLEURS pl_pl is not in the HF cache")
    row = pyarrow.read_table(path).slice(0, 1).to_pylist()[0]
    clip = AudioClip(row["audio"]["bytes"])

    detection = await EcapaLanguageDetector(ECAPA).detect_audio(clip, ["en", "pl", "be"])
    transcription = await WhisperTranscriber(WHISPER).transcribe(clip, detection.language)

    assert detection.language == "pl"
    reference = set(row["transcription"].lower().split())
    hypothesis = set(transcription.text.lower().replace(",", "").replace(".", "").split())
    assert len(reference & hypothesis) / len(reference) > 0.5
