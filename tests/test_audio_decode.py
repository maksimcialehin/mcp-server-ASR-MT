import io
import shutil
import wave

import numpy as np
import pytest

from mcp_asr_mt import audio as audio_module
from mcp_asr_mt.audio import SAMPLE_RATE, AudioClip, AudioInputError, decode_audio

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg"),
]


def wav_bytes(seconds: float, rate: int = 44_100, channels: int = 2) -> bytes:
    """A 440 Hz tone, at a sample rate and channel count the decoder has to convert."""
    t = np.arange(int(seconds * rate)) / rate
    tone = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    frames = np.repeat(tone[:, None], channels, axis=1).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(frames)
    return buffer.getvalue()


def test_decodes_to_16k_mono_float32():
    samples = decode_audio(wav_bytes(0.5))

    assert samples.dtype == np.float32
    assert abs(len(samples) - SAMPLE_RATE // 2) <= 32
    assert 0.4 < np.abs(samples).max() <= 1.0
    assert samples.flags.writeable


@pytest.mark.parametrize("data", [b"not audio at all", b"RIFF" + bytes(100)])
def test_undecodable_data_is_an_input_error(data):
    with pytest.raises(AudioInputError, match="Could not decode"):
        decode_audio(data)


async def test_clip_decodes_once(monkeypatch):
    calls = []
    real = audio_module.decode_audio

    def counting(data):
        calls.append(len(data))
        return real(data)

    monkeypatch.setattr(audio_module, "decode_audio", counting)
    clip = AudioClip(wav_bytes(0.2))

    first, second = await clip.samples(), await clip.samples()

    assert first is second
    assert len(calls) == 1


async def test_clip_rejects_long_audio():
    clip = AudioClip(wav_bytes(1.0, rate=16_000, channels=1), max_duration_s=0.5)

    with pytest.raises(AudioInputError, match=r"longer than 0\.5 s"):
        await clip.samples()
