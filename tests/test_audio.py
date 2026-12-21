import base64

import pytest

from mcp_asr_mt.audio import AudioInputError, read_audio
from mcp_asr_mt.config import AudioConfig


def test_reads_file_by_path(tmp_path):
    path = tmp_path / "a.flac"
    path.write_bytes(b"fLaC1234")

    assert read_audio(str(path), None, AudioConfig()) == b"fLaC1234"


def test_decodes_base64():
    data = base64.b64encode(b"RIFF").decode()

    assert read_audio(None, data, AudioConfig()) == b"RIFF"


@pytest.mark.parametrize("path, data", [(None, None), ("a.wav", "UklGRg==")])
def test_needs_exactly_one_input(path, data):
    with pytest.raises(AudioInputError, match="exactly one"):
        read_audio(path, data, AudioConfig())


def test_paths_can_be_disabled(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(b"RIFF")

    with pytest.raises(AudioInputError, match="audio_base64"):
        read_audio(str(path), None, AudioConfig(allow_paths=False))


def test_rejects_non_audio_files(tmp_path):
    path = tmp_path / "secrets.env"
    path.write_text("TOKEN=1")

    with pytest.raises(AudioInputError, match="Unsupported audio file type"):
        read_audio(str(path), None, AudioConfig())


def test_rejects_missing_file(tmp_path):
    with pytest.raises(AudioInputError, match="not found"):
        read_audio(str(tmp_path / "a.wav"), None, AudioConfig())


def test_rejects_large_file(tmp_path):
    path = tmp_path / "a.wav"
    path.write_bytes(bytes(11))

    with pytest.raises(AudioInputError, match="larger than"):
        read_audio(str(path), None, AudioConfig(max_bytes=10))


def test_rejects_large_base64_before_decoding():
    with pytest.raises(AudioInputError, match="larger than"):
        read_audio(None, "A" * 100, AudioConfig(max_bytes=10))


@pytest.mark.parametrize("data", ["not base64!", ""])
def test_rejects_bad_or_empty_base64(data):
    with pytest.raises(AudioInputError):
        read_audio(None, data, AudioConfig())
