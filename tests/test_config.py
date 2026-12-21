from pathlib import Path

import pytest
from pydantic import ValidationError

from mcp_asr_mt.cli import main
from mcp_asr_mt.config import CONFIG_ENV, load_config

REPO_CONFIG = Path(__file__).parent.parent / "configs" / "config.yaml"


def test_repo_config_loads_with_fake_backends():
    config = load_config(REPO_CONFIG)
    assert config.translate.backend == "fake"
    assert config.transcribe.backend == "fake"
    assert config.detect_language.text_backend == "fake"
    assert config.detect_language.audio_backend == "fake"
    assert config.detect_language.languages == ["en", "pl", "be"]


def test_relative_paths_resolve_against_config_dir(tmp_path):
    config_file = tmp_path / "configs" / "config.yaml"
    config_file.parent.mkdir()
    config_file.write_text("glossary:\n  path: ../data/glossary.yaml\n")

    config = load_config(config_file)

    assert config.glossary.path == tmp_path / "data" / "glossary.yaml"


def test_default_paths_resolve_too(tmp_path):
    config_file = tmp_path / "configs" / "config.yaml"
    config_file.parent.mkdir()
    config_file.write_text("")

    config = load_config(config_file)

    assert config.glossary.path == tmp_path / "data" / "glossary.yaml"
    assert config.translate.nllb.model_dir.is_relative_to(tmp_path / "models")
    assert config.transcribe.whisper.model_path.is_relative_to(tmp_path / "models")


def test_absolute_paths_are_kept(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("glossary:\n  path: /opt/glossary.yaml\n")

    assert load_config(config_file).glossary.path == Path("/opt/glossary.yaml")


@pytest.mark.parametrize(
    "text",
    [
        "translate:\n  backend: google\n",  # unknown backend
        "translate:\n  bakend: llm\n",  # typo in a key
        "detect_language:\n  languages: []\n",  # no candidates
        "server:\n  port: 0\n",
    ],
)
def test_invalid_config_is_rejected(tmp_path, text):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(text)

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_config_path_from_env(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text("translate:\n  backend: llm\n")
    monkeypatch.setenv(CONFIG_ENV, str(config_file))

    assert load_config().translate.backend == "llm"


def test_cli_config_prints_resolved_config(tmp_path, capsys):
    config_file = tmp_path / "configs" / "config.yaml"
    config_file.parent.mkdir()
    config_file.write_text("translate:\n  backend: nllb\n")

    assert main(["-c", str(config_file), "config"]) == 0

    out = capsys.readouterr().out
    assert "backend: nllb" in out
    assert str(tmp_path / "data" / "glossary.yaml") in out
