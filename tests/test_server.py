import base64

import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError

from mcp_asr_mt.backends import BackendError, build_backends
from mcp_asr_mt.server import create_server

pytestmark = pytest.mark.anyio


@pytest.fixture
async def client(config, glossary):
    async with Client(create_server(config, glossary=glossary)) as client:
        yield client


@pytest.fixture
def wav_file(tmp_path):
    path = tmp_path / "command.wav"
    path.write_bytes(b"RIFF" + bytes(100))
    return path


async def test_lists_tools_with_schemas(client):
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}

    assert set(tools) == {"translate", "detect_language", "transcribe", "glossary_lookup"}
    translate = tools["translate"]
    assert translate.input_schema["required"] == ["text", "target_lang"]
    assert "source_detected" in translate.output_schema["properties"]
    assert all(tool.annotations.read_only_hint for tool in tools.values())


async def test_translate_with_given_source(client):
    result = await client.call_tool(
        "translate", {"text": "Hello", "source_lang": "en", "target_lang": "be"}
    )

    assert not result.is_error
    assert result.structured_content == {
        "text": "[en→be] Hello",
        "source_lang": "en",
        "target_lang": "be",
        "source_detected": False,
        "backend": "fake",
    }


async def test_translate_detects_source(client):
    result = await client.call_tool(
        "translate", {"text": "Dzień dobry, jak się masz?", "target_lang": "en"}
    )

    assert result.structured_content["source_lang"] == "pl"
    assert result.structured_content["source_detected"] is True


async def test_translate_same_language_returns_text(client):
    result = await client.call_tool(
        "translate", {"text": "Hello", "source_lang": "en", "target_lang": "en"}
    )

    assert result.structured_content["text"] == "Hello"


@pytest.mark.parametrize(
    "arguments",
    [
        {"text": "Hello", "target_lang": "fr"},  # unsupported language
        {"text": "", "target_lang": "pl"},
        {"text": "x" * 5001, "target_lang": "pl"},
        {"target_lang": "pl"},
    ],
)
async def test_translate_rejects_bad_arguments(client, arguments):
    result = await client.call_tool("translate", arguments)

    assert result.is_error


async def test_backend_error_reaches_the_model(config, glossary):
    class DownTranslator:
        name = "down"

        async def translate(self, text, source_lang, target_lang):
            raise BackendError("Translation server is not reachable; try again later.")

    backends = build_backends(config)
    backends.translator = DownTranslator()

    async with Client(create_server(config, backends=backends, glossary=glossary)) as client:
        result = await client.call_tool(
            "translate", {"text": "Hello", "source_lang": "en", "target_lang": "pl"}
        )

    assert result.is_error
    assert "not reachable" in result.content[0].text


async def test_detect_language_of_text(client):
    result = await client.call_tool("detect_language", {"text": "Як справы? Усё добра."})

    assert result.structured_content["language"] == "be"
    assert result.structured_content["candidates"] == ["en", "pl", "be"]


async def test_detect_language_of_audio(client, wav_file):
    result = await client.call_tool("detect_language", {"audio_path": str(wav_file)})

    assert not result.is_error
    assert result.structured_content["language"] == "en"


async def test_detect_language_rejects_text_and_audio_together(client, wav_file):
    result = await client.call_tool(
        "detect_language", {"text": "Hello", "audio_path": str(wav_file)}
    )

    assert result.is_error
    assert "not both" in result.content[0].text


async def test_transcribe_from_path(client, wav_file):
    result = await client.call_tool("transcribe", {"audio_path": str(wav_file), "language": "pl"})

    assert result.structured_content == {
        "text": "fake transcript of 104 bytes",
        "language": "pl",
        "language_detected": False,
        "backend": "fake",
    }


async def test_transcribe_from_base64_detects_language(client):
    audio = base64.b64encode(b"RIFF" + bytes(10)).decode()

    result = await client.call_tool("transcribe", {"audio_base64": audio})

    assert result.structured_content["text"] == "fake transcript of 14 bytes"
    assert result.structured_content["language_detected"] is True


async def test_transcribe_reports_bad_audio_to_the_model(client, tmp_path):
    result = await client.call_tool("transcribe", {"audio_path": str(tmp_path / "missing.wav")})

    assert result.is_error
    assert "not found" in result.content[0].text


async def test_glossary_lookup_tool(client):
    result = await client.call_tool(
        "glossary_lookup", {"term": "Rozpoznawanie mowy", "target_lang": "be"}
    )

    [entry] = result.structured_content["entries"]
    assert entry["term"] == "speech recognition"
    assert entry["translations"] == {"be": ["распазнаванне маўлення"]}


async def test_glossary_lookup_without_match_is_empty_not_error(client):
    result = await client.call_tool("glossary_lookup", {"term": "transformer"})

    assert not result.is_error
    assert result.structured_content["entries"] == []


async def test_glossary_resource(client):
    templates = (await client.list_resource_templates()).resource_templates
    assert [t.uri_template for t in templates] == ["glossary://{term}"]

    result = await client.read_resource("glossary://speech recognition")

    assert '"pl":["rozpoznawanie mowy"]' in result.contents[0].text


async def test_glossary_resource_not_found(client):
    with pytest.raises(MCPError, match="No glossary entry"):
        await client.read_resource("glossary://transformer")
