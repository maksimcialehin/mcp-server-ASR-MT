"""The `llm` backends against a fake OpenAI-compatible server (httpx.MockTransport)."""

import json

import httpx
import pytest
from mcp import Client

from mcp_asr_mt.backends import BackendError, TermHint, build_backends
from mcp_asr_mt.backends.llm import ChatClient, LLMLanguageDetector, LLMTranslator
from mcp_asr_mt.config import LLMSettings
from mcp_asr_mt.server import create_server

pytestmark = pytest.mark.anyio


def reply(content: str | None, finish_reason: str = "stop") -> httpx.Response:
    message = {"role": "assistant", "content": content}
    return httpx.Response(
        200, json={"choices": [{"message": message, "finish_reason": finish_reason}]}
    )


class FakeLLMServer:
    """Answers with the given responses in turn and records every request."""

    def __init__(self, *responses: httpx.Response | Exception):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def payload(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)

    def client(self, **settings) -> ChatClient:
        return ChatClient(
            LLMSettings(**settings), transport=httpx.MockTransport(self), retry_delay_s=0
        )


async def test_translator_request_and_reply():
    server = FakeLLMServer(reply("  Добры дзень!\n"))
    translator = LLMTranslator(server.client(model="gemma", temperature=0.1, max_tokens=100))

    text = await translator.translate(
        "Good afternoon!", "en", "be", [TermHint("speech recognition", "распазнаванне маўлення")]
    )

    assert text == "Добры дзень!"
    request = server.requests[0]
    assert str(request.url) == "http://127.0.0.1:8081/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer not-needed"
    payload = server.payload()
    assert payload["model"] == "gemma"
    assert payload["temperature"] == 0.1
    assert payload["max_tokens"] == 100
    system, user = payload["messages"]
    assert "from English into Belarusian" in system["content"]
    assert "not Russian" in system["content"]
    assert "- speech recognition → распазнаванне маўлення" in system["content"]
    assert user == {
        "role": "user",
        "content": "Translate into Belarusian:\n<text>\nGood afternoon!\n</text>",
    }


async def test_prompt_without_terms_has_no_glossary_section():
    server = FakeLLMServer(reply("Dzień dobry"))

    await LLMTranslator(server.client()).translate("Good morning", "en", "pl")

    system = server.payload()["messages"][0]["content"]
    assert "approved" not in system
    assert "not Russian" not in system


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("<text>\nCześć\n</text>", "Cześć"),  # the model echoed the tags
        ("Użyj tagu <text> w HTML.", "Użyj tagu <text> w HTML."),  # a tag inside the text stays
    ],
)
async def test_echoed_tags_are_stripped(answer, expected):
    server = FakeLLMServer(reply(answer))

    assert await LLMTranslator(server.client()).translate("Hi", "en", "pl") == expected


async def test_tags_around_nothing_are_an_empty_translation():
    server = FakeLLMServer(reply("<text></text>"))

    with pytest.raises(BackendError, match="empty translation"):
        await LLMTranslator(server.client()).translate("Hi", "en", "pl")


async def test_retries_503_while_the_model_loads():
    server = FakeLLMServer(httpx.Response(503, text="Loading model"), reply("Cześć"))

    assert await LLMTranslator(server.client()).translate("Hi", "en", "pl") == "Cześć"
    assert len(server.requests) == 2


async def test_unreachable_server_after_retries():
    server = FakeLLMServer(*[httpx.ConnectError("refused")] * 3)

    with pytest.raises(BackendError, match=r"127\.0\.0\.1:8081/v1 is not reachable.*llama-server"):
        await LLMTranslator(server.client(max_retries=2)).translate("Hi", "en", "pl")
    assert len(server.requests) == 3


async def test_timeout_is_not_retried():
    server = FakeLLMServer(httpx.ReadTimeout("slow"), reply("never sent"))

    with pytest.raises(BackendError, match="did not answer within 5 s"):
        await LLMTranslator(server.client(timeout_s=5)).translate("Hi", "en", "pl")
    assert len(server.requests) == 1


async def test_client_error_is_not_retried():
    server = FakeLLMServer(httpx.Response(400, text="context too long"), reply("never sent"))

    with pytest.raises(BackendError, match="HTTP 400 context too long"):
        await LLMTranslator(server.client()).translate("Hi", "en", "pl")
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "response, message",
    [
        (reply("Cześć cześć cześć", finish_reason="length"), "cut off"),
        (reply("   "), "empty reply"),
        (reply(None), "empty reply"),
        (httpx.Response(200, text="<html>proxy</html>"), "unexpected response"),
        (httpx.Response(200, json={"choices": []}), "unexpected response"),
    ],
)
async def test_bad_replies(response, message):
    server = FakeLLMServer(response)

    with pytest.raises(BackendError, match=message):
        await LLMTranslator(server.client()).translate("Hi", "en", "pl")


@pytest.mark.parametrize(
    "answer, expected",
    [("pl", "pl"), ("PL.", "pl"), ("`be`", "be"), ("The language is be.", "be")],
)
async def test_detector_reads_the_code(answer, expected):
    server = FakeLLMServer(reply(answer, finish_reason="length"))  # length is fine here
    detector = LLMLanguageDetector(server.client())

    detection = await detector.detect_text("Як справы?", ["en", "pl", "be"])

    assert detection == (expected, None)
    system = server.payload()["messages"][0]["content"]
    assert "en (English), pl (Polish), be (Belarusian)" in system
    assert server.payload()["max_tokens"] == 16


async def test_detector_rejects_a_code_outside_the_candidates():
    server = FakeLLMServer(reply("ru"))

    with pytest.raises(BackendError, match="did not answer with a language code"):
        await LLMLanguageDetector(server.client()).detect_text("Привет", ["en", "pl", "be"])


async def test_detector_does_not_take_audio():
    detector = LLMLanguageDetector(FakeLLMServer().client())

    with pytest.raises(BackendError, match="text only"):
        await detector.detect_audio(b"RIFF", ["en"])


async def test_aclose_is_idempotent():
    server = FakeLLMServer(reply("Cześć"))
    client = server.client()
    await LLMTranslator(client).translate("Hi", "en", "pl")

    await client.aclose()
    await client.aclose()


def test_factory_shares_one_client_between_llm_backends(config):
    config.translate.backend = "llm"
    config.detect_language.backend = "llm"

    backends = build_backends(config)

    assert isinstance(backends.translator, LLMTranslator)
    assert isinstance(backends.detector, LLMLanguageDetector)
    assert backends.translator.client is backends.detector.client


async def test_translate_tool_end_to_end_with_llm_backends(config, glossary):
    # Detection first, then the translation with the glossary term in the prompt,
    # then the separate detect_language call.
    server = FakeLLMServer(reply("en"), reply("Распазнаванне маўлення працуе."), reply("en"))
    client = server.client()
    backends = build_backends(config)
    backends.translator = LLMTranslator(client)
    backends.detector = LLMLanguageDetector(client)

    async with Client(create_server(config, backends=backends, glossary=glossary)) as mcp:
        result = await mcp.call_tool(
            "translate", {"text": "Speech recognition works.", "target_lang": "be"}
        )
        detection = await mcp.call_tool("detect_language", {"text": "Hello"})

    assert result.structured_content == {
        "text": "Распазнаванне маўлення працуе.",
        "source_lang": "en",
        "target_lang": "be",
        "source_detected": True,
        "glossary_terms": ["speech recognition"],
        "backend": "llm",
    }
    assert "распазнаванне маўлення" in server.payload(1)["messages"][0]["content"]
    assert detection.structured_content["confidence"] is None
