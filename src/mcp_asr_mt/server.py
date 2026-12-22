"""The MCP layer: tools and resources over whichever backends the config selects."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from importlib.metadata import version
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from mcp_asr_mt.audio import AudioClip, AudioInputError, read_audio
from mcp_asr_mt.backends import BackendError, Backends, build_backends
from mcp_asr_mt.config import Config
from mcp_asr_mt.glossary import Glossary
from mcp_asr_mt.languages import LanguageCode
from mcp_asr_mt.schemas import (
    GlossaryMatches,
    LanguageDetectionResult,
    TranscriptionResult,
    TranslationResult,
)

MAX_TEXT_CHARS = 5000

INSTRUCTIONS = """\
Speech and translation tools, focused on English, Polish and Belarusian \
(Russian, Ukrainian and German are accepted too).
- translate: translate text; omit source_lang to detect it. Approved glossary terms found \
in the text are applied automatically when the backend supports it (see glossary_terms).
- detect_language: language of a text or an audio file.
- transcribe: speech to text.
- glossary_lookup (or the glossary://{term} resource): approved translations of domain terms. \
Check it before translating technical text, and keep the approved terms."""

AudioPath = Annotated[
    str | None, Field(description="Path to an audio file on the server's machine")
]
AudioBase64 = Annotated[str | None, Field(description="Audio file content, base64-encoded")]


@contextmanager
def _as_tool_errors() -> Generator[None]:
    """Expected failures become tool errors the model can read and act on."""
    try:
        yield
    except (BackendError, AudioInputError) as e:
        raise ToolError(str(e)) from e


def create_server(
    config: Config, backends: Backends | None = None, glossary: Glossary | None = None
) -> MCPServer:
    backends = backends or build_backends(config)
    glossary = glossary if glossary is not None else Glossary.load(config.glossary.path)
    candidates = config.detect_language.languages

    def clip(path: str | None, data_base64: str | None) -> AudioClip:
        return AudioClip(read_audio(path, data_base64, config.audio), config.audio.max_duration_s)

    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await backends.aclose()

    server = MCPServer(
        config.server.name,
        title="Speech & translation tools",
        instructions=INSTRUCTIONS,
        version=version("mcp-server-asr-mt"),
        lifespan=lifespan,
    )
    # Every tool only reads; none reaches beyond the configured backends.
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=read_only)
    async def translate(
        text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS)],
        target_lang: Annotated[LanguageCode, Field(description="Language to translate into")],
        source_lang: Annotated[
            LanguageCode | None, Field(description="Language of the text; omit to detect it")
        ] = None,
    ) -> TranslationResult:
        """Translate text between English, Polish, Belarusian, Russian, Ukrainian and German."""
        source_detected = source_lang is None
        with _as_tool_errors():
            if source_lang is None:
                source_lang = (await backends.text_detector.detect_text(text, candidates)).language
            terms = []
            if source_lang == target_lang:
                translated = text
            else:
                if config.translate.use_glossary and backends.translator.uses_glossary:
                    terms = glossary.find_in_text(text, source_lang, target_lang)
                translated = await backends.translator.translate(
                    text, source_lang, target_lang, terms
                )
        return TranslationResult(
            text=translated,
            source_lang=source_lang,
            target_lang=target_lang,
            source_detected=source_detected,
            glossary_terms=[term.source for term in terms],
            backend=backends.translator.name,
        )

    @server.tool(annotations=read_only)
    async def detect_language(
        text: Annotated[str | None, Field(min_length=1, max_length=MAX_TEXT_CHARS)] = None,
        audio_path: AudioPath = None,
        audio_base64: AudioBase64 = None,
    ) -> LanguageDetectionResult:
        """Detect the language of a text or of speech. Pass exactly one input."""
        with _as_tool_errors():
            if text is not None:
                if audio_path is not None or audio_base64 is not None:
                    raise AudioInputError("Pass either text or audio, not both.")
                detector = backends.text_detector
                detection = await detector.detect_text(text, candidates)
            else:
                detector = backends.audio_detector
                detection = await detector.detect_audio(clip(audio_path, audio_base64), candidates)
        return LanguageDetectionResult(
            language=detection.language,
            confidence=detection.confidence,
            candidates=candidates,
            backend=detector.name,
        )

    @server.tool(annotations=read_only)
    async def transcribe(
        audio_path: AudioPath = None,
        audio_base64: AudioBase64 = None,
        language: Annotated[
            LanguageCode | None, Field(description="Spoken language; omit to detect it")
        ] = None,
    ) -> TranscriptionResult:
        """Transcribe speech from an audio file. Pass exactly one of audio_path, audio_base64."""
        with _as_tool_errors():
            audio = clip(audio_path, audio_base64)
            language_detected = language is None
            if language is None:
                detection = await backends.audio_detector.detect_audio(audio, candidates)
                language = detection.language
            transcription = await backends.transcriber.transcribe(audio, language)
        return TranscriptionResult(
            text=transcription.text,
            language=transcription.language,
            language_detected=language_detected,
            backend=backends.transcriber.name,
            model=transcription.model,
        )

    @server.tool(annotations=read_only)
    async def glossary_lookup(
        term: Annotated[str, Field(min_length=1, description="Term in any language")],
        target_lang: Annotated[
            LanguageCode | None, Field(description="Return only translations into this language")
        ] = None,
    ) -> GlossaryMatches:
        """Look up approved translations of a domain term. An empty list means no entry."""
        return GlossaryMatches(query=term, entries=glossary.lookup(term, target_lang))

    @server.resource(
        "glossary://{term}",
        title="Glossary entry",
        description="Approved translations of a domain term, matched in any language",
        mime_type="application/json",
    )
    def glossary_entry(term: str) -> str:
        entries = glossary.lookup(term)
        if not entries:
            raise ResourceNotFoundError(f"No glossary entry for {term!r}.")
        return GlossaryMatches(query=term, entries=entries).model_dump_json()

    @server.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> Response:
        """For container health checks (streamable-http). Does not load any model."""
        return JSONResponse(
            {
                "status": "ok",
                "server": config.server.name,
                "version": version("mcp-server-asr-mt"),
                "backends": {
                    "translate": backends.translator.name,
                    "transcribe": backends.transcriber.name,
                    "detect_language_text": backends.text_detector.name,
                    "detect_language_audio": backends.audio_detector.name,
                },
            }
        )

    return server


def http_options(config: Config) -> dict[str, Any]:
    """Keyword arguments for `MCPServer.run("streamable-http", ...)`."""
    # Audio comes inline as base64 (4/3 of the file size) inside a JSON-RPC request; the SDK's
    # default 4 MiB body limit would reject files well under `audio.max_bytes`.
    max_body = config.audio.max_bytes * 4 // 3 + MAX_TEXT_CHARS * 4 + 64 * 1024
    return {
        "host": config.server.host,
        "port": config.server.port,
        "streamable_http_path": config.server.path,
        "max_request_body_size": max_body,
        "transport_security": TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=config.server.allowed_hosts,
            allowed_origins=config.server.allowed_origins,
        ),
    }
