# mcp-server-ASR-MT

An **MCP server with speech and translation tools**: transcription, spoken and written language
ID, machine translation and a terminology glossary, focused on English, Polish and Belarusian.
The tools sit on swappable backends:

- `fake`: deterministic stubs for tests, CI and wiring up a client without any models;
- `local`: models loaded in the server process (NLLB via CTranslate2, whisper.cpp, ECAPA LID);
- `http`: external services (llama-server now; a FastAPI / Triton model server later).

```
MCP client ──MCP──► mcp-server-ASR-MT
(Claude Desktop,     ├── MCP layer: tools, resources       server.py
 Claude Code, IDE,   └── backends: fake │ local │ http     backends/
 voice-agent)                                   └──► llama-server
```

> Status: **stage 1: MCP layer on `fake` backends.** All tools and the glossary resource work
> end to end over stdio; real models come in stages 2–3.

## Tools and resources

| Name | Input | Output |
|---|---|---|
| `translate` | `text`, `target_lang`, optional `source_lang` (detected if omitted) | text, languages, whether the source was detected |
| `detect_language` | `text`, or audio (`audio_path` / `audio_base64`) | language, confidence, candidate set |
| `transcribe` | audio (`audio_path` / `audio_base64`), optional `language` | text, language |
| `glossary_lookup` | `term` in any language, optional `target_lang` | approved translations |
| `glossary://{term}` *(resource)* | term in any language | the same entries as JSON |

Languages: `en`, `pl`, `be`, plus `ru`, `uk`, `de`. Every tool publishes an input and an output
JSON schema, is marked read-only, and reports expected failures (bad audio, a backend that is
down) as tool errors the model can read, not as crashes.

Audio arrives either as a local path (fine over stdio, where the client runs on the same
machine) or inline as base64. Reading by path is limited to audio file types and a size limit,
and can be turned off with `audio.allow_paths: false` for HTTP serving.

## Quickstart

```bash
uv sync
uv run mcp-asr-mt config      # validate configs/config.yaml and print it with resolved paths
uv run mcp-asr-mt serve       # run over stdio (normally the MCP client starts this)
uv run pytest
```

**Claude Desktop:** add the server from
[`examples/claude_desktop_config.json`](examples/claude_desktop_config.json) to
`claude_desktop_config.json`, with `/path/to/mcp-server-ASR-MT` replaced by this folder.

**Claude Code:**

```bash
claude mcp add asr-mt -- uv run --directory /path/to/mcp-server-ASR-MT mcp-asr-mt serve
```

**MCP Inspector** (browse and call the tools by hand):

```bash
npx @modelcontextprotocol/inspector uv run --directory /path/to/mcp-server-ASR-MT mcp-asr-mt serve
```

## Configuration

[`configs/config.yaml`](configs/config.yaml) is the single source of truth: each tool picks its
backend there (`translate: fake | llm | nllb`, `transcribe: fake | whisper`,
`detect_language: fake | ecapa | llm`). Relative paths resolve against the config file's
directory, so the server works from any working directory. Use `-c` or `MCP_ASR_MT_CONFIG` to
point at another file.

The glossary lives in [`data/glossary.yaml`](data/glossary.yaml); a lookup matches the term or
any of its translations, ignoring case.

## Layout

```
src/mcp_asr_mt/
├── server.py       # MCPServer: tools, glossary resource, error mapping
├── backends/       # interfaces (base.py), fake.py, factory.py
├── schemas.py      # tool results, published as output schemas
├── glossary.py     # YAML glossary with lookup in any language
├── audio.py        # audio input: path or base64, with limits
├── languages.py    # supported languages and their codes per backend
├── config.py
└── cli.py          # `mcp-asr-mt config | serve`
tests/              # in-process MCP client tests + one stdio end-to-end test
```

## Roadmap

- [x] **0. Skeleton:** uv project, config, CLI, ruff + pytest, CI
- [x] **1. MCP layer on `fake` backends:** `translate`, `detect_language`, `transcribe`,
      `glossary_lookup` + `glossary://{term}` resource; stdio end to end
- [ ] **2. `http` backend:** translation through llama-server (OpenAI-compatible API)
- [ ] **3. `local` backends:** NLLB-200-distilled-600M (CTranslate2 int8, CPU), whisper.cpp, ECAPA LID
- [ ] **4. Evaluation:** LLM vs NLLB: chrF / COMET on FLEURS (en / pl / be), latency, memory
- [ ] **5. Packaging:** streamable HTTP, Docker, docker-compose, demo
