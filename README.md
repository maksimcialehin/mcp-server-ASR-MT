# mcp-server-ASR-MT

An **MCP server with speech and translation tools** — transcription, spoken / written language ID
and machine translation for English, Polish and Belarusian — behind swappable backends:

- `fake` — deterministic stubs for tests and CI;
- `local` — models loaded in the server process (NLLB via CTranslate2, whisper.cpp, ECAPA LID);
- `http` — external services (llama-server now; a FastAPI / Triton model server later).

```
MCP client ──MCP──► mcp-server-ASR-MT
(Claude Desktop,     ├── MCP layer: tools / resources
 IDE, voice-agent)   └── backends: fake │ local (NLLB, whisper.cpp, LID) │ http ──► llama-server
```

> Status: **stage 0 — project skeleton.** Config loading, CLI, tests and CI are in place;
> the MCP tools come next.

## Quickstart

```bash
uv sync
uv run mcp-asr-mt config      # validate configs/config.yaml and print it with resolved paths
uv run pytest
```

The config file is the single source of truth: each tool picks its backend there. Relative
paths in it resolve against the config file's directory. Use `-c` or `MCP_ASR_MT_CONFIG` to
point at another file.

## Roadmap

- [x] **0. Skeleton:** uv project, config, CLI, ruff + pytest, CI
- [ ] **1. MCP layer on `fake` backends:** `translate`, `detect_language`, `transcribe`,
      `glossary_lookup` + `glossary://{term}` resource; works in Claude Desktop
- [ ] **2. `http` backend:** translation through llama-server (OpenAI-compatible API)
- [ ] **3. `local` backends:** NLLB-200-distilled-600M (CTranslate2 int8, CPU), whisper.cpp, ECAPA LID
- [ ] **4. Evaluation:** LLM vs NLLB — chrF / COMET on FLEURS (en / pl / be), latency, memory
- [ ] **5. Packaging:** stdio + streamable HTTP, Docker, docker-compose, demo
