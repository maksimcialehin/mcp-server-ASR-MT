# mcp-server-ASR-MT over streamable HTTP, with the local backends (NLLB, whisper.cpp, ECAPA)
# on CPU. Models are not in the image: mount them at /app/models (see docker-compose.yml).

# --- build: the virtualenv, with uv ---
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_HTTP_TIMEOUT=120
WORKDIR /app

# nmt, asr, lid: the local backends. Add "convert" to convert NLLB inside the container.
ARG EXTRAS="nmt asr lid"
# Dependencies first, in their own layer: they change far less often than the code.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project $(printf -- '--extra %s ' $EXTRAS)
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable $(printf -- '--extra %s ' $EXTRAS)

# --- runtime ---
FROM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY configs ./configs
COPY data ./data
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MCP_ASR_MT_CONFIG=/app/configs/docker.yaml \
    HF_HOME=/app/models/.hf-cache
USER app
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4)"]
ENTRYPOINT ["mcp-asr-mt"]
CMD ["serve"]
