"""Running a blocking, in-process model from async tool handlers."""

from __future__ import annotations

from collections.abc import Callable

import anyio
import anyio.to_thread


class LocalModel[M]:
    """Loads a model on first use, then runs its calls one at a time in a worker thread.

    Lazy loading keeps the server quick to start (MCP clients restart it often) and lets it
    serve the other tools when one model's files are missing. One call at a time: whisper.cpp
    contexts are not thread-safe, and on one machine parallel calls only compete for cores.
    """

    def __init__(self, load: Callable[[], M]):
        self._load = load
        self._model: M | None = None
        self._lock = anyio.Lock()

    async def run[R](self, call: Callable[[M], R]) -> R:
        async with self._lock:
            if self._model is None:
                self._model = await anyio.to_thread.run_sync(self._load)
            return await anyio.to_thread.run_sync(call, self._model)

    @property
    def loaded(self) -> bool:
        return self._model is not None
