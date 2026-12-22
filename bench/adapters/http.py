"""The bench participant HTTP contract: `POST /add` and `POST /search`.

Requests for different episodes run concurrently; requests for the same episode
are serialized. Because each episode owns its own usage meter, every response
reports exactly the LLM cost incurred while serving it, even under concurrency.
"""

from __future__ import annotations

import time
from typing import Any

import anyio
import uvicorn
from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool

from .service import INGEST_STAGE, SEARCH_STAGE, MemoryBackend, as_search_result

BLOCKING_REQUESTS = 64


def create_app(*, backend: MemoryBackend) -> FastAPI:
    app = FastAPI(title=f"bench adapter: {backend.name}")

    @app.on_event("startup")
    async def startup() -> None:
        # Both baselines are synchronous, so every request occupies a worker
        # thread for its whole duration -- minutes, for an ingest. anyio's
        # default ceiling of 40 would silently serialize a wide harness run, and
        # blocked threads cost little next to the calls they are waiting on.
        anyio.to_thread.current_default_thread_limiter().total_tokens = (
            BLOCKING_REQUESTS
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "adapter": backend.name}

    @app.get("/progress")
    def progress() -> dict[str, Any]:
        """Advisory: what each episode mid-request is working on right now."""

        return {"episodes": backend.registry.snapshot()}

    @app.post("/add")
    async def add(request: Request) -> dict[str, Any]:
        body = await request.json()
        episode_id = str(body.get("episode_id") or "")
        memories = list(body.get("memories") or [])
        metadata = dict(body.get("metadata") or {})
        slot = backend.registry.slot(episode_id)

        def work() -> dict[str, Any]:
            with slot.lock:
                slot.meter.reset()
                slot.progress.begin(INGEST_STAGE)
                started = time.perf_counter()
                try:
                    detail = backend.ingest(
                        slot=slot, memories=memories, metadata=metadata
                    )
                except Exception as error:
                    config = getattr(backend, "_config", None)
                    if (
                        metadata.get("benchmark") == "controlled-revisit"
                        and config is not None
                    ):
                        from .population_cache import record_failure

                        try:
                            record_failure(
                                config.storage,
                                slot,
                                error,
                                time.perf_counter() - started,
                            )
                        except Exception as ledger_error:
                            print(f"[population-ledger] {ledger_error}", flush=True)
                    raise
                finally:
                    slot.progress.finish()
                return {
                    "ok": True,
                    "episode_id": episode_id,
                    "n_memories": len(memories),
                    **(detail or {}),
                    **_usage(slot, started),
                }

        return await run_in_threadpool(work)

    @app.post("/search")
    async def search(request: Request) -> dict[str, Any]:
        body = await request.json()
        episode_id = str(body.get("episode_id") or "")
        query = str(body.get("query") or "")
        top_k = int(body.get("top_k") or 10)
        slot = backend.registry.slot(episode_id)

        def work() -> dict[str, Any]:
            with slot.lock:
                slot.meter.reset()
                slot.progress.begin(SEARCH_STAGE)
                started = time.perf_counter()
                try:
                    result = as_search_result(
                        backend.retrieve(slot=slot, query=query, top_k=top_k)
                    )
                finally:
                    slot.progress.finish()
                payload = {
                    "memories": result.memories,
                    **result.detail,
                    **_usage(slot, started),
                }
                if result.answer is not None:
                    payload["answer"] = result.answer
                return payload

        return await run_in_threadpool(work)

    @app.on_event("shutdown")
    def shutdown() -> None:
        backend.close()

    return app


def _usage(slot: Any, started: float) -> dict[str, Any]:
    return {
        "usage": {
            **slot.meter.llm_usage(),
            "latency_s": time.perf_counter() - started,
        },
        "embedding_usage": slot.meter.embedding_usage(),
    }


def serve(app: FastAPI, *, host: str, port: int) -> None:
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="warning",
        limit_concurrency=BLOCKING_REQUESTS,
    )
