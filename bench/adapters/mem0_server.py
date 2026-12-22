"""Bench participant adapter for mem0 (upstream mem0ai/mem0).

Runs mem0's own pipeline: `add()` performs LLM fact extraction plus an
ADD/UPDATE decision against existing memories, and `search()` is dense + BM25
retrieval with no LLM. Both the extraction LLM and the embedder are pointed at
the shared bench endpoints, and every call is metered so ingest cost shows up in
the harness report.

A corpus is ingested one `add()` at a time, in order, because that ADD/UPDATE
decision is what gives mem0 its handling of corrections and stale facts. The
harness runs whole episodes side by side instead; each episode has its own store.

Run from the MemSeeker repo root with mem0's own virtualenv:

    baselines/mem0/.venv/bin/python -m bench.adapters.mem0_server --port 8801
"""

from __future__ import annotations

import os
import shutil
import time
import json
import hashlib
from pathlib import Path
from typing import Any

os.environ.setdefault("MEM0_TELEMETRY", "False")

from .http import create_app, serve
from . import population_cache
from .runtime import (
    AdapterConfig,
    EmbeddingEndpoint,
    MeteredEmbeddings,
    meter_chat_completions,
    resolve_config,
)
from .service import (
    ConcurrencyGate,
    EpisodeRegistry,
    EpisodeSlot,
    UsageMeter,
    base_parser,
    batch_documents,
    memory_documents,
    safe_name,
)

DEFAULT_STORAGE = Path("cache/bench-adapters/mem0")


class Mem0Embedder:
    """mem0's embedder interface over the shared local bge-m3 endpoint."""

    def __init__(self, embeddings: MeteredEmbeddings) -> None:
        self._embeddings = embeddings

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        return self._embeddings.embed_text(text)

    def embed_batch(
        self, texts: list[str], memory_action: str | None = None
    ) -> list[list[float]]:
        return self._embeddings.embed_texts(list(texts))


class Mem0Backend:
    name = "mem0"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        add_batch_size: int,
        add_batch_chars: int,
        chunk_chars: int,
        threshold: float,
    ) -> None:
        self._config = config
        self._add_batch_size = add_batch_size
        self._add_batch_chars = add_batch_chars
        self._chunk_chars = chunk_chars
        self._threshold = threshold
        self._embeddings = EmbeddingEndpoint(config)
        self._llm_gate = ConcurrencyGate(config.llm_concurrency)
        self.registry = EpisodeRegistry(
            self._build_memory, maxsize=config.episode_cache, closer=self._close_memory,
        )

    def _episode_root(self, episode_id: str) -> Path:
        return self._config.storage / safe_name(episode_id)

    def _build_memory(self, episode_id: str, meter: UsageMeter) -> Any:
        from mem0 import Memory

        root = self._episode_root(episode_id)
        root.mkdir(parents=True, exist_ok=True)
        memory = Memory.from_config(
            {
                "version": "v1.1",
                "llm": {
                    "provider": "openai",
                    "config": {
                        "model": self._config.llm_model,
                        "openai_base_url": self._config.llm_base_url,
                        "api_key": self._config.llm_api_key,
                        "temperature": 0.0,
                        "max_tokens": self._config.max_output_tokens,
                    },
                },
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": self._config.embedding_model,
                        "openai_base_url": self._config.embedding_base_urls[0],
                        "api_key": self._config.embedding_api_key,
                        "embedding_dims": self._config.embedding_dims,
                    },
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "bench_memories",
                        "path": str(root / "qdrant"),
                        "embedding_model_dims": self._config.embedding_dims,
                        "on_disk": True,
                    },
                },
                "history_db_path": str(root / "history.db"),
            }
        )
        memory.embedding_model = Mem0Embedder(
            MeteredEmbeddings(self._embeddings, meter)
        )
        meter_chat_completions(memory.llm.client, meter=meter, gate=self._llm_gate, routing_context={"system": "mem0", "episode_id": episode_id})

        def trace_response(llm, response, request):
            traces = self._config.storage / "_extraction_traces"
            traces.mkdir(exist_ok=True)
            choice = response.choices[0]
            record = {
                "episode_id": episode_id,
                "time": time.time(),
                "request_sha256": hashlib.sha256(
                    json.dumps(request, sort_keys=True, default=str).encode()
                ).hexdigest(),
                "finish_reason": choice.finish_reason,
                "content": choice.message.content,
                "usage": response.usage.model_dump() if response.usage else {},
            }
            with (traces / f"{safe_name(episode_id)}.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        memory.llm.config.response_callback = trace_response
        original_generate = memory.llm.generate_response

        def checked_generate(**request):
            def validate(response):
                from mem0.memory.utils import extract_json, remove_code_blocks

                text = remove_code_blocks(response)
                try:
                    value = json.loads(text, strict=False)
                except json.JSONDecodeError:
                    value = json.loads(extract_json(text), strict=False)
                if not isinstance(value, dict) or not isinstance(
                    value.get("memory"), list
                ):
                    raise ValueError("Mem0 returned an invalid extraction schema")

            if (request.get("response_format") or {}).get("type") == "json_object":
                return population_cache.validated_response(
                    lambda: original_generate(**request), validate
                )
            return original_generate(**request)

        # Upstream otherwise catches parse failures and silently stores no facts.
        memory.llm.generate_response = checked_generate
        return memory

    @staticmethod
    def _close_memory(memory: Any) -> None:
        for holder, attribute in (
            (getattr(memory, "vector_store", None), "client"),
            (memory, "db"),
        ):
            target = getattr(holder, attribute, None) if holder is not None else None
            close = getattr(target, "close", None)
            if callable(close):
                close()

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        # A repeated /add (a resumed run) must not stack a second copy of the
        # corpus, and it must report the full ingest cost again.
        self.registry.drop(slot)
        root = self._episode_root(slot.episode_id)
        digest = population_cache.fingerprint(
            memories,
            self._config,
            {
                "adapter": "mem0-v1",
                "batch_size": self._add_batch_size,
                "batch_chars": self._add_batch_chars,
                "chunk_chars": self._chunk_chars,
            },
        )
        cached = population_cache.load(root, digest, slot.meter)
        if cached is not None and (root / "qdrant").is_dir():
            self.registry.store(slot)
            return cached
        slot.meter.reset()
        started = time.perf_counter()
        if root.exists():
            shutil.rmtree(root)
        memory = self.registry.store(slot)
        user_id = safe_name(slot.episode_id)
        benchmark = str(metadata.get("benchmark") or "")
        grouped = batch_documents(
            memory_documents(memories, max_chars=self._chunk_chars),
            max_items=self._add_batch_size,
            max_chars=self._add_batch_chars,
        )

        # One batch at a time, in corpus order. mem0 decides ADD vs UPDATE by
        # searching what is already stored, so a later batch that corrects or
        # contradicts an earlier one only resolves if the earlier one has landed;
        # concurrent add() calls would leave both facts in the store as new.
        slot.progress.expect(len(grouped), unit="block")
        n_created = 0
        for batch in grouped:
            result = memory.add(
                [
                    {"role": document["role"], "content": document["content"]}
                    for document in batch
                ],
                user_id=user_id,
                metadata={"benchmark": benchmark},
                infer=True,
            )
            n_created += len(result.get("results") or [])
            slot.progress.advance()
        return population_cache.save(
            root,
            digest,
            slot.meter,
            {"n_add_calls": len(grouped), "n_facts": n_created},
            time.perf_counter() - started,
        )

    def retrieve(
        self, *, slot: EpisodeSlot, query: str, top_k: int
    ) -> list[dict[str, Any]]:
        memory = self.registry.store(slot)
        result = memory.search(
            query,
            filters={"user_id": safe_name(slot.episode_id)},
            top_k=top_k,
            threshold=self._threshold,
        )
        return [
            {
                "id": str(item.get("id") or ""),
                "text": str(item.get("memory") or ""),
                "score": item.get("score"),
                "created_at": item.get("created_at") or "",
            }
            for item in result.get("results") or []
        ]

    def close(self) -> None:
        self.registry.close()


def main() -> None:
    parser = base_parser("bench participant adapter for mem0")
    parser.add_argument(
        "--add-batch-size", type=int, default=24, help="memories per mem0 add() call",
    )
    parser.add_argument(
        "--add-batch-chars",
        type=int,
        default=6000,
        help="character budget per mem0 add() call",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=6000,
        help="split any single memory longer than this before ingesting",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.1, help="mem0 search score threshold",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = Mem0Backend(
        config,
        add_batch_size=args.add_batch_size,
        add_batch_chars=args.add_batch_chars,
        chunk_chars=args.chunk_chars,
        threshold=args.threshold,
    )
    print(
        f"mem0 adapter: llm={config.llm_model} base={config.llm_base_url} "
        f"embedding={config.embedding_model} bases={','.join(config.embedding_base_urls)} "
        f"llm_concurrency={config.llm_concurrency} "
        f"embedding_concurrency={config.embedding_concurrency} "
        f"episode_cache={config.episode_cache} "
        f"storage={config.storage}"
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
