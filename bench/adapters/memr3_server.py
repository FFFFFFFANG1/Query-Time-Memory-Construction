"""Bench participant adapter for the original MemR3 LangGraph agent.

`/add` chunk-embeds an episode the way MemR3 RAG does. `/search` runs
`MemR3RAGManager`'s compiled retrieve–reflect–answer graph and returns the
agent's own final answer so the harness does not re-answer.

Embeddings go through the shared bench bge-m3 endpoint so cost is comparable;
the controller, prompts, and masked retriever are the upstream objects.
The shared evaluation default is 30 iterations (upstream examples used 5).

Run from the MemSeeker repo root with MemR3's venv:

    baselines/memr3/.venv/bin/python -m bench.adapters.memr3_server --port 8803
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .http import create_app, serve
from .runtime import (
    AdapterConfig,
    EmbeddingEndpoint,
    MeteredEmbeddings,
    ThreadBoundMeter,
    meter_chat_completions,
    resolve_config,
)
from .service import (
    ConcurrencyGate,
    EpisodeRegistry,
    EpisodeSlot,
    SearchResult,
    UsageMeter,
    base_parser,
    memory_role,
    safe_name,
)
from .trajectory import ActionLog

DEFAULT_STORAGE = Path("cache/bench-adapters/memr3")
DEFAULT_MAX_ITERATIONS = 30
DEFAULT_CHUNK_SIZE = 256
DEFAULT_CANDIDATE_K = 20
DEFAULT_TOP_K = 5
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"
MEMR3_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "memr3"


def _ensure_memr3_path() -> Path:
    root = MEMR3_ROOT.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def memories_to_chat_history(memories: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert bench records into MemR3's `{timestamp, speaker, text}` turns."""

    history: list[dict[str, str]] = []
    for record in memories:
        text = str(record.get("text") or "").strip()
        if not text:
            continue
        history.append(
            {
                "timestamp": str(record.get("created_at") or "").strip() or "unknown",
                "speaker": memory_role(record),
                "text": text,
            }
        )
    return history


@dataclass
class MemR3Store:
    chunks: list[str] = field(default_factory=list)
    embeddings: list[list[float]] = field(default_factory=list)


class MemR3Backend:
    name = "memr3"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        max_iterations: int,
        chunk_size: int,
        candidate_k: int,
        top_k: int,
        rerank_model: str | None,
    ) -> None:
        self._config = config
        self._max_iterations = max(1, int(max_iterations))
        self._default_top_k = max(1, int(top_k))
        self._embeddings = EmbeddingEndpoint(config)
        self._thread_meter = ThreadBoundMeter()
        self._turn = threading.local()
        self._llm_gate = ConcurrencyGate(config.llm_concurrency)
        self._manager = self._build_manager(
            chunk_size=chunk_size, candidate_k=candidate_k, rerank_model=rerank_model,
        )
        self.registry = EpisodeRegistry(
            self._build_store, maxsize=config.episode_cache,
        )

    def _build_manager(
        self, *, chunk_size: int, candidate_k: int, rerank_model: str | None,
    ) -> Any:
        _ensure_memr3_path()
        from src.memr3_rag import MemR3RAGManager

        os.environ["MODEL"] = self._config.llm_model
        os.environ["OPENAI_API_KEY"] = self._config.llm_api_key
        os.environ["OPENAI_BASE_URL"] = self._config.llm_base_url
        os.environ["EMBEDDING_MODEL"] = self._config.embedding_model
        os.environ["EMBEDDING_API_KEY"] = self._config.embedding_api_key
        os.environ["EMBEDDING_BASE_URLS"] = ",".join(self._config.embedding_base_urls)
        os.environ.setdefault("MEMR3_LLM_TIMEOUT", "600")

        # Attach MiniLM after construct: upstream hard-codes device="cuda",
        # which fails when this venv's torch is newer than the host driver.
        manager = MemR3RAGManager(
            data_path=str(self._config.storage / "_unused.json"),
            chunk_size=chunk_size,
            top_k=self._default_top_k,
            max_iterations=self._max_iterations,
            candidate_k=candidate_k,
            rerank_model="",
        )
        self._rerank_device = self._attach_reranker(manager, rerank_model)
        self._bind_shared_embeddings(manager)
        self._bind_request_top_k(manager)
        meter_chat_completions(
            manager.client,
            meter=self._thread_meter,
            gate=self._llm_gate,
            max_output_tokens=self._config.max_output_tokens,
        )
        inner = manager.client.chat.completions.create

        def create_and_count(**request: Any) -> Any:
            response = inner(**request)
            progress = getattr(self._turn, "progress", None)
            if progress is not None and getattr(self._turn, "count_llm", False):
                progress.advance()
            return response

        manager.client.chat.completions.create = create_and_count

        def record_action(event: dict[str, Any]) -> None:
            action_log = getattr(self._turn, "action_log", None)
            if action_log is not None:
                action_log.record(event)

        manager.action_callback = record_action
        return manager

    def _bind_shared_embeddings(self, manager: Any) -> None:
        """Point MemR3's MaskedRetriever at the metered bench embedding pool."""

        retriever = manager.retriever
        endpoint = self._embeddings
        meter = self._thread_meter

        def embed_batch(texts: list[str]) -> list[list[float]]:
            return MeteredEmbeddings(endpoint, meter).embed_texts(list(texts))

        retriever.embed_batch = embed_batch
        retriever.embed = lambda text: embed_batch([text])[0]

    @staticmethod
    def _attach_reranker(manager: Any, rerank_model: str | None) -> str:
        """Load MiniLM on CUDA when this venv can see the driver, else CPU."""

        if not rerank_model:
            manager.retriever.cross_encoder = None
            manager.retriever.rerank_model = None
            return "off"
        import torch
        from sentence_transformers import CrossEncoder

        if torch.cuda.is_available():
            device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda"
        else:
            device = "cpu"
        manager.retriever.cross_encoder = CrossEncoder(rerank_model, device=device)
        manager.retriever.rerank_model = rerank_model
        print(
            f"[Retriever] Using cross-encoder rerank model: {rerank_model} ({device})"
        )
        return device

    @staticmethod
    def _bind_request_top_k(manager: Any) -> None:
        """Honor per-search top_k without racing `manager.top_k` across episodes."""

        def retrieve(state: dict[str, Any]) -> None:
            query = state["question"]
            if state.get("retrieval_query"):
                query = f"{query}. {state['retrieval_query']}"
            chunks = state.get("chunks", [])
            embeddings = state.get("embeddings", [])
            top_k = int(state.get("request_top_k") or manager.top_k)
            start = time.time()
            retrieved = manager.retriever.retrieve(
                query, chunks, embeddings, state.get("masked_indices", []), top_k,
            )
            duration = time.time() - start
            if not retrieved:
                manager._record_action_event(
                    state,
                    {
                        "event": "retrieval_result",
                        "iteration": state.get("iteration_count", 0),
                        "query": query,
                        "results": [],
                    },
                )
                print("[Retrieval] No chunks retrieved.")
                state.setdefault("routing_trace", []).append(
                    "Retrieve node found no new chunks; reflecting."
                )
                return
            state.setdefault("raw_snippets", [])
            state.setdefault("masked_indices", [])
            state.setdefault("retrieval_history", [])
            manager._record_action_event(
                state,
                {
                    "event": "retrieval_result",
                    "iteration": state.get("iteration_count", 0),
                    "query": query,
                    "results": [
                        {"chunk_id": int(idx), "score": float(score), "content": chunk,}
                        for idx, chunk, score in retrieved
                    ],
                },
            )
            for idx, chunk, score in retrieved:
                snippet = chunk.replace("\n", " ").strip()
                if len(snippet) > 200:
                    snippet = f"{snippet[:200]}..."
                state["raw_snippets"].append(chunk)
                state["masked_indices"].append(idx)
                state["retrieval_history"].append(
                    f"chunk_{idx} (score={score:.4f}) :: {snippet}"
                )
            state.setdefault("search_times", []).append(round(duration, 3))

        manager._retrieve = retrieve

    def _episode_root(self, episode_id: str) -> Path:
        return self._config.storage / safe_name(episode_id)

    def _build_store(self, episode_id: str, meter: UsageMeter) -> MemR3Store:
        del meter
        root = self._episode_root(episode_id)
        chunks_path = root / "chunks.json"
        embeddings_path = root / "embeddings.npy"
        if chunks_path.exists() and embeddings_path.exists():
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            embeddings = np.load(embeddings_path).tolist()
            return MemR3Store(chunks=list(chunks), embeddings=list(embeddings))
        return MemR3Store()

    def _save_store(self, episode_id: str, store: MemR3Store) -> None:
        root = self._episode_root(episode_id)
        root.mkdir(parents=True, exist_ok=True)
        (root / "chunks.json").write_text(
            json.dumps(store.chunks, ensure_ascii=False), encoding="utf-8"
        )
        np.save(root / "embeddings.npy", np.array(store.embeddings, dtype=np.float32))
        (root / "embedding-model.json").write_text(
            json.dumps(
                {
                    "model": self._config.embedding_model,
                    "dimension": self._config.embedding_dims,
                }
            )
        )

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        del metadata
        self._thread_meter.attach(slot.meter)
        self._turn.progress = None
        self._turn.count_llm = False
        self.registry.drop(slot)
        root = self._episode_root(slot.episode_id)
        history = memories_to_chat_history(memories)
        chunks = self._manager._chunk_chat_history(history)
        chunks_path = root / "chunks.json"
        embeddings_path = root / "embeddings.npy"
        if chunks_path.is_file() and embeddings_path.is_file():
            try:
                cached_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                cached_embeddings = np.load(embeddings_path, mmap_mode="r")
                cache_matches = (
                    cached_chunks == chunks
                    and cached_embeddings.ndim == 2
                    and cached_embeddings.shape[0] == len(chunks)
                    and cached_embeddings.shape[1] == self._config.embedding_dims
                    and json.loads((root / "embedding-model.json").read_text()).get(
                        "model"
                    )
                    == self._config.embedding_model
                )
            except (OSError, ValueError, json.JSONDecodeError):
                cache_matches = False
            if cache_matches:
                self.registry.store(slot)
                slot.progress.expect(max(1, len(chunks)), unit="chunk")
                slot.progress.advance(max(1, len(chunks)))
                return {
                    "n_chunks": len(chunks),
                    "n_memories": len(memories),
                    "reused": True,
                }
        if root.exists():
            shutil.rmtree(root)
        store = self.registry.store(slot)
        slot.progress.expect(max(1, len(chunks)), unit="chunk")
        embeddings: list[list[float]] = []
        batch = max(1, EmbeddingEndpoint.MAX_BATCH)
        for start in range(0, len(chunks), batch):
            embeddings.extend(
                self._manager.retriever.embed_batch(chunks[start : start + batch])
            )
            slot.progress.advance(min(batch, len(chunks) - start))
        store.chunks = chunks
        store.embeddings = embeddings
        self._save_store(slot.episode_id, store)
        return {"n_chunks": len(chunks), "n_memories": len(memories)}

    def retrieve(self, *, slot: EpisodeSlot, query: str, top_k: int) -> SearchResult:
        self._thread_meter.attach(slot.meter)
        self._turn.progress = slot.progress
        self._turn.count_llm = True
        action_log = ActionLog(
            self._config.storage / "_action_logs" / safe_name(slot.episode_id),
            agent=self.name,
            query=query,
        )
        self._turn.action_log = action_log
        try:
            store = self.registry.store(slot)
            slot.progress.expect(self._max_iterations, unit="iter")
            state = self._manager._base_initial_state(query, slot.episode_id)
            state.update(
                self._manager._build_initial_state(
                    query, (store.chunks, store.embeddings)
                )
            )
            state["request_top_k"] = max(1, int(top_k) or self._default_top_k)
            final = self._manager._invoke_workflow(state)
            answer = str(final.get("answer") or "").strip()
            action_log.record(
                {
                    "event": "stop",
                    "status": "answered" if answer else "empty_answer",
                    "iterations": int(final.get("iteration_count") or 0),
                }
            )
        except Exception as exc:
            action_log.record(
                {
                    "event": "stop",
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            raise
        finally:
            self._turn.count_llm = False
            self._turn.progress = None
            self._turn.action_log = None
            action_log.close()
        evidence = self._manager._normalize_evidence(final.get("evidence"))
        memories = [
            {"id": f"e{index}", "text": item} for index, item in enumerate(evidence)
        ]
        return SearchResult(
            memories=memories,
            answer=answer or "[NO_ANSWER]",
            detail={
                "participant_finish_reason": "terminate" if answer else "empty_answer",
                "n_loops": int(final.get("iteration_count") or 0),
                "trajectory_path": str(action_log.path),
            },
        )

    def close(self) -> None:
        self.registry.close()


def main() -> None:
    parser = base_parser("bench participant adapter for MemR3")
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help="MemR3 generation-loop cap (upstream example scripts used 5)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="tiktoken chunk size for the flattened episode, matching MemR3 RAG",
    )
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=DEFAULT_CANDIDATE_K,
        help="pre-rerank candidate pool size used by MemR3's MaskedRetriever",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="fallback per-round retrieval depth when the harness top_k is unset",
    )
    parser.add_argument(
        "--rerank-model",
        default=DEFAULT_RERANK_MODEL,
        help="MemR3 cross-encoder id; pass empty to disable rerank",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="disable the MiniLM cross-encoder (CPU-only / no extra local model)",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    rerank_model: str | None = "" if args.no_rerank else args.rerank_model
    backend = MemR3Backend(
        config,
        max_iterations=args.max_iterations,
        chunk_size=args.chunk_size,
        candidate_k=args.candidate_k,
        top_k=args.top_k,
        rerank_model=rerank_model,
    )
    graph = getattr(backend._manager, "workflow", None)
    print(
        f"memr3 adapter: langgraph={'yes' if graph is not None else 'no'} "
        f"llm={config.llm_model} base={config.llm_base_url} "
        f"embedding={config.embedding_model} bases={','.join(config.embedding_base_urls)} "
        f"max_iterations={args.max_iterations} chunk_size={args.chunk_size} "
        f"rerank={rerank_model or 'off'} device={backend._rerank_device} "
        f"storage={config.storage}"
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
