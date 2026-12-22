"""General Agentic Memory (GAM) participant for the unified memory bench.

This adapter preserves GAM's two-agent design: MemoryAgent turns every native
session/page into an abstract-linked page during ``/add``; ResearchAgent plans
over those abstracts and chooses BM25, dense, and direct page-ID retrieval
during ``/search``.  The index is deliberately independent of MemSeeker's.

The upstream repository requires heavyweight Pyserini and FAISS installations.
Here the same page-level BM25 and normalized inner-product indices are backed by
``bm25s`` and NumPy, while embeddings come from the benchmark's shared bge-m3
replicas.  This changes the storage engine, not GAM's retrieval channels or
controller prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import bm25s
import numpy as np
import tiktoken
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
GAM_RESEARCH_ROOT = REPO_ROOT / "baselines" / "general-agentic-memory" / "research"
if str(GAM_RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(GAM_RESEARCH_ROOT))

from gam_research.agents import MemoryAgent, ResearchAgent  # noqa: E402
from gam_research.generator.base import AbsGenerator  # noqa: E402
from gam_research.schemas import (  # noqa: E402
    Hit,
    InMemoryMemoryStore,
    InMemoryPageStore,
    ResearchOutput,
    Result,
)

from .http import create_app, serve
from .runtime import (
    AdapterConfig,
    EmbeddingEndpoint,
    MeteredEmbeddings,
    ThreadBoundMeter,
    is_retryable,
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
    memory_text,
    safe_name,
)
from .trajectory import ActionLog

DEFAULT_STORAGE = REPO_ROOT / "output" / "bench-adapters" / "gam"
DEFAULT_MAX_ITERS = 30
DEFAULT_PAGE_TOKENS = 2048
DEFAULT_MEMORY_OUTPUT_TOKENS = 256
DEFAULT_RESEARCH_OUTPUT_TOKENS = 2048
MANIFEST_VERSION = 1


class MeteredGamGenerator(AbsGenerator):
    """GAM's OpenAI generator semantics with shared-client usage metering."""

    def __init__(
        self,
        *,
        client: OpenAI,
        model: str,
        max_tokens: int,
        temperature: float = 0.3,
    ) -> None:
        super().__init__({})
        self._client = client
        self._model = model
        self._max_tokens = max(1, int(max_tokens))
        self._temperature = float(temperature)

    def generate_single(
        self,
        prompt: str | None = None,
        messages: list[dict[str, str]] | None = None,
        schema: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if (prompt is None) == (messages is None):
            raise ValueError("pass exactly one of prompt or messages")
        request: dict[str, Any] = {
            "model": self._model,
            "messages": messages or [{"role": "user", "content": str(prompt)}],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if extra_params:
            request.update(extra_params)
        response = self._client.chat.completions.create(**request)
        text = str(response.choices[0].message.content or "").split("</think>")[-1]
        parsed = None
        if schema is not None:
            try:
                parsed = json.loads(text[text.find("{") : text.rfind("}") + 1])
            except (ValueError, json.JSONDecodeError):
                parsed = None
        return {"text": text, "json": parsed, "response": {}}

    def generate_batch(
        self,
        prompts: list[str] | None = None,
        messages_list: list[list[dict[str, str]]] | None = None,
        schema: dict[str, Any] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if prompts is not None:
            requests = [(prompt, None) for prompt in prompts]
        elif messages_list is not None:
            requests = [(None, messages) for messages in messages_list]
        else:
            raise ValueError("prompts or messages_list is required")
        return [
            self.generate_single(
                prompt=prompt,
                messages=messages,
                schema=schema,
                extra_params=extra_params,
            )
            for prompt, messages in requests
        ]


class GamBm25Retriever:
    name = "keyword"

    def __init__(self, *, index_dir: Path) -> None:
        self.index_dir = index_dir
        self.pages: list[Any] = []
        self.index: Any = None

    def build(self, page_store: InMemoryPageStore) -> None:
        self.pages = list(page_store.load())
        tokens = bm25s.tokenize(
            [page.content for page in self.pages],
            stopwords="english",
            stemmer=None,
            show_progress=False,
        )
        self.index = bm25s.BM25()
        self.index.index(tokens, show_progress=False)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index.save(str(self.index_dir), show_progress=False)

    def load(self, page_store: InMemoryPageStore) -> None:
        self.pages = list(page_store.load())
        self.index = bm25s.BM25.load(
            str(self.index_dir), mmap=True, show_progress=False
        )

    def update(self, page_store: InMemoryPageStore) -> None:
        self.build(page_store)

    def search(self, query_list: list[str], top_k: int = 10) -> list[list[Hit]]:
        if self.index is None or not self.pages:
            return [[] for _ in query_list]
        queries = bm25s.tokenize(
            query_list,
            stopwords="english",
            stemmer=None,
            show_progress=False,
        )
        indices, scores = self.index.retrieve(
            queries,
            k=min(max(1, int(top_k)), len(self.pages)),
            show_progress=False,
        )
        output: list[list[Hit]] = []
        for row_indices, row_scores in zip(indices, scores):
            output.append(
                [
                    Hit(
                        page_id=str(int(index)),
                        snippet=self.pages[int(index)].content,
                        source="keyword",
                        meta={"rank": rank, "score": float(score)},
                    )
                    for rank, (index, score) in enumerate(zip(row_indices, row_scores))
                    if 0 <= int(index) < len(self.pages)
                ]
            )
        return output


class GamDenseRetriever:
    name = "vector"

    def __init__(
        self,
        *,
        embedding_endpoint: EmbeddingEndpoint,
        meter: ThreadBoundMeter,
        embeddings_path: Path,
    ) -> None:
        self._endpoint = embedding_endpoint
        self._meter = meter
        self.embeddings_path = embeddings_path
        self.pages: list[Any] = []
        self.embeddings: np.ndarray | None = None

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)

    def build(self, page_store: InMemoryPageStore) -> None:
        self.pages = list(page_store.load())
        vectors = MeteredEmbeddings(self._endpoint, self._meter).embed_texts(
            [page.content for page in self.pages]
        )
        self.embeddings = self._normalize(np.asarray(vectors, dtype=np.float32))
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embeddings_path, self.embeddings)

    def load(self, page_store: InMemoryPageStore) -> None:
        self.pages = list(page_store.load())
        self.embeddings = np.load(self.embeddings_path, mmap_mode="r")

    def update(self, page_store: InMemoryPageStore) -> None:
        self.build(page_store)

    def search(self, query_list: list[str], top_k: int = 10) -> list[list[Hit]]:
        if self.embeddings is None or not self.pages or not query_list:
            return [[]]
        query_vectors = MeteredEmbeddings(self._endpoint, self._meter).embed_texts(
            list(query_list)
        )
        queries = self._normalize(np.asarray(query_vectors, dtype=np.float32))
        similarities = queries @ np.asarray(self.embeddings).T
        per_query_k = min(max(1, int(top_k)), len(self.pages))
        page_scores: dict[int, float] = {}
        for row in similarities:
            candidates = np.argpartition(row, -per_query_k)[-per_query_k:]
            candidates = candidates[np.argsort(row[candidates])[::-1]]
            for index in candidates:
                page_scores[int(index)] = page_scores.get(int(index), 0.0) + float(
                    row[index]
                )
        ranked = sorted(page_scores.items(), key=lambda pair: pair[1], reverse=True)[
            :per_query_k
        ]
        return [
            [
                Hit(
                    page_id=str(index),
                    snippet=self.pages[index].content,
                    source="vector",
                    meta={"rank": rank, "score": score},
                )
                for rank, (index, score) in enumerate(ranked)
            ]
        ]


class GamPageIndexRetriever:
    name = "page_index"

    def __init__(self) -> None:
        self.page_store: InMemoryPageStore | None = None

    def build(self, page_store: InMemoryPageStore) -> None:
        self.page_store = page_store

    load = build
    update = build

    def search(self, query_list: list[str], top_k: int = 10) -> list[list[Hit]]:
        del top_k
        if self.page_store is None:
            return [[]]
        hits: list[Hit] = []
        for query in query_list:
            for value in query.split(","):
                value = value.strip()
                if not value.isdigit():
                    continue
                page = self.page_store.get(int(value))
                if page is not None:
                    hits.append(
                        Hit(
                            page_id=value,
                            snippet=page.content,
                            source="page_index",
                            meta={},
                        )
                    )
        return [hits]


class LoggedRetriever:
    """Record every observable GAM retrieval action and its returned pages."""

    def __init__(
        self,
        inner: Any,
        *,
        tool: str,
        action_log: ActionLog,
        step: Callable[[], int],
    ) -> None:
        self.inner = inner
        self.name = tool
        self._tool = tool
        self._action_log = action_log
        self._step = step

    def build(self, page_store: Any) -> None:
        self.inner.build(page_store)

    def update(self, page_store: Any) -> None:
        self.inner.update(page_store)

    def search(self, query_list: list[str], top_k: int = 10) -> list[list[Hit]]:
        step = self._step()
        self._action_log.record(
            {
                "event": "tool_call",
                "step": step,
                "tool": self._tool,
                "queries": list(query_list),
                "top_k": int(top_k),
            }
        )
        started = time.perf_counter()
        results = self.inner.search(query_list, top_k=top_k)
        flat = [hit for group in results for hit in group]
        self._action_log.record(
            {
                "event": "tool_result",
                "step": step,
                "tool": self._tool,
                "latency_s": time.perf_counter() - started,
                "results": [
                    {
                        "page_id": hit.page_id,
                        "score": (hit.meta or {}).get("score"),
                        "content": hit.snippet,
                    }
                    for hit in flat
                ],
            }
        )
        return results


class LoggedResearchAgent(ResearchAgent):
    def research_with_log(
        self, request: str, *, action_log: ActionLog, progress: Any
    ) -> tuple[ResearchOutput, int, str]:
        self._update_retrievers()
        temp = Result()
        iterations: list[dict[str, Any]] = []
        next_request = request
        finish_reason = "max_iters"
        self._active_step = 0
        for offset in range(self.max_iters):
            step = offset + 1
            self._active_step = step
            memory_state = self.memory_store.load()
            plan = self._planning(next_request, memory_state)
            action_log.record(
                {
                    "event": "search_plan",
                    "step": step,
                    "request": next_request,
                    "tools": list(plan.tools),
                    "keyword_collection": list(plan.keyword_collection),
                    "vector_queries": list(plan.vector_queries),
                    "page_index": list(plan.page_index),
                }
            )
            temp = self._search(plan, temp, request)
            action_log.record(
                {
                    "event": "integration_result",
                    "step": step,
                    "sources": list(temp.sources),
                    "content": temp.content,
                }
            )
            decision = self._reflection(request, temp)
            action_log.record(
                {
                    "event": "reflection",
                    "step": step,
                    "enough": bool(decision.enough),
                    "new_request": decision.new_request,
                }
            )
            iterations.append(
                {
                    "step": offset,
                    "plan": plan.model_dump(),
                    "temp_memory": temp.model_dump(),
                    "decision": decision.model_dump(),
                }
            )
            progress.advance()
            if decision.enough:
                finish_reason = "enough"
                break
            next_request = decision.new_request or request
        raw = {"iterations": iterations, "temp_memory": temp.model_dump()}
        return (
            ResearchOutput(integrated_memory=temp.content, raw_memory=raw),
            len(iterations),
            finish_reason,
        )


@dataclass
class GamStore:
    root: Path
    memory_store: InMemoryMemoryStore
    page_store: InMemoryPageStore
    retrievers: dict[str, Any]


def _fingerprint(messages: list[str], *, page_tokens: int, model: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"gam-v{MANIFEST_VERSION}\0{page_tokens}\0{model}\0".encode())
    for message in messages:
        digest.update(message.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _page_messages(memories: list[dict[str, Any]], *, page_tokens: int) -> list[str]:
    encoding = tiktoken.get_encoding("cl100k_base")
    messages: list[str] = []
    for record_index, record in enumerate(memories, start=1):
        text = memory_text(record).strip()
        token_ids = encoding.encode(text, disallowed_special=())
        chunks = [
            token_ids[start : start + page_tokens]
            for start in range(0, len(token_ids), page_tokens)
        ] or [[]]
        for part, chunk in enumerate(chunks, start=1):
            body = encoding.decode(chunk).strip()
            label = f"[Session {record_index}]"
            if len(chunks) > 1:
                label = f"[Session {record_index}, part {part}/{len(chunks)}]"
            messages.append(f"{label}\n{body}".strip())
    return messages


class GamBackend:
    name = "gam"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        max_iters: int,
        page_tokens: int,
        memory_output_tokens: int,
        research_output_tokens: int,
    ) -> None:
        self._config = config
        self._max_iters = max(1, int(max_iters))
        self._page_tokens = max(128, int(page_tokens))
        self._thread_meter = ThreadBoundMeter()
        self._llm_gate = ConcurrencyGate(config.llm_concurrency)
        self._client = OpenAI(
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            timeout=600.0,
        )
        meter_chat_completions(
            self._client,
            meter=self._thread_meter,
            gate=self._llm_gate,
            max_output_tokens=0,
        )
        self._memory_generator = MeteredGamGenerator(
            client=self._client,
            model=config.llm_model,
            max_tokens=memory_output_tokens,
        )
        self._research_generator = MeteredGamGenerator(
            client=self._client,
            model=config.llm_model,
            max_tokens=research_output_tokens,
        )
        self._embeddings = EmbeddingEndpoint(config)
        self.registry = EpisodeRegistry(
            self._build_store,
            maxsize=config.episode_cache,
        )

    def _episode_root(self, episode_id: str) -> Path:
        return self._config.storage / safe_name(episode_id)

    def _build_store(self, episode_id: str, meter: UsageMeter) -> GamStore:
        del meter
        root = self._episode_root(episode_id)
        root.mkdir(parents=True, exist_ok=True)
        memory_store = InMemoryMemoryStore(dir_path=str(root))
        page_store = InMemoryPageStore(dir_path=str(root))
        bm25 = GamBm25Retriever(index_dir=root / "bm25")
        dense = GamDenseRetriever(
            embedding_endpoint=self._embeddings,
            meter=self._thread_meter,
            embeddings_path=root / "dense" / "doc_emb.npy",
        )
        page_index = GamPageIndexRetriever()
        pages = page_store.load()
        if pages:
            if (root / "bm25" / "params.index.json").is_file():
                bm25.load(page_store)
            if (root / "dense" / "doc_emb.npy").is_file():
                dense.load(page_store)
            page_index.build(page_store)
        return GamStore(
            root=root,
            memory_store=memory_store,
            page_store=page_store,
            retrievers={
                "keyword": bm25,
                "vector": dense,
                "page_index": page_index,
            },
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
        messages = _page_messages(memories, page_tokens=self._page_tokens)
        fingerprint = _fingerprint(
            messages, page_tokens=self._page_tokens, model=self._config.llm_model
        )
        root = self._episode_root(slot.episode_id)
        manifest_path = root / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            manifest = {}
        cache_ready = (
            manifest.get("fingerprint") == fingerprint
            and manifest.get("n_pages") == len(messages)
            and (root / "memory_state.json").is_file()
            and (root / "pages.json").is_file()
            and (root / "bm25" / "params.index.json").is_file()
            and (root / "dense" / "doc_emb.npy").is_file()
        )
        self.registry.drop(slot)
        if cache_ready:
            self.registry.store(slot)
            slot.progress.expect(max(1, len(messages)), unit="page")
            slot.progress.advance(max(1, len(messages)))
            return {
                "n_pages": len(messages),
                "n_memories": len(memories),
                "reused": True,
            }
        if root.exists():
            shutil.rmtree(root)
        store = self.registry.store(slot)
        slot.progress.expect(max(1, len(messages) + 1), unit="page")
        memory_agent = MemoryAgent(
            memory_store=store.memory_store,
            page_store=store.page_store,
            generator=self._memory_generator,
        )
        for message in messages:
            memory_agent.memorize(message)
            slot.progress.advance()
        store.retrievers["keyword"].build(store.page_store)
        store.retrievers["vector"].build(store.page_store)
        store.retrievers["page_index"].build(store.page_store)
        slot.progress.advance()
        manifest_path.write_text(
            json.dumps(
                {
                    "version": MANIFEST_VERSION,
                    "fingerprint": fingerprint,
                    "n_pages": len(messages),
                    "n_memories": len(memories),
                    "page_tokens": self._page_tokens,
                    "llm_model": self._config.llm_model,
                    "embedding_model": self._config.embedding_model,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"n_pages": len(messages), "n_memories": len(memories), "reused": False}

    def retrieve(
        self, *, slot: EpisodeSlot, query: str, top_k: int
    ) -> SearchResult:
        del top_k  # Native GAM uses five hits per selected retrieval channel.
        self._thread_meter.attach(slot.meter)
        store = self.registry.store(slot)
        slot.progress.expect(self._max_iters, unit="iter")
        action_log = ActionLog(
            self._config.storage / "_action_logs" / safe_name(slot.episode_id),
            agent=self.name,
            query=query,
        )
        agent = LoggedResearchAgent(
            page_store=store.page_store,
            memory_store=store.memory_store,
            retrievers={},
            generator=self._research_generator,
            max_iters=self._max_iters,
        )
        agent.retrievers = {
            name: LoggedRetriever(
                retriever,
                tool=name,
                action_log=action_log,
                step=lambda agent=agent: int(getattr(agent, "_active_step", 0)),
            )
            for name, retriever in store.retrievers.items()
        }
        agent._last_page_count = len(store.page_store.load())
        try:
            result, steps, finish_reason = agent.research_with_log(
                query, action_log=action_log, progress=slot.progress
            )
            action_log.record(
                {
                    "event": "stop",
                    "status": finish_reason,
                    "steps": steps,
                    "has_integrated_memory": bool(result.integrated_memory.strip()),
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
            action_log.close()
        memories = (
            [{"id": "gam-integrated", "text": result.integrated_memory}]
            if result.integrated_memory.strip()
            else []
        )
        return SearchResult(
            memories=memories,
            detail={
                "budget_used": steps,
                "n_loops": steps,
                "participant_finish_reason": finish_reason,
                "trajectory_path": str(action_log.path.resolve()),
            },
        )

    def close(self) -> None:
        self.registry.close()


def main() -> None:
    parser = base_parser("bench participant adapter for General Agentic Memory")
    parser.add_argument(
        "--max-iters",
        type=int,
        default=DEFAULT_MAX_ITERS,
        help="GAM ResearchAgent reflection-loop cap",
    )
    parser.add_argument(
        "--page-tokens",
        type=int,
        default=DEFAULT_PAGE_TOKENS,
        help="maximum tokens per GAM MemoryAgent page",
    )
    parser.add_argument(
        "--memory-output-tokens",
        type=int,
        default=DEFAULT_MEMORY_OUTPUT_TOKENS,
        help="native MemoryAgent abstract output budget",
    )
    parser.add_argument(
        "--research-output-tokens",
        type=int,
        default=DEFAULT_RESEARCH_OUTPUT_TOKENS,
        help="native ResearchAgent planning/integration/reflection output budget",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = GamBackend(
        config,
        max_iters=args.max_iters,
        page_tokens=args.page_tokens,
        memory_output_tokens=args.memory_output_tokens,
        research_output_tokens=args.research_output_tokens,
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
