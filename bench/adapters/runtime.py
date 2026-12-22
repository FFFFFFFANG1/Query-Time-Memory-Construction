"""Config resolution and the shared local bge-m3 embedding client.

Both baselines talk to the same OpenAI-compatible endpoints as MemSeeker itself:
the chat model from `MEM_*` in `bench/.env`, and the local GPU bge-m3 replicas
from `EMBEDDING_*`. Keeping one client here means embedding cost is measured the
same way on every participant.
"""

from __future__ import annotations

import argparse
import itertools
import random
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..env import BENCH_ENV, first_nonempty, load_env_file
from .service import ConcurrencyGate, UsageMeter
from memseeker.src.api_gate import api_request_gate


class ThreadBoundMeter:
    """Forwards UsageMeter methods to the meter bound on this thread.

    Agent adapters share one OpenAI client across episodes. Binding the live
    episode's meter at the start of `/add` or `/search` keeps concurrent
    requests from mixing up whose tokens are whose.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def attach(self, meter: UsageMeter) -> None:
        self._local.meter = meter

    def _meter(self) -> UsageMeter:
        meter = getattr(self._local, "meter", None)
        if meter is None:
            raise RuntimeError("no episode usage meter is bound on this thread")
        return meter

    def record_llm(self, usage: Any) -> None:
        self._meter().record_llm(usage)

    def record_untracked_llm_call(self) -> None:
        self._meter().record_untracked_llm_call()

    def record_embedding(self, *, n_texts: int, tokens: int) -> None:
        self._meter().record_embedding(n_texts=n_texts, tokens=tokens)

DEFAULT_EMBEDDING_BASE = "http://127.0.0.1:18080/v1"


@dataclass(frozen=True)
class AdapterConfig:
    llm_model: str
    llm_base_url: str
    llm_api_key: str
    embedding_model: str
    embedding_base_urls: tuple[str, ...]
    embedding_api_key: str
    embedding_dims: int
    storage: Path
    episode_cache: int
    llm_concurrency: int
    embedding_concurrency: int
    max_output_tokens: int


def _split_bases(value: str) -> tuple[str, ...]:
    parts = [part.strip().rstrip("/") for part in str(value or "").split(",")]
    return tuple(part for part in parts if part)


def resolve_config(args: argparse.Namespace, *, default_storage: Path) -> AdapterConfig:
    dotenv = load_env_file(Path(args.env) if args.env else BENCH_ENV)
    llm_model = first_nonempty(
        args.model, dotenv.get("MEM_AGENT_LLM"), dotenv.get("LLM_MODEL")
    )
    llm_base_url = first_nonempty(
        args.llm_base, dotenv.get("MEM_LLM_BASE"), dotenv.get("LLM_BASE_URL")
    )
    llm_api_key = first_nonempty(
        args.api_key, dotenv.get("MEM_API_KEY"), dotenv.get("LLM_API_KEY"), "EMPTY"
    )
    missing = [
        name
        for name, value in (("MEM_AGENT_LLM", llm_model), ("MEM_LLM_BASE", llm_base_url))
        if not value
    ]
    if missing:
        raise RuntimeError(
            f"{', '.join(missing)} must be set in bench/.env or passed on the command line"
        )
    embedding_bases = _split_bases(
        first_nonempty(
            args.embedding_base,
            dotenv.get("EMBEDDING_BASE"),
            dotenv.get("EMBEDDING_BASE_URLS"),
            dotenv.get("EMBEDDING_BASE_URL"),
            DEFAULT_EMBEDDING_BASE,
        )
    )
    storage = Path(args.storage) if args.storage else default_storage
    if args.reset and storage.exists():
        shutil.rmtree(storage)
    storage.mkdir(parents=True, exist_ok=True)
    return AdapterConfig(
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        embedding_model=first_nonempty(
            args.embedding_model, dotenv.get("EMBEDDING_MODEL"), "bge-m3"
        ),
        embedding_base_urls=embedding_bases,
        embedding_api_key=first_nonempty(
            args.embedding_api_key, dotenv.get("EMBEDDING_API_KEY"), "EMPTY"
        ),
        embedding_dims=int(args.embedding_dims),
        storage=storage,
        episode_cache=int(args.episode_cache),
        llm_concurrency=int(getattr(args, "llm_concurrency", 0) or 0),
        embedding_concurrency=int(getattr(args, "embedding_concurrency", 0) or 0),
        max_output_tokens=int(getattr(args, "max_output_tokens", 0) or 0),
    )


class EmbeddingEndpoint:
    """Shared client pool over the local bge-m3 replicas.

    Requests round-robin across replicas and `dimensions` is never sent, since
    the local server always serves bge-m3's native width. One pool is shared by
    every episode; metering is the caller's job because usage belongs to whoever
    made the request. The gate keeps a few GPU replicas from being buried when
    the harness and a baseline's own worker pools fan out at the same time.
    """

    MAX_BATCH = 64

    def __init__(self, config: AdapterConfig) -> None:
        from openai import OpenAI

        self.model_name = config.embedding_model
        self.dimension = config.embedding_dims
        self._clients = [
            OpenAI(api_key=config.embedding_api_key, base_url=base_url, timeout=600.0)
            for base_url in config.embedding_base_urls
        ]
        if not self._clients:
            raise RuntimeError("no embedding base URL configured")
        self._cycle = itertools.cycle(range(len(self._clients)))
        self._pick = threading.Lock()
        self._gate = ConcurrencyGate(config.embedding_concurrency)

    def _next_client(self) -> Any:
        with self._pick:
            return self._clients[next(self._cycle)]

    def _embed_chunk(self, chunk: list[str], *, max_retries: int = 4) -> Any:
        # A replica restart or a dropped connection would otherwise abort a whole
        # episode's ingest partway through.
        for attempt in range(max_retries + 1):
            try:
                with self._gate:
                    return self._next_client().embeddings.create(
                        input=chunk, model=self.model_name, encoding_format="float"
                    )
            except Exception as error:
                if attempt >= max_retries or not is_retryable(error):
                    raise
                time.sleep(min(30.0, 2.0 * 2**attempt) * (0.5 + random.random()))
        raise RuntimeError("unreachable")

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """Return vectors plus the endpoint's reported token count."""

        cleaned = [str(text or "").replace("\n", " ") or " " for text in texts]
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(cleaned), self.MAX_BATCH):
            chunk = cleaned[start : start + self.MAX_BATCH]
            response = self._embed_chunk(chunk)
            usage = getattr(response, "usage", None)
            tokens += int(getattr(usage, "total_tokens", 0) or 0)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(list(item.embedding) for item in ordered)
        if len(vectors) != len(cleaned):
            raise RuntimeError(
                f"embedding endpoint returned {len(vectors)} vectors for {len(cleaned)} texts"
            )
        return vectors, tokens


class MeteredEmbeddings:
    """One episode's view of the shared endpoint, recording into its meter."""

    def __init__(self, endpoint: EmbeddingEndpoint, meter: UsageMeter) -> None:
        self._endpoint = endpoint
        self._meter = meter
        self.model_name = endpoint.model_name
        self.dimension = endpoint.dimension
        self.model_type = "openai_api"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors, tokens = self._endpoint.embed(list(texts))
        self._meter.record_embedding(n_texts=len(vectors), tokens=tokens)
        return vectors

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def is_retryable(error: BaseException) -> bool:
    """Whether a failed completion is worth sending again unchanged.

    Rate limiting and 5xx are the endpoint asking for a pause, not a problem
    with the request. A baseline that treats them as content failures either
    retries with a fresh prompt or drops the unit entirely -- SimpleMem burns
    its three parse retries, mem0 loses the batch -- which shows up as missing
    memories rather than as an error.
    """

    status = getattr(error, "status_code", None)
    if status == 429 or (isinstance(status, int) and status >= 500):
        return True
    name = type(error).__name__
    return name in {
        "RateLimitError",
        "InternalServerError",
        "APIConnectionError",
        "APITimeoutError",
    }


def meter_chat_completions(
    client: Any,
    *,
    meter: UsageMeter,
    gate: ConcurrencyGate,
    max_output_tokens: int = 0,
    max_retries: int = 10,
    routing_context: dict[str, Any] | None = None,
) -> None:
    """Meter, cap, and back off every chat completion made through one client.

    Both baselines funnel all their LLM traffic -- fact extraction, mem0's
    update decisions, SimpleMem's planning and reflection -- through a single
    client per episode, so patching it here catches every call without touching
    upstream retry logic. Because the wrapper sits at the client, the gate
    applies no matter which of the baseline's own worker pools issued the call,
    the output budget reaches calls that never named one, and a throttled call
    waits instead of degrading into a missing memory.

    The gate is released while backing off, so one throttled call does not hold
    a slot that another episode could use.
    """

    create = client.chat.completions.create

    def create_metered(**request: Any) -> Any:
        if max_output_tokens > 0 and not request.get("max_tokens"):
            request["max_tokens"] = max_output_tokens
        for attempt in range(max_retries + 1):
            try:
                with gate, api_request_gate(str(getattr(client, "base_url", ""))):
                    response = create(**request)
                break
            except Exception as error:
                if attempt >= max_retries or not is_retryable(error):
                    raise
                delay = min(60.0, 2.0 * 2**attempt)
                time.sleep(delay * (0.5 + random.random()))
        usage = getattr(response, "usage", None)
        if usage is None:
            meter.record_untracked_llm_call()
        else:
            meter.record_llm(usage)
        from .provider_fallback import complete

        return complete(
            response, request, meter=meter, gate=gate,
            primary_base=str(getattr(client, "base_url", "")), context=routing_context,
        )

    client.chat.completions.create = create_metered
