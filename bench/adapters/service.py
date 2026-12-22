"""Building blocks shared by the baseline memory-system adapters.

Holds the usage accounting the harness needs -- every LLM call a participant
makes while ingesting a corpus or serving a query -- plus per-episode store
lifetime and the common command line. Stdlib only; the HTTP surface lives in
`bench.adapters.http`.
"""

from __future__ import annotations

import argparse
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class UsageMeter:
    """Accumulates one participant's chat-LLM and embedding cost."""

    n_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    n_embedding_calls: int = 0
    n_embedding_texts: int = 0
    embedding_tokens: int = 0
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def record_llm(self, usage: Any) -> None:
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", 0) or 0) or prompt + completion
        with self._lock:
            self.n_llm_calls += 1
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.total_tokens += total

    def record_untracked_llm_call(self) -> None:
        """Count a call whose response carried no usage block."""

        with self._lock:
            self.n_llm_calls += 1

    def record_embedding(self, *, n_texts: int, tokens: int) -> None:
        with self._lock:
            self.n_embedding_calls += 1
            self.n_embedding_texts += int(n_texts)
            self.embedding_tokens += int(tokens)

    def reset(self) -> None:
        with self._lock:
            self.n_llm_calls = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.n_embedding_calls = 0
            self.n_embedding_texts = 0
            self.embedding_tokens = 0

    def llm_usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "n_llm_calls": self.n_llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            }

    def embedding_usage(self) -> dict[str, int]:
        with self._lock:
            return {
                "n_embedding_calls": self.n_embedding_calls,
                "n_embedding_texts": self.n_embedding_texts,
                "embedding_tokens": self.embedding_tokens,
            }


class ConcurrencyGate:
    """A ceiling on concurrent calls into one shared resource.

    Every participant draws on the same chat endpoint and the same bge-m3
    replicas, but each memory design exposes its parallelism at a different
    level: mem0 fans out over `add()` batches, SimpleMem over extraction windows
    and again inside a single retrieval. Tuning those per-design knobs to match
    would be guesswork, and they multiply with the harness's own `--parallel`.
    Capping the shared resource instead gives every participant the same number
    of concurrent calls, so wall clock measures how many calls a design needs
    rather than how aggressive its default worker count happens to be.

    A limit of 0 disables the ceiling.
    """

    def __init__(self, limit: int) -> None:
        self.limit = max(0, int(limit))
        self._semaphore = threading.BoundedSemaphore(self.limit) if self.limit else None

    def __enter__(self) -> "ConcurrencyGate":
        if self._semaphore is not None:
            self._semaphore.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._semaphore is not None:
            self._semaphore.release()


class StageProgress:
    """Where one episode is inside the request it is currently serving.

    Ingesting a corpus is a single call that can run for an hour, so the harness
    has no way to distinguish progress from a stall unless the participant says
    which extraction unit it is on. Only counters the backend actually knows are
    reported; a stage with no counter still tells the harness what is happening.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.stage = ""
        self.unit = ""
        self.done = 0
        self.total = 0

    def begin(self, stage: str, *, total: int = 0, unit: str = "") -> None:
        with self._guard:
            self.stage = stage
            self.unit = unit
            self.total = max(0, int(total))
            self.done = 0

    def expect(self, total: int, *, unit: str = "") -> None:
        """Declare the unit count once the backend has divided the corpus."""

        with self._guard:
            self.total = max(0, int(total))
            if unit:
                self.unit = unit

    def advance(self, count: int = 1) -> None:
        with self._guard:
            self.done += int(count)

    def finish(self) -> None:
        with self._guard:
            self.stage = ""
            self.unit = ""
            self.done = 0
            self.total = 0

    def snapshot(self) -> dict[str, Any] | None:
        with self._guard:
            if not self.stage:
                return None
            return {
                "stage": self.stage,
                "unit": self.unit,
                "done": self.done,
                "total": self.total,
            }


@dataclass
class EpisodeSlot:
    """Everything owned by one episode: its store, its lock, its meter."""

    episode_id: str
    meter: UsageMeter
    lock: threading.Lock
    store: Any = None
    progress: StageProgress = field(default_factory=StageProgress)


class EpisodeRegistry:
    """Per-episode stores with bounded lifetime and independent metering.

    Giving each episode its own meter is what lets the adapter serve several
    episodes at once without mixing up whose tokens are whose. Only a few stores
    stay open; eviction skips any episode currently serving a request, and
    evicted episodes are reopened from disk on revisit.
    """

    def __init__(
        self,
        factory: Callable[[str, UsageMeter], Any],
        *,
        maxsize: int = 4,
        closer: Callable[[Any], None] | None = None,
    ) -> None:
        self._factory = factory
        self._maxsize = max(1, int(maxsize))
        self._closer = closer
        self._guard = threading.Lock()
        self._slots: dict[str, EpisodeSlot] = {}
        self._open: "OrderedDict[str, EpisodeSlot]" = OrderedDict()

    def slot(self, episode_id: str) -> EpisodeSlot:
        with self._guard:
            slot = self._slots.get(episode_id)
            if slot is None:
                slot = EpisodeSlot(episode_id, UsageMeter(), threading.Lock())
                self._slots[episode_id] = slot
            return slot

    def store(self, slot: EpisodeSlot) -> Any:
        """Return the episode's live store, building it if needed.

        The caller must hold `slot.lock`, which is also what protects the store
        from being evicted while in use.
        """

        with self._guard:
            if slot.store is not None:
                self._open.move_to_end(slot.episode_id)
                return slot.store
        store = self._factory(slot.episode_id, slot.meter)
        with self._guard:
            slot.store = store
            self._open[slot.episode_id] = slot
            self._evict()
        return store

    def drop(self, slot: EpisodeSlot) -> None:
        with self._guard:
            self._open.pop(slot.episode_id, None)
            self._close(slot)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """What every episode mid-request is doing, for the harness's display."""

        with self._guard:
            slots = list(self._slots.values())
        found = {}
        for slot in slots:
            state = slot.progress.snapshot()
            if state is not None:
                found[slot.episode_id] = state
        return found

    def _evict(self) -> None:
        for episode_id in list(self._open):
            if len(self._open) <= self._maxsize:
                return
            candidate = self._open[episode_id]
            if not candidate.lock.acquire(blocking=False):
                continue
            try:
                self._open.pop(episode_id, None)
                self._close(candidate)
            finally:
                candidate.lock.release()

    def _close(self, slot: EpisodeSlot) -> None:
        store, slot.store = slot.store, None
        if store is None or self._closer is None:
            return
        try:
            self._closer(store)
        except Exception:
            pass

    def close(self) -> None:
        with self._guard:
            while self._open:
                _, slot = self._open.popitem()
                self._close(slot)


INGEST_STAGE = "add"
SEARCH_STAGE = "search"


@dataclass
class SearchResult:
    """What `/search` may return.

    Retrieval-only participants fill `memories` and leave `answer` empty; the
    harness then writes the controlled answer prompt. Agent participants that
    already produced a final answer set `answer` so the harness does not ask
    a second model to re-answer from the same evidence.
    """

    memories: list[dict[str, Any]]
    answer: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


def as_search_result(value: Any) -> SearchResult:
    if isinstance(value, SearchResult):
        return value
    return SearchResult(memories=list(value or []))


class MemoryBackend(Protocol):
    """One baseline memory system behind the bench participant contract."""

    name: str
    registry: EpisodeRegistry

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]: ...

    def retrieve(
        self, *, slot: EpisodeSlot, query: str, top_k: int
    ) -> list[dict[str, Any]] | SearchResult: ...

    def close(self) -> None: ...


def safe_name(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "episode")).strip("._")
    return cleaned or "episode"


def memory_text(record: dict[str, Any]) -> str:
    """Render one bench memory record the same way every adapter sees it."""

    text = str(record.get("text") or "")
    created_at = str(record.get("created_at") or "").strip()
    return f"created_at: {created_at}\n{text}" if created_at else text


def memory_role(record: dict[str, Any]) -> str:
    metadata = record.get("metadata") or {}
    for key in ("role", "speaker"):
        value = str(metadata.get(key) or "").strip()
        if value:
            return value
    return "user"


def split_text(text: str, max_chars: int) -> list[str]:
    """Split on paragraph then line boundaries, falling back to a hard cut.

    Some corpora carry a whole document in one memory record (BEAM episodes run
    to hundreds of thousands of characters), which no single extraction prompt
    can hold. Splitting is the adapter's job because neither baseline chunks its
    own input.
    """

    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    for block in text.split("\n"):
        if len(block) <= max_chars:
            pieces = [block]
        else:
            pieces = [
                block[start : start + max_chars]
                for start in range(0, len(block), max_chars)
            ]
        for piece in pieces:
            if chunks and len(chunks[-1]) + len(piece) + 1 <= max_chars:
                chunks[-1] = f"{chunks[-1]}\n{piece}"
            else:
                chunks.append(piece)
    return [chunk for chunk in chunks if chunk.strip()] or [text[:max_chars]]


def memory_documents(
    memories: list[dict[str, Any]], *, max_chars: int
) -> list[dict[str, str]]:
    """Flatten bench memory records into uniformly sized ingest units."""

    documents: list[dict[str, str]] = []
    for record in memories:
        role = memory_role(record)
        created_at = str(record.get("created_at") or "")
        for chunk in split_text(memory_text(record), max_chars):
            documents.append(
                {"role": role, "content": chunk, "created_at": created_at}
            )
    return documents


def memory_turns(
    memories: list[dict[str, Any]], *, max_chars: int
) -> list[dict[str, str]]:
    """Flatten bench memory records into one ingest unit per line.

    Every corpus writes one conversational turn per line, while a memory record
    can hold a whole session. A participant whose pipeline is measured in turns
    -- SimpleMem extracts over windows of 40 -- needs the finer unit: packing
    paragraph-sized units into a 40-wide window inflates one extraction prompt
    to tens of thousands of characters, well past what that prompt was tuned for.
    `max_chars` still caps a pathologically long line.

    The timestamp is returned alongside rather than prefixed onto the text,
    because the participant renders it into the turn itself.
    """

    turns: list[dict[str, str]] = []
    for record in memories:
        role = memory_role(record)
        created_at = str(record.get("created_at") or "")
        for line in str(record.get("text") or "").split("\n"):
            if not line.strip():
                continue
            for chunk in split_text(line, max_chars):
                turns.append(
                    {"role": role, "content": chunk, "created_at": created_at}
                )
    return turns


def batch_documents(
    documents: list[dict[str, str]], *, max_items: int, max_chars: int
) -> list[list[dict[str, str]]]:
    """Group ingest units into batches small enough for one extraction prompt."""

    grouped: list[list[dict[str, str]]] = []
    current: list[dict[str, str]] = []
    size = 0
    for document in documents:
        length = len(document.get("content") or "")
        if current and (len(current) >= max_items or size + length > max_chars):
            grouped.append(current)
            current = []
            size = 0
        current.append(document)
        size += length
    if current:
        grouped.append(current)
    return grouped


def window_count(n_dialogues: int, *, window: int, step: int) -> int:
    """How many extraction windows a corpus of this length becomes.

    Mirrors SimpleMem's own loop -- consume `window` turns, advance by `step`,
    then a final short window for whatever is left -- so the harness can be told
    which window an ingest is on without waiting for the ingest to finish.
    """

    if n_dialogues <= 0 or window <= 0:
        return 0
    count = 0
    remaining = n_dialogues
    while remaining >= window:
        count += 1
        remaining -= max(1, step)
    return count + 1 if remaining > 0 else count


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--env",
        default=None,
        help="dotenv with MEM_* and EMBEDDING_* keys; default: bench/.env",
    )
    parser.add_argument("--model", default=None, help="override MEM_AGENT_LLM")
    parser.add_argument("--llm-base", default=None, help="override MEM_LLM_BASE")
    parser.add_argument("--api-key", default=None, help="override MEM_API_KEY")
    parser.add_argument(
        "--embedding-base",
        default=None,
        help="comma-separated OpenAI-compatible embedding base URLs",
    )
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-api-key", default=None)
    parser.add_argument("--embedding-dims", type=int, default=1024)
    parser.add_argument(
        "--storage",
        default=None,
        help="root directory for per-episode stores",
    )
    parser.add_argument(
        "--episode-cache",
        type=int,
        default=8,
        help="how many per-episode stores stay open; keep it at or above the "
        "harness --parallel value",
    )
    parser.add_argument(
        "--llm-concurrency",
        type=int,
        default=16,
        help="ceiling on concurrent chat completions from this participant, "
        "counting its own internal fan-out. Use the same value for every "
        "participant being compared; 0 removes the ceiling",
    )
    parser.add_argument(
        "--embedding-concurrency",
        type=int,
        default=8,
        help="ceiling on concurrent embedding requests to the bge-m3 replicas",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=16384,
        help="output budget per chat completion. Extraction returns one JSON "
        "record per input turn, so the endpoint default is easy to overrun, and "
        "a truncated array is silently dropped as unparseable",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="discard any existing store under --storage before serving",
    )
    return parser
