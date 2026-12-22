"""Bench participant adapter for SimpleMem (upstream aiming-lab/SimpleMem).

Runs SimpleMem's own pipeline: ingest is LLM extraction over sliding dialogue
windows, and retrieval defaults to its intent-aware planning path, so the LLM
cost of both stages is reported to the harness. Two upstream behaviours are
redirected without touching its source: embeddings go to the shared local
bge-m3 endpoint instead of a SentenceTransformer, and chat responses are metered.

Windows are extracted in order so each one sees the previous window's entries as
deduplication context. The harness runs whole episodes side by side instead; each
episode has its own store.

Run from the MemSeeker repo root with SimpleMem's own virtualenv:

    PYTHONPATH=.:baselines/SimpleMem \\
      baselines/SimpleMem/.venv/bin/python -m bench.adapters.simplemem_server --port 8802
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Any
from . import population_cache

from .http import create_app, serve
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
    memory_turns,
    safe_name,
    window_count,
)

DEFAULT_STORAGE = Path("cache/bench-adapters/simplemem")


class SimpleMemEmbedder:
    """Stands in for SimpleMem's SentenceTransformer-backed EmbeddingModel."""

    def __init__(self, embeddings: MeteredEmbeddings) -> None:
        self._embeddings = embeddings
        self.model_name = embeddings.model_name
        self.model_type = "openai_api"
        self.dimension = embeddings.dimension
        self.supports_query_prompt = False

    def encode_documents(self, texts: list[str]) -> Any:
        import numpy as np

        return np.array(self._embeddings.embed_texts(list(texts)), dtype="float32")

    def encode(self, texts: list[str], is_query: bool = False) -> Any:
        return self.encode_documents(texts)

    def encode_single(self, text: str, is_query: bool = False) -> Any:
        import numpy as np

        return np.array(self._embeddings.embed_text(text), dtype="float32")


def read_json_in_document_order(client: Any) -> None:
    """Make the response parser find an array that follows prose.

    SimpleMem's extractor asks for a JSON array, and when the response has no
    code fence its parser scans for `{` before `[`. A model that writes a
    sentence before its array therefore yields the array's *first element*, the
    parser rejects the dict, and after three retries the window contributes no
    memories at all. Scanning in document order instead keeps upstream's own
    parsing but stops it reading past the opening bracket; object-shaped
    responses are unaffected, since there `{` comes first anyway.
    """

    extract = client.extract_json

    def extract_in_document_order(text: Any) -> Any:
        body = str(text or "")
        array_at, object_at = body.find("["), body.find("{")
        if array_at >= 0 and (object_at < 0 or array_at < object_at):
            found = client._extract_balanced_json(body, "[")
            if found is not None:
                return found
        return extract(body)

    client.extract_json = extract_in_document_order


def honor_thinking_config(client: Any, *, enabled: bool, base_url: str) -> None:
    """Map SimpleMem's explicit thinking=False onto the Ark backend."""
    if enabled or "volces.com" not in base_url:
        return
    original = client.chat.completions.create

    def create(**request):
        extra = dict(request.get("extra_body") or {})
        extra["thinking"] = {"type": "disabled"}
        request["extra_body"] = extra
        return original(**request)

    client.chat.completions.create = create


def record_extraction_failures(
    system: Any, failures: list[dict[str, Any]], *, fail_fast: bool = False
) -> None:
    """Mark windows whose extractor exhausted its three parse retries.

    Upstream returns an empty entry list in that case, which is indistinguishable
    from a window that genuinely contained nothing. Recording the last error is
    what lets the harness label those questions instead of silently dropping the
    dialogue span.
    """

    builder = system.memory_builder
    parse = builder._parse_llm_response
    sequential = builder._generate_memory_entries
    parallel = builder._generate_memory_entries_worker
    local = threading.local()
    guard = threading.Lock()

    def parse_and_note(response: Any, dialogue_ids: Any) -> Any:
        if not str(response or "").strip():
            error = "Empty response received"
            local.last_error = error
            raise ValueError(error)
        try:
            entries = parse(response, dialogue_ids)
            local.last_error = ""
            return entries
        except Exception as error:
            local.last_error = str(error)
            raise

    def note_failure(*, window: Any, dialogue_ids: list[Any], label: str) -> None:
        ids = [int(item) for item in dialogue_ids] if dialogue_ids else []
        with guard:
            failures.append(
                {
                    "window": label,
                    "n_dialogues": len(window or []),
                    "dialogue_id_start": ids[0] if ids else None,
                    "dialogue_id_end": ids[-1] if ids else None,
                    "error": str(getattr(local, "last_error", "") or "unknown"),
                    "attempts": 3,
                }
            )
        print(
            f"[extraction] FAILED after 3 retries window={label} "
            f"dialogues={ids[0] if ids else '?'}..{ids[-1] if ids else '?'} "
            f"error={getattr(local, 'last_error', '')}"
        )

    def generate_sequential(dialogues: Any) -> Any:
        """Extract one window, bisecting responses that remain unparsable.

        Some dense 40-dialogue windows legitimately produce more JSON than the
        model's output cap. Upstream retries the same oversized prompt three
        times, so every retry is truncated at the same point. Bisecting only
        after those native retries preserves the normal SimpleMem path while
        making the exceptional window complete instead of restarting an entire
        multi-hour corpus population.
        """

        def extract(items: Any) -> Any:
            local.last_error = ""
            entries = sequential(items)
            error = getattr(local, "last_error", "")
            if entries or not error:
                return entries
            if len(items) > 1:
                midpoint = len(items) // 2
                print(
                    f"[extraction] splitting unparsable window "
                    f"{len(items)} -> {midpoint}+{len(items) - midpoint}"
                )
                return extract(items[:midpoint]) + extract(items[midpoint:])
            ids = [item.dialogue_id for item in items]
            note_failure(window=items, dialogue_ids=ids, label="sequential")
            if fail_fast:
                raise RuntimeError(
                    "SimpleMem extraction failed; population remains incomplete"
                )
            return entries

        return extract(dialogues)

    def generate_parallel(window: Any, dialogue_ids: Any, window_num: int) -> Any:
        local.last_error = ""
        entries = parallel(window, dialogue_ids, window_num)
        if not entries and getattr(local, "last_error", ""):
            note_failure(
                window=window,
                dialogue_ids=list(dialogue_ids or []),
                label=str(window_num),
            )
            if fail_fast:
                raise RuntimeError(
                    "SimpleMem extraction failed; population remains incomplete"
                )
        return entries

    builder._parse_llm_response = parse_and_note
    builder._generate_memory_entries = generate_sequential
    builder._generate_memory_entries_worker = generate_parallel


def enable_native_fts(store: Any) -> None:
    """LanceDB 0.37 removed Tantivy; retain SimpleMem's lexical retrieval."""

    def initialize():
        if not store._fts_initialized and store.table.count_rows():
            store.table.create_fts_index(
                "lossless_restatement", use_tantivy=False, replace=True
            )
            store._fts_initialized = True

    store._init_fts_index = initialize
    initialize()


def report_window_progress(system: Any, progress: Any) -> None:
    """Count off each extraction window as it completes."""

    builder = system.memory_builder
    generate = builder._generate_memory_entries

    def generate_and_count(dialogues: Any) -> Any:
        try:
            return generate(dialogues)
        finally:
            progress.advance()

    builder._generate_memory_entries = generate_and_count


class SimpleMemBackend:
    name = "simplemem"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        retrieval: str,
        planning: bool,
        reflection: bool,
        chunk_chars: int,
    ) -> None:
        self._config = config
        self._retrieval = retrieval
        self._planning = planning
        self._reflection = reflection
        self._chunk_chars = chunk_chars
        self._embeddings = EmbeddingEndpoint(config)
        self._llm_gate = ConcurrencyGate(config.llm_concurrency)
        self._build_lock = threading.Lock()
        self.registry = EpisodeRegistry(
            self._build_system, maxsize=config.episode_cache, closer=self._close_system,
        )

    def _episode_root(self, episode_id: str) -> Path:
        return self._config.storage / safe_name(episode_id)

    def _build_system(self, episode_id: str, meter: UsageMeter) -> Any:
        from simplemem.text import system as simplemem_system

        embedder = SimpleMemEmbedder(MeteredEmbeddings(self._embeddings, meter))
        root = self._episode_root(episode_id)
        root.mkdir(parents=True, exist_ok=True)

        def build() -> Any:
            return simplemem_system.SimpleMemSystem(
                api_key=self._config.llm_api_key,
                model=self._config.llm_model,
                base_url=self._config.llm_base_url,
                db_path=str(root / "lancedb"),
                table_name="memory_entries",
                clear_db=False,
                # Non-streaming responses are the only ones with a usage block.
                use_streaming=False,
                enable_planning=self._planning,
                enable_reflection=self._reflection,
                # Windows are extracted one after another so each one receives
                # the previous window's entries as deduplication context, and
                # sub-queries of one retrieval run in order too. The harness's
                # concurrency is whole episodes, each with its own store.
                enable_parallel_processing=False,
                max_parallel_workers=1,
                enable_parallel_retrieval=False,
                max_retrieval_workers=1,
            )

        # SimpleMemSystem loads a SentenceTransformer in its constructor and
        # hands it to the vector store and the retriever, so substituting the
        # class is what reaches every reference -- and skips loading a local
        # model the adapter never uses. The lock only spans wiring up the
        # objects, so concurrent episodes never wait on real work.
        with self._build_lock:
            original = simplemem_system.EmbeddingModel
            simplemem_system.EmbeddingModel = lambda *_a, **_kw: embedder
            try:
                system = build()
            finally:
                simplemem_system.EmbeddingModel = original
        meter_chat_completions(
            system.llm_client.client,
            meter=meter,
            gate=self._llm_gate,
            max_output_tokens=self._config.max_output_tokens,
            routing_context={"system": "simplemem", "episode_id": episode_id},
        )
        honor_thinking_config(
            system.llm_client.client,
            enabled=system.llm_client.enable_thinking,
            base_url=self._config.llm_base_url,
        )
        read_json_in_document_order(system.llm_client)
        enable_native_fts(system.vector_store)
        return system

    @staticmethod
    def _close_system(system: Any) -> None:
        store = getattr(system, "vector_store", None)
        database = getattr(store, "db", None) if store is not None else None
        close = getattr(database, "close", None)
        if callable(close):
            close()

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        from simplemem.core.models.memory_entry import Dialogue
        from simplemem.core.settings import settings

        # A repeated /add (a resumed run) must not stack a second copy of the
        # corpus, and it must report the full ingest cost again.
        self.registry.drop(slot)
        root = self._episode_root(slot.episode_id)
        digest = population_cache.fingerprint(
            memories,
            self._config,
            {
                "adapter": "simplemem-sequential-native-fts-v2",
                "chunk_chars": self._chunk_chars,
                "enable_thinking": bool(settings.ENABLE_THINKING),
            },
        )
        cached = population_cache.load(root, digest, slot.meter)
        if cached is not None and (root / "lancedb").exists():
            self.registry.store(slot)
            return cached
        slot.meter.reset()
        started = time.perf_counter()
        if root.exists():
            shutil.rmtree(root)
        system = self.registry.store(slot)
        dialogues = [
            Dialogue(
                dialogue_id=index,
                speaker=document["role"],
                content=document["content"],
                timestamp=document["created_at"] or None,
            )
            for index, document in enumerate(
                memory_turns(memories, max_chars=self._chunk_chars), start=1
            )
        ]
        failures: list[dict[str, Any]] = []
        record_extraction_failures(
            system,
            failures,
            fail_fast=metadata.get("benchmark") == "controlled-revisit",
        )
        report_window_progress(system, slot.progress)
        builder = system.memory_builder
        n_windows = window_count(
            len(dialogues), window=builder.window_size, step=builder.step_size
        )
        slot.progress.expect(n_windows, unit="window")
        # Upstream switches to its own parallel extraction above two windows'
        # worth of dialogue, which would both drop the dedup context and let
        # corpus size decide the extraction prompt. Parallel processing is off on
        # the builder, so this always takes the sequential path.
        system.add_dialogues(dialogues)
        system.finalize()
        detail = {
            "n_dialogues": len(dialogues),
            "n_windows": n_windows,
            "n_entries": len(system.get_all_memories()),
            "n_windows_failed": len(failures),
            "extraction_failed": bool(failures),
            "extraction_failures": failures,
        }
        if failures:
            if metadata.get("benchmark") == "controlled-revisit":
                raise RuntimeError(
                    f"SimpleMem failed to extract {len(failures)} windows; population is incomplete"
                )
            return detail
        return population_cache.save(
            root, digest, slot.meter, detail, time.perf_counter() - started
        )

    def retrieve(
        self, *, slot: EpisodeSlot, query: str, top_k: int
    ) -> list[dict[str, Any]]:
        system = self.registry.store(slot)
        if self._retrieval == "semantic":
            entries = system.vector_store.semantic_search(query, top_k=top_k)
        else:
            system.hybrid_retriever.semantic_top_k = top_k
            entries = system.hybrid_retriever.retrieve(query)
        found = []
        for entry in entries:
            record = entry.model_dump()
            found.append(
                {
                    "id": record.get("entry_id") or "",
                    "text": record.get("lossless_restatement") or "",
                    "created_at": record.get("timestamp") or "",
                    "metadata": {
                        key: record.get(key)
                        for key in (
                            "keywords",
                            "location",
                            "persons",
                            "entities",
                            "topic",
                        )
                    },
                }
            )
        return found

    def close(self) -> None:
        self.registry.close()


def main() -> None:
    parser = base_parser("bench participant adapter for SimpleMem")
    parser.add_argument(
        "--retrieval",
        choices=("hybrid", "semantic"),
        default="hybrid",
        help="hybrid runs SimpleMem's retrieval planning; semantic is vector-only",
    )
    parser.add_argument("--no-planning", action="store_true")
    parser.add_argument("--no-reflection", action="store_true")
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=1500,
        help="hard cap on one dialogue turn; a memory record is split per line "
        "first, since SimpleMem extracts over windows of 40 turns at a time",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = SimpleMemBackend(
        config,
        retrieval=args.retrieval,
        planning=not args.no_planning,
        reflection=not args.no_reflection,
        chunk_chars=args.chunk_chars,
    )
    print(
        f"simplemem adapter: llm={config.llm_model} base={config.llm_base_url} "
        f"embedding={config.embedding_model} bases={','.join(config.embedding_base_urls)} "
        f"llm_concurrency={config.llm_concurrency} "
        f"embedding_concurrency={config.embedding_concurrency} "
        f"retrieval={args.retrieval} "
        f"episode_cache={config.episode_cache} storage={config.storage}"
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
