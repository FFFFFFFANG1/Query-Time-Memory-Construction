"""Read-only adapter from benchmark examples to prebuilt MemSeeker indexes."""
from __future__ import annotations

import json
import hashlib
import threading
from pathlib import Path
from typing import Any

from .chunking import benchmark_chunks, default_tokenizer
from .corpus import load_corpus_docs
from .modes import MEMORY_BENCHMARKS
from .turns import turn_position
from .embedding import corpus_fingerprint, embedding_index_dir
from .index_registry import IndexRecord, IndexRegistry
from .indexing import load_child_index


class BenchmarkIndexAdapter:
    """Resolve and validate cached indexes without ever constructing them."""

    def __init__(self, registry_path: str | Path, *, chunk_target: int = 1024) -> None:
        self.chunk_config = benchmark_chunks(chunk_target)
        self.registry_path = Path(registry_path).expanduser().resolve()
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"missing benchmark index registry: {self.registry_path}")
        self.workspace_dir = self.registry_path.parent
        self.registry = IndexRegistry(self.registry_path)
        self._validated: dict[tuple[str, str], IndexRecord] = {}
        self._lock = threading.Lock()

    def resolve(
        self,
        *,
        benchmark: str | None = None,
        episode_id: str | None = None,
        corpus_key: str | None = None,
        embedding_model: str = "bge-m3",
    ) -> IndexRecord:
        record = None
        if corpus_key:
            record = self.registry.get_by_key(str(corpus_key))
        if record is None and benchmark is not None and episode_id is not None:
            record = self.registry.get(str(benchmark), str(episode_id))
        identity = corpus_key or f"{benchmark}/{episode_id}"
        if record is None:
            raise KeyError(f"no prebuilt benchmark index registered for {identity}")
        if record.status != "ready":
            detail = f": {record.error}" if record.error else ""
            raise RuntimeError(f"benchmark index is {record.status} for {identity}{detail}")
        if record.embedding_model != str(embedding_model):
            raise RuntimeError(
                f"embedding model mismatch for {identity}: "
                f"cached={record.embedding_model}, requested={embedding_model}"
            )
        cache_key = (record.corpus_key, str(embedding_model))
        with self._lock:
            cached = self._validated.get(cache_key)
        if cached is not None and cached.updated_at == record.updated_at:
            return cached
        source_digest = hashlib.sha256(
            (record.source_dir / "corpus.jsonl").read_bytes()
        ).hexdigest()
        if source_digest != record.source_sha256:
            raise RuntimeError(f"source hash mismatch for {identity}")
        docs = load_corpus_docs(record.source_dir)
        if record.benchmark in MEMORY_BENCHMARKS and any(not turn_position(doc.get("id")) for doc in docs):
            raise ValueError(f"memory index is obsolete for {identity}; rebuild using memseeker.src.index_bench")
        bundle = load_child_index(
            corpus_dir=record.source_dir,
            parent_docs=docs,
            chunk_config=self.chunk_config,
            tokenizer=default_tokenizer(),
            workspace_dir=self.workspace_dir,
        )
        if record.index_dir is None or bundle.index_dir.resolve() != record.index_dir.resolve():
            raise RuntimeError(f"registered index path mismatch for {identity}")
        meta_path = embedding_index_dir(bundle.index_dir, embedding_model) / "meta.json"
        vectors_path = meta_path.with_name("vectors.npy")
        if not meta_path.is_file() or not vectors_path.is_file():
            raise FileNotFoundError(f"missing embedding cache for {identity}: {meta_path.parent}")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(f"invalid embedding metadata for {identity}") from exc
        if (
            meta.get("model") != str(embedding_model)
            or meta.get("corpus_fingerprint") != corpus_fingerprint(bundle.chunks)
            or int(meta.get("n_docs", -1)) != len(bundle.chunks)
        ):
            raise RuntimeError(f"embedding row count mismatch for {identity}")
        with self._lock:
            self._validated[cache_key] = record
        return record

    def resolve_example(
        self,
        example: dict[str, Any],
        *,
        embedding_model: str = "bge-m3",
    ) -> IndexRecord:
        return self.resolve(
            benchmark=example.get("benchmark"),
            episode_id=example.get("episode_id"),
            corpus_key=example.get("corpus_id") or example.get("corpus_key"),
            embedding_model=embedding_model,
        )

    def close(self) -> None:
        self.registry.close()


__all__ = ["BenchmarkIndexAdapter"]
