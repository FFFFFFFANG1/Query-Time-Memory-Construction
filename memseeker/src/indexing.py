"""Persistent retrieval indexes over adaptive child chunks."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from .bm25 import LocalBM25, docs_fingerprint

from .chunking import AdaptiveChunkConfig, MixedChunkConfig, chunk_documents, corpus_chunk_config
from .corpus import write_retrieval_corpus_view
from .turns import turn_position
from .workspace import (
    corpus_workspace_dir,
    initialize_corpus_workspace,
    resolve_workspace_dir,
)


INDEXES_DIRNAME = "indexes"
INDEX_FORMAT = "memseeker_bm25"
INDEX_FORMAT_VERSION = 3
CHUNKS_FILENAME = "chunks.jsonl"
CORPUS_VIEW_DIRNAME = "corpus"
BM25_DIRNAME = "bm25"
META_FILENAME = "meta.json"
BM25_MARKER = "params.index.json"

_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


@dataclass(frozen=True)
class ChildIndexBundle:
    chunks: list[dict[str, Any]]
    bm25: LocalBM25
    index_dir: Path
    corpus_dir: Path
    rebuilt: bool


def tokenizer_name(tokenizer: Any = None) -> str:
    """Return a stable, filesystem-safe tokenizer identity."""

    if tokenizer is None:
        raw = "fallback_chars_per_3"
    else:
        raw = str(
            getattr(tokenizer, "name", None)
            or getattr(tokenizer, "name_or_path", None)
            or (
                f"{tokenizer.__class__.__module__}."
                f"{tokenizer.__class__.__qualname__}"
            )
        )
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._-") or "unknown"


def index_variant(
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any = None,
) -> str:
    """Name the on-disk format/configuration without source-dependent fields."""

    variant = (
        f"v{INDEX_FORMAT_VERSION}-{tokenizer_name(tokenizer)}"
        f"-t{chunk_config.target_tokens}"
        f"-n{chunk_config.min_tokens}"
        f"-x{chunk_config.max_tokens}"
        f"-o{chunk_config.overlap_tokens}"
    )
    if isinstance(chunk_config, MixedChunkConfig):
        variant += f"-turns{chunk_config.turns.target_tokens}"
    return variant


def child_index_dir(
    corpus_dir: Path,
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any = None,
    *,
    workspace_dir: str | Path | None = None,
) -> Path:
    return (
        corpus_workspace_dir(resolve_workspace_dir(workspace_dir), corpus_dir)
        / INDEXES_DIRNAME
        / index_variant(chunk_config, tokenizer)
    )


def _source_stat(source: Path) -> dict[str, int]:
    stat = source.stat()
    return {
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def _read_chunks(path: Path) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"invalid child chunk in {path}")
                chunks.append(item)
    return chunks


def _metadata_matches(
    metadata: dict[str, Any] | None,
    *,
    source_stat: dict[str, int],
    n_parent_docs: int,
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any,
) -> bool:
    if not metadata:
        return False
    return (
        metadata.get("format") == INDEX_FORMAT
        and metadata.get("format_version") == INDEX_FORMAT_VERSION
        and metadata.get("source", {}).get("size") == source_stat["size"]
        and metadata.get("source", {}).get("mtime_ns")
        == source_stat["mtime_ns"]
        and metadata.get("n_parent_docs") == n_parent_docs
        and metadata.get("chunking") == asdict(chunk_config)
        and metadata.get("tokenizer") == tokenizer_name(tokenizer)
        and isinstance(metadata.get("n_chunks"), int)
        and metadata.get("n_chunks", -1) >= 0
        and isinstance(metadata.get("docs_fingerprint"), str)
    )


def _load_valid_bundle(
    *,
    corpus_dir: Path,
    parent_docs: list[dict[str, Any]],
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any,
    workspace_dir: str | Path | None,
) -> ChildIndexBundle | None:
    source = corpus_dir / "corpus.jsonl"
    index_dir = child_index_dir(
        corpus_dir,
        chunk_config,
        tokenizer,
        workspace_dir=workspace_dir,
    )
    chunks_path = index_dir / CHUNKS_FILENAME
    corpus_view = index_dir / CORPUS_VIEW_DIRNAME
    bm25_dir = index_dir / BM25_DIRNAME
    if not (
        (bm25_dir / BM25_MARKER).is_file()
        and (index_dir / META_FILENAME).is_file()
        and chunks_path.is_file()
        and (corpus_view / "corpus.txt").is_file()
    ):
        return None
    source_stat = _source_stat(source)
    metadata = _read_json(index_dir / META_FILENAME)
    if not _metadata_matches(
        metadata,
        source_stat=source_stat,
        n_parent_docs=len(parent_docs),
        chunk_config=chunk_config,
        tokenizer=tokenizer,
    ):
        return None
    try:
        chunks = _read_chunks(chunks_path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if len(chunks) != metadata["n_chunks"]:
        return None
    # Flat custom records can use the same 512 target in both modes. Only
    # memory-mode gives them turn IDs and neighboring context.
    if chunks and parent_docs and (
        turn_position(chunks[0].get("parent_id")) != turn_position(parent_docs[0].get("id"))
    ):
        return None
    try:
        bm25 = LocalBM25(chunks, index_dir=bm25_dir)
        if chunks:
            bm25._ensure()
    except Exception:
        return None
    # LocalBM25 falls back to rebuilding a broken matrix. That fallback writes
    # its own minimal meta.json, so detect it and let this module perform a
    # complete atomic rebuild with child-index metadata.
    if not _metadata_matches(
        _read_json(index_dir / META_FILENAME),
        source_stat=source_stat,
        n_parent_docs=len(parent_docs),
        chunk_config=chunk_config,
        tokenizer=tokenizer,
    ):
        return None
    return ChildIndexBundle(
        chunks=chunks,
        bm25=bm25,
        index_dir=index_dir,
        corpus_dir=corpus_view,
        rebuilt=False,
    )


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def _process_lock(lock_path: Path) -> Iterator[None]:
    """Serialize builders across processes when fcntl is available."""

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        try:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        try:
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError):
                pass


def _write_chunks(path: Path, chunks: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def _replace_directory(temp_dir: Path, index_dir: Path) -> None:
    """Install a complete index while keeping the old one recoverable."""

    backup: Path | None = None
    if index_dir.exists():
        backup = index_dir.parent / (
            f".{index_dir.name}.old-{os.getpid()}-{uuid.uuid4().hex}"
        )
        os.replace(index_dir, backup)
    try:
        os.replace(temp_dir, index_dir)
    except Exception:
        if backup is not None and backup.exists() and not index_dir.exists():
            os.replace(backup, index_dir)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def _build_bundle(
    *,
    corpus_dir: Path,
    parent_docs: list[dict[str, Any]],
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any,
    workspace_dir: str | Path | None,
) -> ChildIndexBundle:
    source = corpus_dir / "corpus.jsonl"
    source_stat = _source_stat(source)
    source_sha256 = _sha256(source)
    index_dir = child_index_dir(
        corpus_dir,
        chunk_config,
        tokenizer,
        workspace_dir=workspace_dir,
    )
    index_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{index_dir.name}.tmp-",
            dir=index_dir.parent,
        )
    )
    try:
        chunks = chunk_documents(
            parent_docs,
            config=chunk_config,
            tokenizer=tokenizer,
        )
        _write_chunks(temp_dir / CHUNKS_FILENAME, chunks)
        write_retrieval_corpus_view(temp_dir / CORPUS_VIEW_DIRNAME, chunks)
        bm25 = LocalBM25(chunks, index_dir=temp_dir / BM25_DIRNAME)
        if chunks:
            bm25._ensure()
        if _source_stat(source) != source_stat or _sha256(source) != source_sha256:
            raise RuntimeError(f"source changed while building child index: {source}")
        metadata = {
            "format": INDEX_FORMAT,
            "format_version": INDEX_FORMAT_VERSION,
            "source": {
                "path": str(source.resolve()),
                **source_stat,
                "sha256": source_sha256,
            },
            "tokenizer": tokenizer_name(tokenizer),
            "chunking": asdict(chunk_config),
            "n_parent_docs": len(parent_docs),
            "n_chunks": len(chunks),
            "docs_fingerprint": docs_fingerprint(chunks),
            "chunks_jsonl": CHUNKS_FILENAME,
            "corpus_view": CORPUS_VIEW_DIRNAME,
            "bm25_index": BM25_DIRNAME,
        }
        (temp_dir / META_FILENAME).write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _replace_directory(temp_dir, index_dir)
    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)

    persisted_chunks = _read_chunks(index_dir / CHUNKS_FILENAME)
    persisted_bm25 = LocalBM25(
        persisted_chunks,
        index_dir=index_dir / BM25_DIRNAME,
    )
    if persisted_chunks:
        persisted_bm25._ensure()
    return ChildIndexBundle(
        chunks=persisted_chunks,
        bm25=persisted_bm25,
        index_dir=index_dir,
        corpus_dir=index_dir / CORPUS_VIEW_DIRNAME,
        rebuilt=True,
    )


def ensure_child_index(
    *,
    corpus_dir: Path,
    parent_docs: list[dict[str, Any]],
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any = None,
    force: bool = False,
    workspace_dir: str | Path | None = None,
) -> ChildIndexBundle:
    """Load a matching child index or atomically build that exact variant."""

    chunk_config = corpus_chunk_config(parent_docs, chunk_config)
    chunk_config.validate()
    corpus_dir = Path(corpus_dir).resolve()
    source = corpus_dir / "corpus.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"missing {source}")
    workspace_dir = resolve_workspace_dir(workspace_dir)
    initialize_corpus_workspace(workspace_dir, corpus_dir)
    index_dir = child_index_dir(
        corpus_dir,
        chunk_config,
        tokenizer,
        workspace_dir=workspace_dir,
    )

    if not force:
        loaded = _load_valid_bundle(
            corpus_dir=corpus_dir,
            parent_docs=parent_docs,
            chunk_config=chunk_config,
            tokenizer=tokenizer,
            workspace_dir=workspace_dir,
        )
        if loaded is not None:
            return loaded

    with _thread_lock(index_dir):
        with _process_lock(index_dir.parent / ".build.lock"):
            if not force:
                loaded = _load_valid_bundle(
                    corpus_dir=corpus_dir,
                    parent_docs=parent_docs,
                    chunk_config=chunk_config,
                    tokenizer=tokenizer,
                    workspace_dir=workspace_dir,
                )
                if loaded is not None:
                    return loaded
            return _build_bundle(
                corpus_dir=corpus_dir,
                parent_docs=parent_docs,
                chunk_config=chunk_config,
                tokenizer=tokenizer,
                workspace_dir=workspace_dir,
            )


def load_child_index(
    *,
    corpus_dir: Path,
    parent_docs: list[dict[str, Any]],
    chunk_config: AdaptiveChunkConfig,
    tokenizer: Any = None,
    workspace_dir: str | Path | None = None,
) -> ChildIndexBundle:
    """Load a complete child/BM25 cache without permitting an online rebuild."""

    chunk_config = corpus_chunk_config(parent_docs, chunk_config)
    chunk_config.validate()
    corpus_dir = Path(corpus_dir).resolve()
    loaded = _load_valid_bundle(
        corpus_dir=corpus_dir,
        parent_docs=parent_docs,
        chunk_config=chunk_config,
        tokenizer=tokenizer,
        workspace_dir=resolve_workspace_dir(workspace_dir),
    )
    if loaded is None:
        expected = child_index_dir(
            corpus_dir,
            chunk_config,
            tokenizer,
            workspace_dir=workspace_dir,
        )
        raise FileNotFoundError(f"missing or invalid prebuilt child index: {expected}")
    return loaded


__all__ = [
    "CHUNKS_FILENAME",
    "BM25_DIRNAME",
    "ChildIndexBundle",
    "CORPUS_VIEW_DIRNAME",
    "INDEXES_DIRNAME",
    "META_FILENAME",
    "child_index_dir",
    "ensure_child_index",
    "index_variant",
    "load_child_index",
    "tokenizer_name",
]
