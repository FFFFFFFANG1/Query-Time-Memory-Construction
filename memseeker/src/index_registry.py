"""SQLite catalog for immutable benchmark retrieval caches."""
from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class IndexRecord:
    benchmark: str
    episode_id: str
    corpus_key: str
    source_dir: Path
    index_dir: Path | None
    source_sha256: str
    n_parent_docs: int
    n_chunks: int
    status: str
    embedding_model: str
    embedding_dimension: int
    error: str
    updated_at: str


class IndexRegistry:
    """Thread-safe metadata registry; large retrieval arrays stay as files."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute("PRAGMA busy_timeout=60000")
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS indexes (
                    benchmark TEXT NOT NULL,
                    episode_id TEXT NOT NULL,
                    corpus_key TEXT NOT NULL UNIQUE,
                    source_dir TEXT NOT NULL,
                    index_dir TEXT,
                    source_sha256 TEXT NOT NULL,
                    n_parent_docs INTEGER NOT NULL,
                    n_chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    embedding_model TEXT NOT NULL DEFAULT '',
                    embedding_dimension INTEGER NOT NULL DEFAULT 0,
                    error TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (benchmark, episode_id)
                );
                CREATE INDEX IF NOT EXISTS indexes_status
                    ON indexes(status);
                """
            )
            self._db.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )
            self._db.commit()

    @staticmethod
    def _record(row: sqlite3.Row | None) -> IndexRecord | None:
        if row is None:
            return None
        index_dir = str(row["index_dir"] or "")
        return IndexRecord(
            benchmark=str(row["benchmark"]),
            episode_id=str(row["episode_id"]),
            corpus_key=str(row["corpus_key"]),
            source_dir=Path(row["source_dir"]),
            index_dir=Path(index_dir) if index_dir else None,
            source_sha256=str(row["source_sha256"]),
            n_parent_docs=int(row["n_parent_docs"]),
            n_chunks=int(row["n_chunks"]),
            status=str(row["status"]),
            embedding_model=str(row["embedding_model"]),
            embedding_dimension=int(row["embedding_dimension"]),
            error=str(row["error"]),
            updated_at=str(row["updated_at"]),
        )

    def get(self, benchmark: str, episode_id: str) -> IndexRecord | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM indexes WHERE benchmark=? AND episode_id=?",
                (str(benchmark), str(episode_id)),
            ).fetchone()
        return self._record(row)

    def get_by_key(self, corpus_key: str) -> IndexRecord | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM indexes WHERE corpus_key=?", (str(corpus_key),)
            ).fetchone()
        return self._record(row)

    def materialized(
        self,
        *,
        benchmark: str,
        episode_id: str,
        corpus_key: str,
        source_dir: str | Path,
        source_sha256: str,
        n_parent_docs: int,
    ) -> IndexRecord:
        """Register source data, invalidating later stages when it changes."""

        current = self.get(benchmark, episode_id)
        unchanged = bool(
            current
            and current.source_sha256 == source_sha256
            and current.n_parent_docs == int(n_parent_docs)
            and current.corpus_key == corpus_key
        )
        status = current.status if unchanged else "materialized"
        index_dir = str(current.index_dir) if unchanged and current.index_dir else ""
        n_chunks = current.n_chunks if unchanged else 0
        model = current.embedding_model if unchanged else ""
        dimension = current.embedding_dimension if unchanged else 0
        with self._lock:
            self._db.execute(
                """
                INSERT INTO indexes(
                    benchmark, episode_id, corpus_key, source_dir, index_dir,
                    source_sha256, n_parent_docs, n_chunks, status,
                    embedding_model, embedding_dimension, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                ON CONFLICT(benchmark, episode_id) DO UPDATE SET
                    corpus_key=excluded.corpus_key,
                    source_dir=excluded.source_dir,
                    index_dir=excluded.index_dir,
                    source_sha256=excluded.source_sha256,
                    n_parent_docs=excluded.n_parent_docs,
                    n_chunks=excluded.n_chunks,
                    status=excluded.status,
                    embedding_model=excluded.embedding_model,
                    embedding_dimension=excluded.embedding_dimension,
                    error='',
                    updated_at=excluded.updated_at
                """,
                (
                    str(benchmark), str(episode_id), str(corpus_key),
                    str(Path(source_dir).resolve()), index_dir, source_sha256,
                    int(n_parent_docs), n_chunks, status, model, dimension, _now(),
                ),
            )
            self._db.commit()
        record = self.get(benchmark, episode_id)
        assert record is not None
        return record

    def indexed(
        self,
        benchmark: str,
        episode_id: str,
        *,
        index_dir: str | Path,
        n_chunks: int,
    ) -> None:
        self._update(
            benchmark,
            episode_id,
            status="indexed",
            index_dir=str(Path(index_dir).resolve()),
            n_chunks=int(n_chunks),
            error="",
        )

    def ready(
        self,
        benchmark: str,
        episode_id: str,
        *,
        embedding_model: str,
        embedding_dimension: int,
    ) -> None:
        self._update(
            benchmark,
            episode_id,
            status="ready",
            embedding_model=str(embedding_model),
            embedding_dimension=int(embedding_dimension),
            error="",
        )

    def failed(self, benchmark: str, episode_id: str, error: BaseException | str) -> None:
        message = str(error).strip()
        self._update(
            benchmark,
            episode_id,
            status="error",
            error=message[-4000:],
        )

    def _update(self, benchmark: str, episode_id: str, **values: Any) -> None:
        allowed = {
            "index_dir", "n_chunks", "status", "embedding_model",
            "embedding_dimension", "error",
        }
        if not values or not set(values).issubset(allowed):
            raise ValueError(f"invalid registry fields: {sorted(values)}")
        values["updated_at"] = _now()
        assignments = ", ".join(f"{key}=?" for key in values)
        params = [*values.values(), str(benchmark), str(episode_id)]
        with self._lock:
            cursor = self._db.execute(
                f"UPDATE indexes SET {assignments} WHERE benchmark=? AND episode_id=?",
                params,
            )
            if cursor.rowcount != 1:
                raise KeyError(f"unknown index: {benchmark}/{episode_id}")
            self._db.commit()

    def status_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute(
                "SELECT status, COUNT(*) AS n FROM indexes GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["n"]) for row in rows}

    def all(self) -> list[IndexRecord]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM indexes ORDER BY benchmark, episode_id"
            ).fetchall()
        return [record for row in rows if (record := self._record(row)) is not None]

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "IndexRegistry":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


__all__ = ["IndexRecord", "IndexRegistry", "SCHEMA_VERSION"]
