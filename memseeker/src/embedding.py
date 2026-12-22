"""Line-level embedding retrieval for MemSeeker."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import sqlite3
import time
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from urllib.parse import urlparse
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Optional


# Ark returns a single vector per call. Bound fan-out across concurrent corpora.
_ARK_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="ark-embedding")
_INDEX_VERSION = 1
_CACHE_LIMIT = 32
_SHARED: "OrderedDict[tuple[str, str, str, tuple[str, ...], bool], LocalEmbeddingSearch]" = OrderedDict()
_SHARED_LOCK = threading.Lock()


def normalize_base_urls(values: str | Iterable[str] | None) -> tuple[str, ...]:
    """Normalize one or more OpenAI-compatible embedding base URLs."""
    if values is None:
        return ()
    if isinstance(values, str):
        raw = values.split(",")
    else:
        raw = [str(value) for value in values]
    return tuple(dict.fromkeys(value.strip().rstrip("/") for value in raw if value.strip()))


def corpus_fingerprint(docs: list[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for doc in docs:
        for value in (doc.get("id"), doc.get("contents")):
            encoded = str(value or "").encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return cleaned or "embedding"


def embedding_index_dir(corpus_dir: str | Path, model: str) -> Path:
    """Return the stable on-disk directory for one corpus/model pair."""

    return Path(corpus_dir).resolve() / "embedding_index" / _safe_component(model)


class LocalEmbeddingSearch:
    """Cosine retrieval over one embedding per corpus line, cached on disk."""

    def __init__(
        self,
        docs: list[dict[str, str]],
        *,
        corpus_dir: Path,
        base_urls: Iterable[str],
        model: str = "bge-m3",
        api_key: str = "EMPTY",
        batch_size: int = 32,
        timeout: float = 60.0,
        require_cached: bool = False,
    ) -> None:
        self.docs = docs
        self.corpus_dir = Path(corpus_dir).resolve()
        self.base_urls = normalize_base_urls(base_urls)
        if not self.base_urls:
            raise ValueError("embedding search requires at least one embedding base URL")
        self.model = str(model or "bge-m3")
        self.api_key = str(api_key or "EMPTY")
        self._ark = all(
            (urlparse(url).hostname or "").startswith("ark.")
            and (urlparse(url).hostname or "").endswith(".volces.com")
            for url in self.base_urls
        )
        self.batch_size = max(1, int(batch_size))
        self.timeout = max(1.0, float(timeout))
        self.require_cached = bool(require_cached)
        self._fingerprint = corpus_fingerprint(docs)
        self._vectors: Any = None
        self._clients: Optional[list[Any]] = None
        # Spread the first query for different corpora across local replicas;
        # later queries continue round-robin within the shared retriever.
        self._client_index = int(self._fingerprint[:8], 16) % len(self.base_urls)
        self._client_lock = threading.Lock()
        self._index_lock = threading.Lock()

        index_dir = embedding_index_dir(self.corpus_dir, self.model)
        self._vectors_path = index_dir / "vectors.npy"
        self._meta_path = index_dir / "meta.json"

    def _get_clients(self) -> list[Any]:
        if self._clients is None:
            from openai import OpenAI

            self._clients = [
                OpenAI(
                    api_key=self.api_key,
                    base_url=f"{base_url}/",
                    timeout=self.timeout,
                    max_retries=2 if self._ark else 1,
                )
                for base_url in self.base_urls
            ]
        return self._clients

    def _next_client(self) -> Any:
        clients = self._get_clients()
        with self._client_lock:
            client = clients[self._client_index % len(clients)]
            self._client_index += 1
        return client

    def _ark_vector(self, text: str) -> Any:
        import numpy as np

        for attempt in range(8):
            try:
                response = self._next_client().post(
                    "/embeddings/multimodal", cast_to=dict[str, Any],
                    body={"model": self.model, "input": [{"type": "text", "text": text}]},
                )
                break
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429 or attempt == 7:
                    raise
                time.sleep(min(60, 5 * 2**attempt) + random.uniform(0, 3))
        vector = np.asarray(response["data"]["embedding"], dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError("invalid Ark embedding")
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    def _ark_index(self, contents: list[str]) -> Any:
        """Checkpoint batches and reuse unchanged claim texts as HET grows."""
        import numpy as np

        path = self._vectors_path.with_name("texts.sqlite3")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._get_clients()
        rows = []
        with closing(sqlite3.connect(path, timeout=self.timeout)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors (hash BLOB PRIMARY KEY, data BLOB)")
            for start in range(0, len(contents), self.batch_size):
                texts = contents[start:start + self.batch_size]
                keys = [hashlib.sha256(t.encode()).digest() for t in texts]
                cached = {}
                for key in set(keys):
                    row = db.execute("SELECT data FROM vectors WHERE hash=?", (key,)).fetchone()
                    if row:
                        cached[key] = np.frombuffer(row[0], dtype=np.float32)
                missing = {k: t for k, t in zip(keys, texts) if t.strip() and k not in cached}
                if missing:
                    vectors = _ARK_POOL.map(self._ark_vector, missing.values())
                    added = dict(zip(missing, vectors))
                    with db:
                        db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                                       [(k, v.tobytes()) for k, v in added.items()])
                    cached.update(added)
                rows.extend(cached.get(k) for k in keys)
        # Keep row numbers aligned with the original corpus, including empty turns.
        example = next((row for row in rows if row is not None), None)
        if example is None:
            raise ValueError("cannot infer the embedding dimension of an entirely empty corpus")
        zero = np.zeros_like(example)
        return np.stack([row if row is not None else zero for row in rows])

    def _embed_batch(self, texts: list[str]) -> Any:
        import numpy as np

        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._ark:
            return np.stack([self._ark_vector(text) for text in texts])
        errors: list[str] = []
        response = None
        for _ in range(len(self.base_urls)):
            try:
                response = self._next_client().embeddings.create(
                    model=self.model,
                    input=texts,
                )
                break
            except Exception as exc:  # pragma: no cover - exact SDK exceptions vary
                errors.append(f"{type(exc).__name__}: {exc}")
        if response is None:
            raise RuntimeError(
                "all embedding endpoints failed; start "
                "memseeker/scripts/launch_bge_m3_4gpu.sh "
                "or configure --embedding_base_urls. "
                + " | ".join(errors)
            )
        ordered = sorted(response.data, key=lambda item: int(item.index))
        if len(ordered) != len(texts):
            raise RuntimeError(
                f"embedding endpoint returned {len(ordered)} vectors for {len(texts)} texts"
            )
        vectors = np.asarray([item.embedding for item in ordered], dtype=np.float32)
        if vectors.ndim != 2:
            raise RuntimeError("embedding endpoint returned malformed vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def _load_index(self) -> Any:
        import numpy as np

        if not self._meta_path.exists() or not self._vectors_path.exists():
            return None
        try:
            meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("version") != _INDEX_VERSION
                or meta.get("model") != self.model
                or meta.get("corpus_fingerprint") != self._fingerprint
                or int(meta.get("n_docs", -1)) != len(self.docs)
            ):
                return None
            # Registry-backed indexes are immutable. Map them read-only so
            # simultaneous experiment runs can share the same physical pages.
            vectors = np.load(
                self._vectors_path, allow_pickle=False,
                mmap_mode="r" if self.require_cached else None,
            )
        except (OSError, ValueError, json.JSONDecodeError, TypeError):
            return None
        if vectors.ndim != 2 or vectors.shape[0] != len(self.docs):
            return None
        return vectors.astype(np.float32, copy=False)

    def _save_index(self, vectors: Any) -> None:
        import numpy as np

        suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
        vectors_tmp = self._vectors_path.with_name(self._vectors_path.name + suffix)
        meta_tmp = self._meta_path.with_name(self._meta_path.name + suffix)
        try:
            self._vectors_path.parent.mkdir(parents=True, exist_ok=True)
            with vectors_tmp.open("wb") as stream:
                np.save(stream, vectors, allow_pickle=False)
            meta = {
                "version": _INDEX_VERSION,
                "model": self.model,
                "corpus_fingerprint": self._fingerprint,
                "n_docs": len(self.docs),
                "dimension": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
            }
            meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            os.replace(vectors_tmp, self._vectors_path)
            os.replace(meta_tmp, self._meta_path)
        except OSError:
            for path in (vectors_tmp, meta_tmp):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def _ensure_index(self) -> Any:
        import numpy as np

        if self._vectors is not None:
            return self._vectors
        with self._index_lock:
            if self._vectors is not None:
                return self._vectors
            vectors = self._load_index()
            if vectors is None:
                if self.require_cached:
                    raise FileNotFoundError(
                        f"missing or invalid embedding cache: {self._vectors_path.parent}"
                    )
                contents = [str(doc.get("contents") or "") for doc in self.docs]
                spans = [
                    contents[start : start + self.batch_size]
                    for start in range(0, len(contents), self.batch_size)
                ]
                if not spans:
                    vectors = np.empty((0, 0), dtype=np.float32)
                elif self._ark:
                    vectors = self._ark_index(contents)
                elif len(spans) == 1 or len(self.base_urls) <= 1:
                    batches = [self._embed_batch(span) for span in spans]
                    vectors = np.concatenate(batches, axis=0)
                else:
                    # Fan out corpus batches across embedding replicas.
                    from concurrent.futures import ThreadPoolExecutor, as_completed

                    workers = min(len(spans), max(1, len(self.base_urls)))
                    ordered: list[Any] = [None] * len(spans)
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = {
                            pool.submit(self._embed_batch, span): idx
                            for idx, span in enumerate(spans)
                        }
                        for fut in as_completed(futs):
                            ordered[futs[fut]] = fut.result()
                    vectors = np.concatenate(ordered, axis=0)
                self._save_index(vectors)
            self._vectors = vectors
        return self._vectors

    def ensure_index(self) -> tuple[int, int]:
        """Build/load corpus vectors and return (rows, dimensions)."""

        vectors = self._ensure_index()
        rows = int(vectors.shape[0]) if vectors.ndim == 2 else 0
        dimensions = int(vectors.shape[1]) if vectors.ndim == 2 and rows else 0
        return rows, dimensions

    def search(self, query: str, topk: int = 5) -> list[dict[str, Any]]:
        import numpy as np

        if not self.docs:
            return []
        vectors = self._ensure_index()
        query_vector = self._embed_batch([str(query or "")])[0]
        if vectors.shape[1] != query_vector.shape[0]:
            raise RuntimeError(
                f"embedding dimension mismatch: index={vectors.shape[1]} "
                f"query={query_vector.shape[0]}"
            )
        scores = vectors @ query_vector
        if self._ark:
            for index, doc in enumerate(self.docs):
                if not str(doc.get("contents") or "").strip():
                    scores[index] = -np.inf
        k = min(max(1, int(topk)), len(self.docs))
        if k == len(self.docs):
            ranked = np.argsort(scores)[::-1]
        else:
            candidates = np.argpartition(scores, -k)[-k:]
            ranked = candidates[np.argsort(scores[candidates])[::-1]]
        return [
            {
                "id": self.docs[int(index)].get("id"),
                "line": int(index) + 1,
                "contents": self.docs[int(index)].get("contents"),
                "score": float(scores[int(index)]),
            }
            for index in ranked[:k] if np.isfinite(scores[index])
        ]


def get_shared_embedding_search(
    corpus_dir: Path,
    docs: list[dict[str, str]],
    *,
    base_urls: Iterable[str],
    model: str,
    api_key: str = "EMPTY",
    batch_size: int = 32,
    timeout: float = 60.0,
    require_cached: bool = False,
) -> LocalEmbeddingSearch:
    """Return a bounded process-wide cache of line-level embedding retrievers."""
    normalized_urls = normalize_base_urls(base_urls)
    key = (
        str(Path(corpus_dir).resolve()),
        corpus_fingerprint(docs),
        str(model),
        normalized_urls,
        bool(require_cached),
    )
    with _SHARED_LOCK:
        cached = _SHARED.get(key)
        if cached is not None:
            _SHARED.move_to_end(key)
            return cached
        retriever = LocalEmbeddingSearch(
            docs,
            corpus_dir=corpus_dir,
            base_urls=normalized_urls,
            model=model,
            api_key=api_key,
            batch_size=batch_size,
            timeout=timeout,
            require_cached=require_cached,
        )
        _SHARED[key] = retriever
        while len(_SHARED) > _CACHE_LIMIT:
            _SHARED.popitem(last=False)
        return retriever


__all__ = [
    "LocalEmbeddingSearch",
    "corpus_fingerprint",
    "embedding_index_dir",
    "get_shared_embedding_search",
    "normalize_base_urls",
]
