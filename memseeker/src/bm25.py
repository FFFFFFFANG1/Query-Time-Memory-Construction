"""Persistent local BM25 retrieval and token accounting."""
from __future__ import annotations

import json
import hashlib
import re
import threading
from pathlib import Path
from typing import Any, Optional


TOKEN_RE = re.compile(r"[a-z0-9]+")
BM25_INDEX_DIRNAME = "bm25_index"
_BM25_CACHE: dict[tuple[str, str], "LocalBM25"] = {}
_BM25_CACHE_LOCK = threading.Lock()


def bm25_index_dir(corpus_dir: Path) -> Path:
    return Path(corpus_dir).resolve() / BM25_INDEX_DIRNAME


def docs_fingerprint(docs: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for doc in docs:
        for value in (doc.get("id"), doc.get("ref"), doc.get("contents")):
            encoded = str(value or "").encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _tokenize_docs(docs: list[dict[str, str]]) -> list[list[str]]:
    import Stemmer

    stemmer = Stemmer.Stemmer("english")
    return [
        stemmer.stemWords(
            TOKEN_RE.findall(str(doc.get("contents") or "").lower())
        )
        for doc in docs
    ]


def build_bm25_index(
    corpus_dir: Path,
    docs: Optional[list[dict[str, str]]] = None,
    *,
    force: bool = False,
) -> Path:
    """Build and persist the parent-record BM25 index."""
    import bm25s

    from .corpus import load_corpus_docs

    corpus_dir = Path(corpus_dir).resolve()
    index_dir = bm25_index_dir(corpus_dir)
    marker = index_dir / "params.index.json"
    if marker.exists() and not force:
        return index_dir
    if docs is None:
        docs = load_corpus_docs(corpus_dir)
    retriever = bm25s.BM25()
    retriever.index(_tokenize_docs(docs), show_progress=False)
    index_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(str(index_dir), corpus=None, show_progress=False)
    (index_dir / "meta.json").write_text(
        json.dumps(
            {
                "n_docs": len(docs),
                "docs_fingerprint": docs_fingerprint(docs),
                "corpus_jsonl": "corpus.jsonl",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return index_dir


class LocalBM25:
    """BM25 over a stable list of corpus records."""

    def __init__(
        self,
        docs: list[dict[str, str]],
        *,
        corpus_dir: Optional[Path] = None,
        index_dir: Optional[Path] = None,
    ):
        self.docs = docs
        self.corpus_dir = Path(corpus_dir).resolve() if corpus_dir else None
        self.index_dir = (
            Path(index_dir).resolve()
            if index_dir
            else (bm25_index_dir(self.corpus_dir) if self.corpus_dir else None)
        )
        self._ready = False
        self._retriever = None
        self._stemmer = None
        self._fingerprint = docs_fingerprint(docs)

    def _ensure(self) -> None:
        if self._ready:
            return
        import bm25s
        import Stemmer

        self._stemmer = Stemmer.Stemmer("english")
        loaded = False
        meta = None
        if self.index_dir is not None:
            try:
                meta = json.loads((self.index_dir / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                meta = None
        if (
            self.index_dir is not None
            and (self.index_dir / "params.index.json").exists()
            and isinstance(meta, dict)
            and meta.get("docs_fingerprint") == self._fingerprint
            and int(meta.get("n_docs", -1)) == len(self.docs)
        ):
            try:
                self._retriever = bm25s.BM25.load(
                    str(self.index_dir), load_corpus=False
                )
                loaded = True
            except Exception:
                loaded = False
        if not loaded:
            self._retriever = bm25s.BM25()
            self._retriever.index(_tokenize_docs(self.docs), show_progress=False)
            if self.index_dir is not None:
                self.index_dir.mkdir(parents=True, exist_ok=True)
                self._retriever.save(
                    str(self.index_dir), corpus=None, show_progress=False
                )
                (self.index_dir / "meta.json").write_text(
                    json.dumps(
                        {
                            "n_docs": len(self.docs),
                            "docs_fingerprint": self._fingerprint,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        self._ready = True

    def search(self, query: str, topk: int = 3) -> list[dict[str, Any]]:
        if not self.docs:
            return []
        self._ensure()
        assert self._retriever is not None and self._stemmer is not None
        query_tokens = self._stemmer.stemWords(
            TOKEN_RE.findall((query or "").lower())
        )
        count = min(max(1, topk), len(self.docs))
        try:
            results, scores = self._retriever.retrieve(
                [query_tokens], k=count, show_progress=False
            )
        except TypeError:
            results, scores = self._retriever.retrieve([query_tokens], k=count)
        hits: list[dict[str, Any]] = []
        for raw_index, score in zip(results[0].tolist(), scores[0].tolist()):
            index = int(raw_index)
            if not 0 <= index < len(self.docs):
                continue
            doc = self.docs[index]
            hits.append(
                {
                    "id": doc.get("id"),
                    "line": index + 1,
                    "contents": doc.get("contents"),
                    "score": float(score),
                }
            )
        return hits


def get_shared_bm25(corpus_dir: Path, docs: list[dict[str, str]]) -> LocalBM25:
    """Reuse one loaded parent-record index per corpus in this process."""
    key = (str(Path(corpus_dir).resolve()), docs_fingerprint(docs))
    with _BM25_CACHE_LOCK:
        cached = _BM25_CACHE.get(key)
        if cached is not None:
            return cached
        bm25 = LocalBM25(docs, corpus_dir=corpus_dir)
        bm25._ensure()
        _BM25_CACHE[key] = bm25
        return bm25


def count_tokens(text: str, tokenizer: Any = None) -> int:
    """Count tokens with a deterministic three-characters fallback."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            if hasattr(tokenizer, "encode"):
                return len(tokenizer.encode(text, add_special_tokens=False))
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])
        except Exception:
            pass
    return max(1, (len(text) + 2) // 3)


def _texts_payload(
    texts: list[str],
    *,
    ok: bool = True,
    method: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": ok}
    if method:
        payload["method"] = method
    for key, value in (extra or {}).items():
        if value is not None:
            payload[key] = value
    for index, text in enumerate(texts, start=1):
        payload[f"text_{index}"] = text
    return payload


__all__ = [
    "LocalBM25",
    "build_bm25_index",
    "count_tokens",
    "docs_fingerprint",
    "get_shared_bm25",
]
