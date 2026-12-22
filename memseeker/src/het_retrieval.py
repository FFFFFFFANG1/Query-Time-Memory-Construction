"""Claim-peak retrieval for the Hierarchical Evidence Tree (HET)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .bm25 import LocalBM25
from .claim_graph import ClaimNode
from .het_update import make_store, check_mode
from .embedding import LocalEmbeddingSearch, normalize_base_urls


DEFAULT_CLAIM_TOPK = 8
DEFAULT_RRF_K = 60


@dataclass(frozen=True)
class RRFHit:
    document_id: str
    line: int
    contents: str
    score: float
    source_ranks: dict[str, int]


class HybridRRFIndex:
    """Fuse one BM25 ranking and one dense ranking with unweighted RRF."""

    def __init__(
        self,
        docs: Sequence[dict[str, Any]],
        *,
        bm25: Any,
        embedding: Any,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.docs = list(docs)
        self.bm25 = bm25
        self.embedding = embedding
        self.rrf_k = max(1, int(rrf_k))

    def search(
        self,
        query: str,
        *,
        topk: int,
    ) -> list[RRFHit]:
        """Rank active claim documents by reciprocal rank fusion."""

        if not self.docs or topk <= 0:
            return []
        candidate_k = min(len(self.docs), max(int(topk) * 4, 20))
        sources = (
            ("bm25", self.bm25.search(query, topk=candidate_k)),
            ("dense", self.embedding.search(query, topk=candidate_k)),
        )
        fused: dict[int, dict[str, Any]] = {}
        for source_name, raw_hits in sources:
            filtered: list[tuple[int, str]] = []
            for raw_hit in raw_hits:
                try:
                    line = int(raw_hit.get("line"))
                except (TypeError, ValueError):
                    continue
                if not 1 <= line <= len(self.docs):
                    continue
                document_id = str(self.docs[line - 1].get("id") or line)
                filtered.append((line, document_id))

            for rank, (line, document_id) in enumerate(filtered, start=1):
                item = fused.setdefault(
                    line,
                    {
                        "document_id": document_id,
                        "line": line,
                        "contents": str(self.docs[line - 1].get("contents") or ""),
                        "score": 0.0,
                        "source_ranks": {},
                    },
                )
                item["score"] += 1.0 / (self.rrf_k + rank)
                item["source_ranks"][source_name] = rank

        ranked = sorted(
            fused.values(),
            key=lambda item: (-float(item["score"]), int(item["line"])),
        )[: int(topk)]
        return [RRFHit(**item) for item in ranked]


@dataclass(frozen=True)
class HETRetrievalResult:
    """Model-visible claim peaks plus backend ranking provenance."""

    query: str
    claim_hits: tuple[dict[str, Any], ...]
    mode: str = "static"

    @property
    def used(self) -> bool:
        return bool(self.claim_hits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "claim_hits": list(self.claim_hits),
            "n_returned": len(self.claim_hits),
        }

    def render(self) -> str:
        if not self.claim_hits:
            return ""
        blocks = ["## Claims"]
        for hit in self.claim_hits:
            # Claim text already contains the supporting raw citations.
            if self.mode == "temporal":
                label = hit["citation_id"]
                day = hit.get("claim_date")
                blocks.append(f"[{label}]" + (f" [{day}]" if day else ""))
            blocks.append(hit["text"])
        return "\n".join(blocks)


class HierarchicalEvidenceTreeMemory:
    """Load and hybrid-rank active grounded claim peaks for one corpus."""

    def __init__(
        self,
        *,
        graph_root: str | Path,
        corpus_id: str,
        embedding_base_urls: str | Iterable[str],
        embedding_model: str = "bge-m3",
        embedding_api_key: str = "EMPTY",
        embedding_batch_size: int = 32,
        embedding_timeout: float = 60.0,
        rrf_k: int = DEFAULT_RRF_K,
        mode: str = "static",
        claim_bm25: Any | None = None,
        claim_embedding: Any | None = None,
    ) -> None:
        self.mode = check_mode(mode)
        self.store = make_store(graph_root, corpus_id, mode)
        self.embedding_base_urls = normalize_base_urls(embedding_base_urls)
        if not self.embedding_base_urls and claim_embedding is None:
            raise ValueError("HET retrieval requires at least one embedding base URL")
        self.embedding_model = str(embedding_model or "bge-m3")
        self.embedding_api_key = str(embedding_api_key or "EMPTY")
        self.embedding_batch_size = max(1, int(embedding_batch_size))
        self.embedding_timeout = max(1.0, float(embedding_timeout))
        self.rrf_k = max(1, int(rrf_k))
        self.claim_bm25 = claim_bm25
        self.claim_embedding = claim_embedding

    def _eligible_claims(
        self,
        before_trajectory_order: int | None,
    ) -> list[ClaimNode]:
        if self.mode == "temporal":
            return self.store.load_claims(peaks_only=True, before_trajectory_order=before_trajectory_order)
        claims = self.store.load_claims(peaks_only=True)
        if before_trajectory_order is not None:
            claims = [
                claim
                for claim in claims
                if claim.trajectory_order < int(before_trajectory_order)
            ]
        return sorted(
            claims,
            key=lambda claim: (
                claim.trajectory_order,
                claim.iteration,
                claim.claim_id,
            ),
        )

    def retrieve(
        self,
        query: str,
        *,
        topk: int = DEFAULT_CLAIM_TOPK,
        before_trajectory_order: int | None = None,
    ) -> HETRetrievalResult:
        claims = self._eligible_claims(before_trajectory_order)
        if not claims or topk <= 0:
            return HETRetrievalResult(query=str(query), mode=self.mode, claim_hits=())

        docs = [
            {"id": claim.claim_id, "contents": claim.text}
            for claim in claims
        ]
        index_dir = self.store.root / "indexes" / "claim_peaks"
        sparse = self.claim_bm25 or LocalBM25(
            docs,
            index_dir=index_dir / "bm25",
        )
        dense = self.claim_embedding or LocalEmbeddingSearch(
            docs,
            corpus_dir=index_dir,
            base_urls=self.embedding_base_urls,
            model=self.embedding_model,
            api_key=self.embedding_api_key,
            batch_size=self.embedding_batch_size,
            timeout=self.embedding_timeout,
            require_cached=False,
        )
        ranked = HybridRRFIndex(
            docs,
            bm25=sparse,
            embedding=dense,
            rrf_k=self.rrf_k,
        ).search(str(query), topk=max(0, int(topk)))
        labels = self.store.citation_labels() if self.mode == "temporal" else {}
        by_id = {claim.claim_id: claim for claim in claims}
        hits: list[dict[str, Any]] = []
        for hit in ranked:
            claim = by_id.get(hit.document_id)
            if claim is None:
                continue
            temporal = {}
            if self.mode == "temporal":
                temporal["citation_id"] = labels[claim.claim_id]
                if claim.claim_date:
                    temporal["claim_date"] = claim.claim_date
            hits.append(
                {
                    "claim_id": claim.claim_id,
                    **temporal,
                    "text": claim.text,
                    "refs_snapshot": list(claim.refs),
                    "level": claim.level,
                    "rrf_score": hit.score,
                    "source_ranks": hit.source_ranks,
                    "provenance": {
                        "trajectory_id": claim.trajectory_id,
                        "trajectory_order": claim.trajectory_order,
                        "logical_id": claim.logical_id,
                        "version": claim.version,
                    },
                }
            )
        return HETRetrievalResult(query=str(query), mode=self.mode, claim_hits=tuple(hits))


__all__ = [
    "DEFAULT_CLAIM_TOPK",
    "DEFAULT_RRF_K",
    "HETRetrievalResult",
    "HierarchicalEvidenceTreeMemory",
]
