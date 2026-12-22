"""Two-stage semantic deduplication for generated benchmark questions."""
from __future__ import annotations

import itertools
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from openai import OpenAI

from .env import BENCH_ENV, load_bench_env
from .prompts import QUERY_DEDUP_JUDGE
from .scoring import parse_json


class QueryEmbedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class QueryRecord:
    record_id: str
    question: str
    answer: str


@dataclass(frozen=True)
class _IndexedQuery:
    record: QueryRecord
    vector: tuple[float, ...]


def _normalized(vector: Sequence[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in vector)
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0:
        raise ValueError("embedding vector has zero norm")
    return tuple(value / norm for value in values)


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding vectors have different dimensions")
    return sum(a * b for a, b in zip(_normalized(left), _normalized(right)))


class OpenAIQueryEmbedder:
    """Small round-robin client for the benchmark's configured BGE-M3 service."""

    MAX_BATCH = 64

    def __init__(
        self,
        *,
        model: str,
        base_urls: Sequence[str],
        api_key: str,
        timeout: float = 180.0,
    ) -> None:
        urls = tuple(
            str(value).strip().rstrip("/")
            for value in base_urls
            if str(value).strip()
        )
        if not urls:
            raise RuntimeError("semantic dedup requires EMBEDDING_BASE in bench/.env")
        self.model = model
        self._clients = [
            OpenAI(api_key=api_key or "EMPTY", base_url=url, timeout=timeout)
            for url in urls
        ]
        self._cycle = itertools.cycle(range(len(self._clients)))
        self._pick_lock = threading.Lock()

    @classmethod
    def from_bench_env(cls, path: Path = BENCH_ENV) -> "OpenAIQueryEmbedder":
        config = load_bench_env(path).embedding
        return cls(
            model=config.model,
            base_urls=tuple(
                value.strip()
                for value in config.base_url.split(",")
                if value.strip()
            ),
            api_key=config.api_key,
        )

    def _next_client(self) -> Any:
        with self._pick_lock:
            return self._clients[next(self._cycle)]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [str(text or "").replace("\n", " ").strip() or " " for text in texts]
        result: list[list[float]] = []
        for start in range(0, len(cleaned), self.MAX_BATCH):
            error: Exception | None = None
            for _ in self._clients:
                try:
                    response = self._next_client().embeddings.create(
                        input=cleaned[start : start + self.MAX_BATCH],
                        model=self.model,
                        encoding_format="float",
                    )
                    break
                except Exception as exc:
                    error = exc
            else:
                raise RuntimeError("all embedding endpoints failed") from error
            ordered = sorted(response.data, key=lambda item: item.index)
            result.extend(list(item.embedding) for item in ordered)
        if len(result) != len(cleaned):
            raise RuntimeError(
                f"embedding endpoint returned {len(result)} vectors for {len(cleaned)} queries"
            )
        return result


class SemanticQueryDeduplicator:
    """Use embeddings for candidate recall and an LLM for duplicate decisions.

    Each episode owns a lock. The check and accepted-query insertion are atomic,
    so two concurrently generated questions cannot both pass before seeing each
    other. Embedding similarity never rejects a question by itself.
    """

    def __init__(
        self,
        *,
        embedder: QueryEmbedder,
        judge: Any,
        threshold: float = 0.75,
    ) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("dedup threshold must be between -1 and 1")
        self.embedder = embedder
        self.judge = judge
        self.threshold = float(threshold)
        self._episodes: dict[str, list[_IndexedQuery]] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._state_lock = threading.Lock()
        self._judge_lock = threading.Lock()

    def _episode_lock(self, episode_id: str) -> threading.Lock:
        with self._state_lock:
            return self._locks.setdefault(episode_id, threading.Lock())

    def seed_episode(self, episode_id: str, records: Iterable[QueryRecord]) -> None:
        rows = list(records)
        if not rows:
            return
        lock = self._episode_lock(episode_id)
        with lock:
            indexed = self._episodes.setdefault(episode_id, [])
            known = {item.record.record_id for item in indexed}
            fresh = [row for row in rows if row.record_id not in known]
            if not fresh:
                return
            vectors = self.embedder.embed([row.question for row in fresh])
            indexed.extend(
                _IndexedQuery(record=row, vector=_normalized(vector))
                for row, vector in zip(fresh, vectors)
            )

    def _judge_pair(
        self,
        prior: QueryRecord,
        candidate: QueryRecord,
        similarity: float,
    ) -> dict[str, Any]:
        with self._judge_lock:
            raw = self.judge.complete(
                prompt=QUERY_DEDUP_JUDGE.format(
                    question_a=prior.question,
                    answer_a=prior.answer,
                    question_b=candidate.question,
                    answer_b=candidate.answer,
                ),
                system="",
                max_tokens=300,
            )
            usage = dict(getattr(self.judge, "last_usage", {}))
            latency = float(getattr(self.judge, "last_latency_s", 0.0))
        parsed = parse_json(raw)
        label = str(parsed.get("label") or "").upper()
        if label not in {"DUPLICATE", "DISTINCT"}:
            raise ValueError(f"dedup judge returned invalid label {label!r}")
        return {
            "record_id": prior.record_id,
            "similarity": similarity,
            "label": label,
            "reason": str(parsed.get("reason") or "").strip(),
            "judge_usage": usage,
            "judge_latency_s": latency,
        }

    def audit_episode(self, episode_id: str) -> dict[str, Any]:
        """Audit pre-existing native/resumed rows before accepting new rows."""

        lock = self._episode_lock(episode_id)
        with lock:
            indexed = self._episodes.get(episode_id, [])
            candidates = 0
            comparisons = []
            for left_index, left in enumerate(indexed):
                for right in indexed[left_index + 1 :]:
                    similarity = sum(a * b for a, b in zip(left.vector, right.vector))
                    if similarity < self.threshold:
                        continue
                    candidates += 1
                    verdict = self._judge_pair(left.record, right.record, similarity)
                    verdict["candidate_record_id"] = right.record.record_id
                    comparisons.append(verdict)
            duplicates = [row for row in comparisons if row["label"] == "DUPLICATE"]
            return {
                "episode_id": episode_id,
                "indexed_queries": len(indexed),
                "embedding_candidates": candidates,
                "comparisons": comparisons,
                "duplicates": duplicates,
            }

    def filter_batch(
        self, episode_id: str, records: Sequence[QueryRecord]
    ) -> dict[str, dict[str, Any]]:
        """Judge one generation round jointly and atomically commit its survivors."""

        rows = sorted(records, key=lambda row: row.record_id)
        record_ids = [row.record_id for row in rows]
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("dedup batch contains duplicate record IDs")
        if not rows:
            return {}

        lock = self._episode_lock(episode_id)
        with lock:
            indexed = self._episodes.setdefault(episode_id, [])
            known = {item.record.record_id for item in indexed}
            collision = sorted(known & set(record_ids))
            if collision:
                raise ValueError(f"dedup batch IDs already indexed: {collision}")

            vectors = self.embedder.embed([row.question for row in rows])
            fresh = [
                _IndexedQuery(record=row, vector=_normalized(vector))
                for row, vector in zip(rows, vectors)
            ]
            comparisons: dict[str, list[dict[str, Any]]] = {
                row.record_id: [] for row in rows
            }
            nearest: dict[str, float | None] = {
                row.record_id: None for row in rows
            }
            conflicts: dict[str, set[str]] = {
                row.record_id: set() for row in rows
            }
            questions = {
                item.record.record_id: item.record.question
                for item in [*indexed, *fresh]
            }

            def consider(left: _IndexedQuery, right: _IndexedQuery) -> None:
                similarity = sum(a * b for a, b in zip(left.vector, right.vector))
                for item in (left, right):
                    if item.record.record_id in nearest:
                        previous = nearest[item.record.record_id]
                        nearest[item.record.record_id] = (
                            similarity if previous is None else max(previous, similarity)
                        )
                if similarity < self.threshold:
                    return
                verdict = self._judge_pair(left.record, right.record, similarity)
                pair = {
                    "left_record_id": left.record.record_id,
                    "right_record_id": right.record.record_id,
                    "similarity": similarity,
                    "label": verdict["label"],
                    "reason": verdict["reason"],
                    "judge_usage": verdict["judge_usage"],
                    "judge_latency_s": verdict["judge_latency_s"],
                }
                for item in (left, right):
                    if item.record.record_id in comparisons:
                        comparisons[item.record.record_id].append(pair)
                if verdict["label"] == "DUPLICATE":
                    if right.record.record_id in conflicts:
                        conflicts[right.record.record_id].add(left.record.record_id)
                    if left.record.record_id in conflicts:
                        conflicts[left.record.record_id].add(right.record.record_id)

            for candidate in fresh:
                for prior in indexed:
                    consider(prior, candidate)
            for left_index, left in enumerate(fresh):
                for right in fresh[left_index + 1 :]:
                    consider(left, right)

            accepted: set[str] = set()
            decisions: dict[str, dict[str, Any]] = {}
            for item in fresh:
                row_id = item.record.record_id
                blockers = conflicts[row_id]
                prior_blockers = blockers & known
                accepted_blockers = blockers & accepted
                duplicate_of = ""
                if prior_blockers:
                    duplicate_of = sorted(prior_blockers)[0]
                elif accepted_blockers:
                    duplicate_of = sorted(accepted_blockers)[0]
                else:
                    accepted.add(row_id)
                decisions[row_id] = {
                    "accepted": not duplicate_of,
                    "threshold": self.threshold,
                    "indexed_queries": len(indexed),
                    "nearest_similarity": nearest[row_id],
                    "embedding_candidates": len(comparisons[row_id]),
                    "comparisons": comparisons[row_id],
                    "duplicate_of": duplicate_of or None,
                    "duplicate_question": questions.get(duplicate_of) or None,
                }

            indexed.extend(item for item in fresh if item.record.record_id in accepted)
            return decisions

    def check_and_commit(
        self, episode_id: str, record: QueryRecord
    ) -> dict[str, Any]:
        lock = self._episode_lock(episode_id)
        with lock:
            vector = _normalized(self.embedder.embed([record.question])[0])
            indexed = self._episodes.setdefault(episode_id, [])
            similarities = sorted(
                (
                    (sum(a * b for a, b in zip(vector, item.vector)), item)
                    for item in indexed
                ),
                key=lambda value: value[0],
                reverse=True,
            )
            suspects = [row for row in similarities if row[0] >= self.threshold]
            comparisons = []
            duplicate_of = ""
            duplicate_question = ""
            for similarity, prior in suspects:
                comparison = self._judge_pair(prior.record, record, similarity)
                comparisons.append(comparison)
                if comparison["label"] == "DUPLICATE":
                    duplicate_of = prior.record.record_id
                    duplicate_question = prior.record.question
                    break

            accepted = not duplicate_of
            if accepted:
                indexed.append(_IndexedQuery(record=record, vector=vector))
            return {
                "accepted": accepted,
                "threshold": self.threshold,
                "indexed_queries": len(indexed) - (1 if accepted else 0),
                "nearest_similarity": similarities[0][0] if similarities else None,
                "embedding_candidates": len(suspects),
                "comparisons": comparisons,
                "duplicate_of": duplicate_of or None,
                "duplicate_question": duplicate_question or None,
            }
