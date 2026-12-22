from __future__ import annotations

from typing import Any

from .constants import SCHEMA_VERSION


def memory(
    ident: str,
    text: str,
    *,
    created_at: str = "",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": str(ident),
        "text": str(text),
        "created_at": str(created_at or ""),
        "metadata": metadata or {},
    }


def question(
    idx: str,
    text: str,
    *,
    gold_answers: list[str] | None = None,
    category: str = "",
    judge: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "idx": str(idx),
        "question": str(text),
        "gold_answers": [str(value) for value in (gold_answers or [])],
        "category": str(category or ""),
        "judge": judge or {},
        "metadata": metadata or {},
    }


def dataset(
    benchmark: str,
    episodes: list[dict[str, Any]],
    *,
    source: str,
    source_revision: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": benchmark,
        "source": source,
        "source_revision": source_revision,
        "episodes": episodes,
    }


def validate_dataset(value: dict[str, Any], expected_benchmark: str | None = None) -> dict[str, int]:
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {value.get('schema_version')!r}")
    benchmark = str(value.get("benchmark") or "")
    if expected_benchmark and benchmark != expected_benchmark:
        raise ValueError(f"expected {expected_benchmark}, got {benchmark}")
    episodes = value.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("episodes must be a list")
    episode_ids: set[str] = set()
    question_ids: set[str] = set()
    n_memories = 0
    for episode in episodes:
        episode_id = str(episode.get("episode_id") or "")
        if not episode_id or episode_id in episode_ids:
            raise ValueError(f"invalid/duplicate episode_id: {episode_id!r}")
        episode_ids.add(episode_id)
        memories = episode.get("memories")
        questions = episode.get("questions")
        if not isinstance(memories, list) or not isinstance(questions, list):
            raise ValueError(f"{episode_id}: memories/questions must be lists")
        n_memories += len(memories)
        for item in questions:
            idx = str(item.get("idx") or "")
            if not idx or idx in question_ids:
                raise ValueError(f"invalid/duplicate question idx: {idx!r}")
            question_ids.add(idx)
            if not str(item.get("question") or "").strip():
                raise ValueError(f"{idx}: empty question")
    return {
        "episodes": len(episode_ids),
        "memories": n_memories,
        "questions": len(question_ids),
    }
