"""Frozen episode selection and source-clustered reporting for controlled revisit."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

_SCORING_CODE = {
    name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    for name in ("scoring.py", "prompts.py", "llm.py")
}

REVISIT = "controlled-revisit"
ORDERS = ("primary", "robustness_seed_43", "robustness_seed_44")
_DIALOGUE_SOURCES = {"lme", "locomo"}
_SOURCE_REF_KEYS = ("source_id", "message_index", "char_start", "char_end")


def memory_source_metadata(episode: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Expose dialogue spans to adapters without leaking gold-only metadata."""

    if episode.get("metadata", {}).get("source_benchmark") not in _DIALOGUE_SOURCES:
        return {}
    result = {}
    for memory in episode.get("memories", []):
        refs = []
        for ref in memory.get("metadata", {}).get("source_refs", []):
            sanitized = {key: ref[key] for key in _SOURCE_REF_KEYS if key in ref}
            if all(key in sanitized for key in ("message_index", "char_start", "char_end")):
                refs.append(sanitized)
        if refs:
            result[str(memory.get("id") or "")] = {
                "dialogue": True,
                "source_refs": refs,
            }
    return result


def ordered_questions(episode: dict[str, Any], order: str) -> list[dict[str, Any]]:
    questions = episode["questions"]
    ids = episode.get("metadata", {}).get("query_orders", {}).get(order)
    lookup = {str(q["idx"]): q for q in questions}
    if ids is None or len(ids) != len(lookup) or set(ids) != set(lookup):
        raise ValueError(f"invalid frozen query order {order}: {episode['episode_id']}")
    return [lookup[idx] for idx in ids]


def selection(args: Any) -> dict[str, list[str]]:
    from .io import load_dataset

    if args.random:
        raise ValueError("revisit uses frozen query orders; use --query-order")
    dataset = load_dataset(args.data_root / f"{REVISIT}.json")
    episodes = dataset["episodes"]
    requested = getattr(args, "episode", None)
    if requested:
        missing = set(requested) - {e["episode_id"] for e in episodes}
        if missing:
            raise ValueError(f"unknown revisit episodes: {sorted(missing)}")
        episodes = [e for e in episodes if e["episode_id"] in requested]
    elif args.format == "subset":
        # Small pilot consists of one complete episode per source, never prefixes.
        seen = set()
        chosen = []
        for episode in episodes:
            source = episode["metadata"]["source_benchmark"]
            if source not in seen:
                chosen.append(episode)
                seen.add(source)
        episodes = chosen
    return {
        REVISIT: [
            q["idx"]
            for e in episodes
            for q in ordered_questions(e, getattr(args, "query_order", "primary"))
        ]
    }


def summarize_revisit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Equal source-corpus weighting; cluster repeated variants in bootstrap."""
    import numpy as np

    episodes = defaultdict(list)
    for row in rows:
        episodes[str(row["episode_id"])].append(row)
    records = []
    for episode_id, values in episodes.items():
        first = values[0]
        records.append(
            {
                "episode_id": episode_id,
                "source": f"{first['source_benchmark']}::{first['source_episode_id']}",
                "source_benchmark": first["source_benchmark"],
                "cell_id": first["cell_id"],
                "n": len(values),
                "score": sum(float(v["score"]) for v in values) / len(values),
            }
        )
    clusters = defaultdict(list)
    for record in records:
        clusters[record["source"]].append(record["score"])
    means = np.array([sum(v) / len(v) for v in clusters.values()])
    ci = None
    if len(means) > 1:
        rng = np.random.default_rng(42)
        boot = rng.choice(means, size=(10000, len(means)), replace=True).mean(axis=1)
        ci = np.quantile(boot, [0.025, 0.975]).tolist()
    cells = {}
    for cell in sorted({r["cell_id"] for r in records}):
        values = [r for r in records if r["cell_id"] == cell]
        cells[cell] = {
            "episodes": len(values),
            "questions": sum(r["n"] for r in values),
            "episode_macro_score": sum(r["score"] for r in values) / len(values),
        }
    return {
        "episode_macro_score": sum(r["score"] for r in records) / max(1, len(records)),
        "source_macro_score": float(means.mean()) if len(means) else 0.0,
        "source_cluster_ci95": ci,
        "source_clusters": len(clusters),
        "episodes": records,
        "cells": cells,
    }


def score_contract(benchmark, episode, item, judge_model):
    """Identify the labels, scoring settings and judge behind a cached grade."""
    payload = {
        "version": 1,
        "benchmark": benchmark,
        "item": item,
        "episode_metadata": episode.get("metadata", {}),
        "judge_model": judge_model.model,
        "judge_base": str(getattr(judge_model, "base_url", "")),
        "scoring_code": _SCORING_CODE,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
