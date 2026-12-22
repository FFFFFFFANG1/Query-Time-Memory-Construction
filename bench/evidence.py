from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .constants import DATA_ROOT
from .io import load_dataset


def _native_evidence_ids(question: dict[str, Any]) -> list[str]:
    metadata = question.get("metadata") or {}
    values = metadata.get(
        "evidence_source_ids",
        metadata.get("evidence", metadata.get("answer_session_ids", [])),
    )
    if not isinstance(values, list):
        return []
    return [str(value) for value in values]


def audit_dataset(value: dict[str, Any]) -> dict[str, Any]:
    """Audit evaluator-only evidence references against normalized memories."""

    questions = 0
    questions_with_native = 0
    questions_with_refs = 0
    questions_with_supporting_refs = 0
    native_ids = 0
    refs = 0
    invalid_memory_refs = 0
    invalid_spans = 0
    unresolved_native_ids = 0
    provenance: Counter[str] = Counter()
    kinds: Counter[str] = Counter()

    for episode in value.get("episodes", []):
        memories = {
            str(memory.get("id")): memory for memory in episode.get("memories", [])
        }
        for question in episode.get("questions", []):
            questions += 1
            native = _native_evidence_ids(question)
            evidence_refs = (question.get("metadata") or {}).get("evidence_refs", [])
            if not isinstance(evidence_refs, list):
                evidence_refs = []
            if native:
                questions_with_native += 1
                native_ids += len(native)
            if evidence_refs:
                questions_with_refs += 1
                refs += len(evidence_refs)
                if any(
                    isinstance(ref, dict) and ref.get("kind") == "supporting"
                    for ref in evidence_refs
                ):
                    questions_with_supporting_refs += 1
            resolved_source_ids: set[str] = set()
            for ref in evidence_refs:
                if not isinstance(ref, dict):
                    invalid_memory_refs += 1
                    continue
                source_id = str(ref.get("source_id") or "")
                if source_id:
                    resolved_source_ids.add(source_id)
                parent_source_id = str(ref.get("parent_source_id") or "")
                if parent_source_id:
                    resolved_source_ids.add(parent_source_id)
                provenance[str(ref.get("provenance") or "unknown")] += 1
                kinds[str(ref.get("kind") or "unknown")] += 1
                memory_id = str(ref.get("memory_id") or "")
                memory = memories.get(memory_id)
                if memory is None:
                    invalid_memory_refs += 1
                    continue
                start = ref.get("char_start")
                end = ref.get("char_end")
                if start is None and end is None:
                    continue
                text = str(memory.get("text") or "")
                if (
                    not isinstance(start, int)
                    or not isinstance(end, int)
                    or start < 0
                    or end <= start
                    or end > len(text)
                ):
                    invalid_spans += 1
            unresolved_native_ids += len(set(native) - resolved_source_ids)

    return {
        "benchmark": str(value.get("benchmark") or ""),
        "questions": questions,
        "questions_with_native_evidence": questions_with_native,
        "questions_with_evidence_refs": questions_with_refs,
        "questions_with_supporting_refs": questions_with_supporting_refs,
        "question_coverage": questions_with_refs / questions if questions else 0.0,
        "supporting_question_coverage": (
            questions_with_supporting_refs / questions if questions else 0.0
        ),
        "native_evidence_ids": native_ids,
        "evidence_refs": refs,
        "unresolved_native_ids": unresolved_native_ids,
        "invalid_memory_refs": invalid_memory_refs,
        "invalid_spans": invalid_spans,
        "provenance": dict(sorted(provenance.items())),
        "kinds": dict(sorted(kinds.items())),
    }


def evidence_rows(value: dict[str, Any]):
    benchmark = str(value.get("benchmark") or "")
    for episode in value.get("episodes", []):
        episode_id = str(episode.get("episode_id") or "")
        for question in episode.get("questions", []):
            yield {
                "benchmark": benchmark,
                "episode_id": episode_id,
                "question_id": str(question.get("idx") or ""),
                "evidence_refs": (question.get("metadata") or {}).get(
                    "evidence_refs", []
                ),
            }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Audit normalized gold-evidence references"
    )
    parser.add_argument(
        "datasets",
        nargs="*",
        type=Path,
        help="normalized dataset JSON files (defaults to bench/data/*.json)",
    )
    parser.add_argument("--write-index", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    paths = args.datasets or sorted(
        path
        for path in DATA_ROOT.glob("*.json")
        if path.name not in {"fixed.json", "manifest.json"}
    )
    values = [load_dataset(path) for path in paths]
    audits = [audit_dataset(value) for value in values]
    print(json.dumps(audits, ensure_ascii=False, indent=2))
    if args.write_index:
        args.write_index.parent.mkdir(parents=True, exist_ok=True)
        with args.write_index.open("w", encoding="utf-8") as handle:
            for value in values:
                for row in evidence_rows(value):
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if args.strict and any(
        audit["unresolved_native_ids"]
        or audit["invalid_memory_refs"]
        or audit["invalid_spans"]
        for audit in audits
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
