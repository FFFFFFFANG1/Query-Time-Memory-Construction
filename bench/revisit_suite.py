"""Assemble and validate the frozen four-source controlled-revisit suite."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .constants import DATA_ROOT
from .io import dump_json, load_dataset, recover_jsonl
from .revisit import (
    DATASET_FILES,
    _default_sidecars,
    attach_sidecar_evidence,
    load_evidence_sidecars,
    profile_episode,
    revisit_metrics,
)
from .revisit_generate import latest_task_rows


SPLIT_NAMES = {
    "lme": "lme-revisit.json",
    "locomo": "locomo-revisit.json",
    "ama": "ama-revisit.json",
    "hotpot": "hotpotqa-revisit.json",
}
JUDGE_TYPES = {
    "lme": "aml_binary",
    "locomo": "aml_binary",
    "ama": "ama_official",
}
SPACE = re.compile(r"\s+")


def _question_id(question: dict[str, Any]) -> str:
    return str(question.get("idx") or question.get("question_id") or "")


def _normalized_question(text: str) -> str:
    return SPACE.sub(" ", str(text or "")).strip().casefold()


def _deterministic_order(ids: Iterable[str], *, episode_id: str, seed: int) -> list[str]:
    return sorted(
        (str(value) for value in ids),
        key=lambda value: hashlib.sha256(
            f"{seed}:{episode_id}:{value}".encode("utf-8")
        ).hexdigest(),
    )


def _latest_generated(path: Path) -> dict[str, dict[str, Any]]:
    rows, _ = recover_jsonl(path)
    return latest_task_rows(rows)


def _generated_evidence_refs(row: dict[str, Any]) -> list[dict[str, Any]]:
    refs = []
    for value in row.get("evidence_refs", []):
        atom_id = str(value.get("atom_id") or "")
        refs.append(
            {
                "source_id": atom_id,
                "atom_id": atom_id,
                "raw_node_id": str(value.get("raw_node_id") or ""),
                "memory_id": str(value.get("memory_id") or ""),
                "token_start": value.get("local_token_start"),
                "token_end": value.get("local_token_end"),
                "global_token_start": value.get("global_token_start"),
                "global_token_end": value.get("global_token_end"),
                "block_ids_5k": [value.get("window_id")],
                "kind": "supporting",
                "provenance": "generated_pro_verified",
                "text_sha256": value.get("text_sha256"),
            }
        )
    return refs


def _generated_question(
    benchmark: str,
    assignment_stem: str,
    slot: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any]:
    slot_id = str(slot.get("slot_id") or "")
    return {
        "idx": f"{assignment_stem}:{slot_id}",
        "question": str(row.get("question") or ""),
        "gold_answers": [str(row.get("answer") or "")],
        "category": str(row.get("reasoning_type") or "generated"),
        "judge": {"type": JUDGE_TYPES[benchmark]},
        "metadata": {
            "evidence_refs": _generated_evidence_refs(row),
            "evidence_atom_ids": list(slot.get("evidence_atom_ids") or []),
            "evidence_node_ids": list(slot.get("evidence_node_ids") or []),
            "generation_task_id": str(row.get("task_id") or ""),
            "generated_variant": True,
            "hard_negative": str(row.get("hard_negative") or ""),
            "semantic_dedup_gate": row.get("semantic_dedup_gate"),
        },
    }


def _original_question(
    assignment_stem: str,
    ordinal: int,
    source: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    value = copy.deepcopy(source)
    source_question_id = _question_id(source)
    value["idx"] = f"{assignment_stem}:q{ordinal:03d}"
    metadata = dict(value.get("metadata") or {})
    metadata.update(
        {
            "source_question_id": source_question_id,
            "evidence_atom_ids": list(profile.get("evidence_atom_ids") or []),
            "evidence_node_ids": list(profile.get("evidence_node_ids") or []),
            "generated_variant": False,
        }
    )
    value["metadata"] = metadata
    return value


def _assert_episode_questions(episode: dict[str, Any], expected: int) -> None:
    questions = list(episode.get("questions", []))
    if len(questions) != expected:
        raise ValueError(
            f"{episode.get('episode_id')}: expected {expected} questions, "
            f"found {len(questions)}"
        )
    seen: dict[str, str] = {}
    for question in questions:
        text = str(question.get("question") or "").strip()
        answers = question.get("gold_answers") or []
        refs = (question.get("metadata") or {}).get("evidence_refs") or []
        if not text or not answers or not refs:
            raise ValueError(
                f"{episode.get('episode_id')}/{_question_id(question)}: "
                "missing question, answer, or gold evidence"
            )
        normalized = _normalized_question(text)
        if normalized in seen:
            raise ValueError(
                f"{episode.get('episode_id')}: exact duplicate questions "
                f"{seen[normalized]} and {_question_id(question)}"
            )
        seen[normalized] = _question_id(question)


def _validate_metrics(
    benchmark: str,
    episode: dict[str, Any],
    assignment: dict[str, Any],
) -> dict[str, Any]:
    if benchmark == "hotpot":
        evidence_sets = [
            list(slot.get("evidence_atom_ids") or [])
            for slot in assignment.get("question_slots", [])
        ]
        atoms = {
            str(atom.get("atom_id") or ""): atom
            for atom in assignment.get("selected_evidence_atoms", [])
        }
        realized = revisit_metrics(
            evidence_sets,
            {
                atom_id: int(atom.get("window_id") or 0)
                for atom_id, atom in atoms.items()
            },
            num_windows=int(assignment["windows_5k"]),
            unit_parents={
                atom_id: str(atom.get("raw_node_id") or "")
                for atom_id, atom in atoms.items()
            },
        )
    else:
        profile = profile_episode(benchmark, episode)
        realized = profile["supported_question_metrics"]
    expected = assignment["realized"]
    for key in ("questions", "windows"):
        if int(realized[key]) != int(expected[key]):
            raise ValueError(
                f"{episode['episode_id']}: {key} changed during final assembly"
            )
    for key in ("concentration", "evidence_overlap"):
        if abs(float(realized[key]) - float(expected[key])) > 1e-9:
            raise ValueError(
                f"{episode['episode_id']}: {key} changed during final assembly "
                f"({realized[key]} != {expected[key]})"
            )
    return realized


def build_suite(
    *,
    plan: dict[str, Any],
    assignment_dir: Path,
    generated_dir: Path,
    data_root: Path,
    hotpot_path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    source_datasets = {
        benchmark: load_dataset(data_root / DATASET_FILES[benchmark])
        for benchmark in ("lme", "locomo", "ama")
    }
    source_lookup = {
        (benchmark, str(episode.get("episode_id") or "")): episode
        for benchmark, dataset in source_datasets.items()
        for episode in dataset.get("episodes", [])
    }
    sidecars = {
        benchmark: load_evidence_sidecars(_default_sidecars(data_root, benchmark))
        for benchmark in source_datasets
    }
    hotpot = load_dataset(hotpot_path)
    hotpot_lookup = {
        str(episode.get("episode_id") or ""): episode
        for episode in hotpot.get("episodes", [])
    }
    generated = {
        benchmark: _latest_generated(generated_dir / f"{benchmark}.jsonl")
        for benchmark in ("lme", "locomo", "ama")
    }
    splits: dict[str, list[dict[str, Any]]] = {
        benchmark: [] for benchmark in ("lme", "locomo", "ama", "hotpot")
    }

    for slot_index, slot in enumerate(plan.get("slots", [])):
        benchmark = str(slot.get("benchmark") or "")
        assignment_name = str(slot.get("assignment_file") or "")
        if not assignment_name:
            raise ValueError(f"slot {slot_index}: no assignment_file")
        assignment_path = assignment_dir / assignment_name
        if not assignment_path.exists():
            raise ValueError(f"slot {slot_index}: missing {assignment_path}")
        assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
        expected = int(slot.get("target_questions") or 0)

        if benchmark == "hotpot":
            source_id = str(slot.get("source_episode_id") or "")
            if source_id not in hotpot_lookup:
                raise ValueError(f"slot {slot_index}: missing Hotpot episode {source_id}")
            episode = copy.deepcopy(hotpot_lookup[source_id])
            slots_by_question = {
                str(value.get("question_id") or ""): value
                for value in assignment.get("question_slots", [])
            }
            for question in episode.get("questions", []):
                question_id = _question_id(question)
                question_slot = slots_by_question.get(question_id)
                if question_slot is None:
                    raise ValueError(
                        f"{assignment_name}: no evidence slot for {question_id}"
                    )
                metadata = dict(question.get("metadata") or {})
                metadata["evidence_atom_ids"] = list(
                    question_slot.get("evidence_atom_ids") or []
                )
                metadata["evidence_node_ids"] = list(
                    question_slot.get("evidence_node_ids") or []
                )
                question["metadata"] = metadata
        else:
            source_id = str(slot.get("source_episode_id") or "")
            source = source_lookup[(benchmark, source_id)]
            source = attach_sidecar_evidence(source, sidecars[benchmark])
            by_question = {
                _question_id(question): question
                for question in source.get("questions", [])
            }
            assignment_stem = assignment_path.stem
            if assignment.get("question_source") == "original":
                questions = []
                for ordinal, profile in enumerate(assignment.get("questions", []), 1):
                    question_id = str(profile.get("question_id") or "")
                    if question_id not in by_question:
                        raise ValueError(
                            f"{assignment_name}: missing source question {question_id}"
                        )
                    questions.append(
                        _original_question(
                            assignment_stem, ordinal, by_question[question_id], profile
                        )
                    )
            elif assignment.get("question_source") == "generated":
                questions = []
                latest = generated.get(benchmark, {})
                for question_slot in assignment.get("question_slots", []):
                    task_id = f"{assignment_stem}:{question_slot.get('slot_id', '')}"
                    row = latest.get(task_id)
                    if row is None or row.get("status") != "verified":
                        raise ValueError(f"{assignment_name}: unverified task {task_id}")
                    evidence_revision = len(
                        question_slot.get("evidence_repair_history") or []
                    )
                    if int(row.get("evidence_revision") or 0) != evidence_revision:
                        raise ValueError(
                            f"{assignment_name}: stale evidence revision for {task_id}"
                        )
                    gate = row.get("semantic_dedup_gate") or {}
                    if gate.get("accepted") is not True:
                        raise ValueError(f"{assignment_name}: dedup gate failed for {task_id}")
                    questions.append(
                        _generated_question(
                            benchmark, assignment_stem, question_slot, row
                        )
                    )
            else:
                raise ValueError(
                    f"{assignment_name}: unsupported question_source "
                    f"{assignment.get('question_source')!r}"
                )
            episode = {
                "episode_id": assignment_stem,
                "memories": copy.deepcopy(source.get("memories", [])),
                "questions": questions,
            }

        _assert_episode_questions(episode, expected)
        realized = _validate_metrics(benchmark, episode, assignment)
        metadata = dict(episode.get("metadata") or {})
        question_ids = [_question_id(question) for question in episode["questions"]]
        metadata.update(
            {
                "controlled_revisit": True,
                "source_benchmark": benchmark,
                "source_episode_id": str(slot.get("source_episode_id") or ""),
                "assignment_file": assignment_name,
                "cell_id": str(slot.get("cell_id") or ""),
                "intensity_level": str(slot.get("intensity") or ""),
                "concentration_level": str(slot.get("concentration") or ""),
                "overlap_level": str(slot.get("overlap") or ""),
                "realized": realized,
                "query_orders": {
                    "primary": question_ids,
                    "robustness_seed_43": _deterministic_order(
                        question_ids, episode_id=str(episode["episode_id"]), seed=43
                    ),
                    "robustness_seed_44": _deterministic_order(
                        question_ids, episode_id=str(episode["episode_id"]), seed=44
                    ),
                },
            }
        )
        episode["metadata"] = metadata
        splits[benchmark].append(episode)

    split_datasets = {
        benchmark: {
            "schema_version": 1,
            "benchmark": SPLIT_NAMES[benchmark].removesuffix(".json"),
            "status": "frozen",
            "episodes": episodes,
        }
        for benchmark, episodes in splits.items()
    }
    counts = {
        benchmark: {
            "episodes": len(dataset["episodes"]),
            "questions": sum(
                len(episode.get("questions", [])) for episode in dataset["episodes"]
            ),
        }
        for benchmark, dataset in split_datasets.items()
    }
    all_episodes = [
        episode
        for benchmark in ("lme", "locomo", "ama", "hotpot")
        for episode in split_datasets[benchmark]["episodes"]
    ]
    suite = {
        "schema_version": 1,
        "benchmark": "controlled-revisit",
        "status": "frozen",
        "episode_variants": len(all_episodes),
        "questions": sum(len(episode["questions"]) for episode in all_episodes),
        "composition": counts,
        "query_order_protocol": {
            "primary": "materialized assignment order",
            "robustness_seeds": [43, 44],
        },
        "episodes": all_episodes,
    }
    if suite["episode_variants"] != 54 or suite["questions"] != 505:
        raise ValueError(
            "frozen suite totals changed: "
            f"{suite['episode_variants']} episodes/{suite['questions']} questions"
        )
    return suite, split_datasets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Assemble the frozen 54-episode controlled-revisit suite"
    )
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--assignment-dir", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--hotpot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-output-dir", type=Path)
    parser.add_argument("--final-plan-output", type=Path)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args(argv)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    suite, splits = build_suite(
        plan=plan,
        assignment_dir=args.assignment_dir,
        generated_dir=args.generated_dir,
        data_root=args.data_root,
        hotpot_path=args.hotpot,
    )
    dump_json(args.output, suite)
    if args.split_output_dir:
        for benchmark, dataset in splits.items():
            target = args.split_output_dir / SPLIT_NAMES[benchmark]
            if benchmark == "hotpot" and target.resolve() == args.hotpot.resolve():
                continue
            dump_json(target, dataset)
    if args.final_plan_output:
        final_plan = copy.deepcopy(plan)
        for slot in final_plan.get("slots", []):
            benchmark = str(slot.get("benchmark") or "")
            assignment_name = str(slot.get("assignment_file") or "")
            slot["materialization_status"] = "frozen"
            slot["final_dataset_file"] = SPLIT_NAMES[benchmark]
            slot["final_episode_id"] = (
                str(slot.get("source_episode_id") or "")
                if benchmark == "hotpot"
                else Path(assignment_name).stem
            )
        final_plan["finalization"] = {
            "status": "frozen",
            "episode_variants": suite["episode_variants"],
            "questions": suite["questions"],
            "composition": suite["composition"],
            "combined_dataset": str(args.output),
        }
        dump_json(args.final_plan_output, final_plan)
    print(
        json.dumps(
            {
                "episode_variants": suite["episode_variants"],
                "questions": suite["questions"],
                "composition": suite["composition"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
