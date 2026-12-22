#!/usr/bin/env python3
"""Build, verify, or materialize the small benchmark rebuild indexes.

The checked-in indexes intentionally contain no corpus text.  General-suite
selection is represented by upstream question IDs.  Controlled-revisit keeps
the frozen generated queries and stable pointers into downloadable source
episodes/memories; Hotpot shared corpora additionally keep their deterministic
packing recipe.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DEFAULT_DATA_ROOT = REPO / "bench" / "data"
DEFAULT_INDEX_ROOT = REPO / "bench" / "rebuild"

SOURCE_DATASETS = {
    "lme": "longmemeval",
    "locomo": "locomo-refined",
    "ama": "ama",
    "hotpot": "hotpotqa-source",
}

SOURCES: dict[str, dict[str, Any]] = {
    "longmemeval": {
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned",
        "kind": "huggingface_file",
        "repo_id": "xiaowu0162/longmemeval-cleaned",
        "filename": "longmemeval_s_cleaned.json",
        "raw_path": "longmemeval/longmemeval_s_cleaned.json",
    },
    "locomo-refined": {
        "url": "https://github.com/mem-eval-suite/LoCoMo_refined",
        "kind": "url_file",
        "file_url": "https://raw.githubusercontent.com/mem-eval-suite/LoCoMo_refined/main/data/raw/locomo_refined.json",
        "raw_path": "locomo-refined/locomo_refined.json",
    },
    "clbench": {
        "url": "https://huggingface.co/datasets/tencent/CL-bench",
        "kind": "huggingface_file",
        "repo_id": "tencent/CL-bench",
        "filename": "CL-bench.jsonl",
        "raw_path": "clbench/CL-bench.jsonl",
    },
    "clbench-life": {
        "url": "https://huggingface.co/datasets/tencent/CL-bench-Life",
        "kind": "huggingface_file",
        "repo_id": "tencent/CL-bench-Life",
        "filename": "CL-bench Life.jsonl",
        "raw_path": "clbench-life/CL-bench-Life.jsonl",
    },
    "beam": {
        "url": "https://huggingface.co/datasets/Mohammadta/BEAM",
        "kind": "huggingface_dataset",
        "repo_id": "Mohammadta/BEAM",
        "splits": ["100K", "500K", "1M"],
        "raw_path": "beam/beam.json",
    },
    "ama": {
        "url": "https://huggingface.co/datasets/AMA-bench/AMA-bench",
        "kind": "huggingface_snapshot",
        "repo_id": "AMA-bench/AMA-bench",
        "filename": "test/open_end_qa_set.jsonl",
        "raw_path": "ama/open_end_qa_set.jsonl",
    },
    "memora": {
        "url": "https://github.com/geniesinc/Memora",
        "kind": "git_subtree",
        "repository": "https://github.com/geniesinc/Memora.git",
        "subtree": "data",
        "raw_path": "memora",
    },
    "hotpotqa-source": {
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa",
        "kind": "huggingface_file",
        "repo_id": "hotpotqa/hotpot_qa",
        "filename": "distractor/validation-00000-of-00001.parquet",
        "raw_path": "hotpotqa-source/validation.parquet",
    },
    "hotpotqa-shared": {
        "derived_from": "hotpotqa-source",
        "kind": "deterministic_transform",
        "builder": "bench.prepare.prepare_hotpotqa_shared",
        "seed": 42,
        "question_count": 300,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    formatting = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(
        json.dumps(value, ensure_ascii=False, **formatting) + "\n",
        encoding="utf-8",
    )


def sha256_json(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def corpus_fingerprint(memories: Iterable[dict[str, Any]]) -> str:
    return sha256_json(
        [
            {
                "id": str(memory.get("id") or ""),
                "text_sha256": hashlib.sha256(
                    str(memory.get("text") or "").encode("utf-8")
                ).hexdigest(),
            }
            for memory in memories
        ]
    )


def source_descriptor(name: str) -> dict[str, Any]:
    return {"dataset": name, **copy.deepcopy(SOURCES[name])}


def build_general(data_root: Path) -> dict[str, Any]:
    fixed = load_json(data_root / "fixed.json")
    datasets = []
    for benchmark, full_ids in fixed["full"].items():
        datasets.append(
            {
                "benchmark": benchmark,
                "source": source_descriptor(benchmark),
                "full_question_ids": [str(value) for value in full_ids],
                "subset_question_ids": [
                    str(value) for value in fixed["subset"][benchmark]
                ],
            }
        )
    value = {
        "schema_version": 1,
        "suite": "general",
        "selection_seed": int(fixed["seed"]),
        "full_questions_per_benchmark": 300,
        "subset_questions_per_benchmark": 20,
        "datasets": datasets,
    }
    value["index_sha256"] = sha256_json(value)
    return value


def compact_evidence_ref(ref: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "source_id",
        "memory_id",
        "char_start",
        "char_end",
        "token_start",
        "token_end",
        "text_sha256",
        "kind",
        "provenance",
    )
    return {key: ref[key] for key in keep if key in ref}


def compact_question(question: dict[str, Any]) -> dict[str, Any]:
    metadata = question.get("metadata") or {}
    refs = [compact_evidence_ref(ref) for ref in metadata.get("evidence_refs", [])]
    compact_metadata = {
        key: copy.deepcopy(metadata[key])
        for key in (
            "source_episode_id",
            "source_question_id",
            "source_occurrence",
            "evidence_atom_ids",
            "evidence_node_ids",
            "generated_variant",
            "generation_task_id",
            "hard_negative",
        )
        if key in metadata
    }
    compact_metadata["evidence_refs"] = refs
    return {
        "id": str(question["idx"]),
        "question": str(question["question"]),
        "gold_answers": [str(value) for value in question.get("gold_answers", [])],
        "category": str(question.get("category") or ""),
        "judge": copy.deepcopy(question.get("judge") or {}),
        "evidence_memory_ids": sorted(
            {str(ref["memory_id"]) for ref in refs if ref.get("memory_id")}
        ),
        "metadata": compact_metadata,
    }


def hotpot_recipe(episode: dict[str, Any]) -> dict[str, Any]:
    metadata = episode.get("metadata") or {}
    episode_id = str(episode["episode_id"])
    try:
        slot_index = int(episode_id.removeprefix("hotpot-shared-"))
    except ValueError as exc:
        raise ValueError(f"unexpected Hotpot revisit episode ID: {episode_id}") from exc
    return {
        "builder": "bench.revisit_hotpot.build_shared_pack",
        "source_dataset": "hotpotqa-source",
        "pack_id": episode_id,
        "seed": 42 + slot_index,
        "trials": 5000,
        "question_count": len(episode.get("questions", [])),
        "window_count": len(episode.get("memories", [])),
        "concentration": str(metadata["concentration_level"]),
        "overlap": str(metadata["overlap_level"]),
        "source_question_ids": sorted(
            {
                str((question.get("metadata") or {}).get("source_question_id") or "")
                for question in episode.get("questions", [])
                if (question.get("metadata") or {}).get("source_question_id")
            }
        ),
    }


def build_revisit(data_root: Path) -> dict[str, Any]:
    source = load_json(data_root / "controlled-revisit.json")
    episodes = []
    used_sources: set[str] = set()
    for episode in source["episodes"]:
        metadata = episode.get("metadata") or {}
        source_benchmark = str(metadata["source_benchmark"])
        source_dataset = SOURCE_DATASETS[source_benchmark]
        used_sources.add(source_dataset)
        memories = episode.get("memories", [])
        item = {
            "episode_id": str(episode["episode_id"]),
            "source_dataset": source_dataset,
            "source_episode_id": str(metadata["source_episode_id"]),
            "corpus_memory_ids": [str(memory["id"]) for memory in memories],
            "corpus_sha256": corpus_fingerprint(memories),
            "metadata": copy.deepcopy(metadata),
            "queries": [compact_question(question) for question in episode["questions"]],
        }
        if source_benchmark == "hotpot":
            item["corpus_recipe"] = hotpot_recipe(episode)
        else:
            item["corpus_recipe"] = {
                "builder": "copy_source_episode",
                "source_dataset": source_dataset,
                "source_episode_id": str(metadata["source_episode_id"]),
            }
        episodes.append(item)
    value = {
        "schema_version": 1,
        "suite": "controlled-revisit",
        "questions": sum(len(episode["queries"]) for episode in episodes),
        "episodes": len(episodes),
        "sources": [source_descriptor(name) for name in sorted(used_sources)],
        "query_order_protocol": copy.deepcopy(source["query_order_protocol"]),
        "composition": copy.deepcopy(source["composition"]),
        "episode_index": episodes,
    }
    value["index_sha256"] = sha256_json(value)
    return value


def build(data_root: Path, index_root: Path) -> None:
    dump_json(
        index_root / "general-suite-index.json", build_general(data_root), compact=True
    )
    dump_json(
        index_root / "revisit-suite-index.json", build_revisit(data_root), compact=True
    )


def question_from_index(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "idx": value["id"],
        "question": value["question"],
        "gold_answers": copy.deepcopy(value["gold_answers"]),
        "category": value["category"],
        "judge": copy.deepcopy(value["judge"]),
        "metadata": copy.deepcopy(value["metadata"]),
    }


def source_episode_lookup(data_root: Path, dataset_name: str) -> dict[str, Any]:
    dataset = load_json(data_root / f"{dataset_name}.json")
    return {str(value["episode_id"]): value for value in dataset["episodes"]}


def rebuild_hotpot_corpus(data_root: Path, recipe: dict[str, Any]) -> list[dict[str, Any]]:
    from bench.revisit_hotpot import build_shared_pack, hotpot_seeds

    dataset = load_json(data_root / "hotpotqa-source.json")
    result = build_shared_pack(
        hotpot_seeds(dataset),
        [memory for episode in dataset["episodes"] for memory in episode["memories"]],
        pack_id=recipe["pack_id"],
        question_count=int(recipe["question_count"]),
        concentration=recipe["concentration"],
        overlap=recipe["overlap"],
        seed=int(recipe["seed"]),
        trials=int(recipe["trials"]),
        window_count=int(recipe["window_count"]),
    )
    actual_source_ids = sorted(
        {
            str((question.get("metadata") or {}).get("source_question_id") or "")
            for question in result["episode"]["questions"]
        }
    )
    if actual_source_ids != recipe["source_question_ids"]:
        raise ValueError(f"{recipe['pack_id']}: Hotpot source selection drifted")
    return result["episode"]["memories"]


def materialize(data_root: Path, index_root: Path, output_root: Path) -> None:
    general = load_json(index_root / "general-suite-index.json")
    revisit = load_json(index_root / "revisit-suite-index.json")
    fixed = {
        "schema_version": 1,
        "seed": general["selection_seed"],
        "full": {
            item["benchmark"]: item["full_question_ids"] for item in general["datasets"]
        },
        "subset": {
            item["benchmark"]: item["subset_question_ids"]
            for item in general["datasets"]
        },
    }
    dump_json(output_root / "fixed.json", fixed)

    lookups: dict[str, dict[str, Any]] = {}
    episodes = []
    for indexed in revisit["episode_index"]:
        recipe = indexed["corpus_recipe"]
        if recipe["builder"] == "copy_source_episode":
            dataset_name = recipe["source_dataset"]
            if dataset_name not in lookups:
                lookups[dataset_name] = source_episode_lookup(data_root, dataset_name)
            source_episode = lookups[dataset_name].get(recipe["source_episode_id"])
            if source_episode is None:
                raise ValueError(
                    f"missing {dataset_name} episode {recipe['source_episode_id']}"
                )
            memories = copy.deepcopy(source_episode["memories"])
        else:
            memories = rebuild_hotpot_corpus(data_root, recipe)
        if corpus_fingerprint(memories) != indexed["corpus_sha256"]:
            raise ValueError(f"{indexed['episode_id']}: corpus fingerprint mismatch")
        if [str(memory["id"]) for memory in memories] != indexed["corpus_memory_ids"]:
            raise ValueError(f"{indexed['episode_id']}: corpus memory IDs mismatch")
        episodes.append(
            {
                "episode_id": indexed["episode_id"],
                "memories": memories,
                "questions": [question_from_index(query) for query in indexed["queries"]],
                "metadata": copy.deepcopy(indexed["metadata"]),
            }
        )
    controlled = {
        "schema_version": 1,
        "benchmark": "controlled-revisit",
        "status": "rebuilt_from_compact_index",
        "episode_variants": len(episodes),
        "questions": sum(len(episode["questions"]) for episode in episodes),
        "composition": copy.deepcopy(revisit["composition"]),
        "query_order_protocol": copy.deepcopy(revisit["query_order_protocol"]),
        "episodes": episodes,
    }
    dump_json(output_root / "controlled-revisit.json", controlled)


def verify(data_root: Path, index_root: Path) -> None:
    expected_general = build_general(data_root)
    expected_revisit = build_revisit(data_root)
    actual_general = load_json(index_root / "general-suite-index.json")
    actual_revisit = load_json(index_root / "revisit-suite-index.json")
    if actual_general != expected_general:
        raise SystemExit("general-suite-index.json is stale")
    if actual_revisit != expected_revisit:
        raise SystemExit("revisit-suite-index.json is stale")
    print(
        json.dumps(
            {
                "status": "ok",
                "general_full_questions": sum(
                    len(item["full_question_ids"])
                    for item in actual_general["datasets"]
                ),
                "general_subset_questions": sum(
                    len(item["subset_question_ids"])
                    for item in actual_general["datasets"]
                ),
                "revisit_episodes": actual_revisit["episodes"],
                "revisit_questions": actual_revisit["questions"],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify", "materialize"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--index-root", type=Path, default=DEFAULT_INDEX_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="required for materialize; receives fixed.json and controlled-revisit.json",
    )
    args = parser.parse_args()
    if args.command == "build":
        build(args.data_root, args.index_root)
    elif args.command == "verify":
        verify(args.data_root, args.index_root)
    else:
        if args.output_root is None:
            parser.error("materialize requires --output-root")
        materialize(args.data_root, args.index_root, args.output_root)


if __name__ == "__main__":
    main()
