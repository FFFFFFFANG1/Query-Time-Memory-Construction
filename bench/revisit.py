"""Controlled-revisit benchmark construction utilities.

This module deliberately separates three stages:

1. profile immutable Suite-1 corpora and map gold evidence to MemSeeker nodes;
2. freeze query/evidence assignments for target revisit regimes;
3. generate and validate questions in a later, resumable stage.

No benchmark metric is computed from a free-form generated question before its
corpus, evidence assignment, and final serialization have been frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from memseeker.src.chunking import (
    AdaptiveChunkConfig,
    MEMSEEKER_CHUNK_CONFIG,
    chunk_documents,
    default_tokenizer,
    token_count,
)

from .constants import DATA_ROOT
from .io import dump_json, dump_jsonl, iter_jsonl, load_dataset


WINDOW_TOKENS = 5_000
RAW_NODE_TARGET_TOKENS = MEMSEEKER_CHUNK_CONFIG.target_tokens
EVIDENCE_ATOM_CONFIG = AdaptiveChunkConfig(
    target_tokens=64,
    min_tokens=48,
    max_tokens=96,
    overlap_tokens=0,
)
INTENSITY_TARGETS = {"low": 0.25, "medium": 1.0, "high": 4.0}
CONCENTRATION_TARGETS = {"low": 0.10, "medium": 0.50, "high": 0.90}
OVERLAP_TARGETS = {"low": 0.10, "high": 0.55}

DATASET_FILES = {
    "lme": "longmemeval.json",
    "locomo": "locomo-refined.json",
    "ama": "ama.json",
    "hotpot": "hotpotqa-source.json",
}

# Number of episode variants contributed to each concentration cell.  Each row
# sums to six.  The asymmetric allocation follows the natural corpus lengths:
# LME is useful at low/medium intensity, while LoCoMo and shared Hotpot stores
# can provide medium/high intensity without extreme synthetic question counts.
DEFAULT_CELL_QUOTA = {
    "low": {"lme": 3, "ama": 3},
    "medium": {"lme": 1, "locomo": 2, "ama": 2, "hotpot": 1},
    "high": {"locomo": 3, "ama": 1, "hotpot": 2},
}


@dataclass(frozen=True)
class RawNode:
    node_id: str
    memory_id: str
    local_token_start: int
    local_token_end: int
    global_token_start: int
    global_token_end: int
    window_id: int
    text: str

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        value: dict[str, Any] = {
            "node_id": self.node_id,
            "memory_id": self.memory_id,
            "local_token_start": self.local_token_start,
            "local_token_end": self.local_token_end,
            "global_token_start": self.global_token_start,
            "global_token_end": self.global_token_end,
            "window_id": self.window_id,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
        }
        if include_text:
            value["text"] = self.text
        return value


@dataclass(frozen=True)
class EvidenceAtom:
    atom_id: str
    raw_node_id: str
    memory_id: str
    local_token_start: int
    local_token_end: int
    global_token_start: int
    global_token_end: int
    window_id: int
    text: str

    def as_dict(self, *, include_text: bool = False) -> dict[str, Any]:
        value: dict[str, Any] = {
            "atom_id": self.atom_id,
            "raw_node_id": self.raw_node_id,
            "memory_id": self.memory_id,
            "local_token_start": self.local_token_start,
            "local_token_end": self.local_token_end,
            "global_token_start": self.global_token_start,
            "global_token_end": self.global_token_end,
            "window_id": self.window_id,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
        }
        if include_text:
            value["text"] = self.text
        return value


def _question_id(question: dict[str, Any]) -> str:
    return str(question.get("idx") or question.get("question_id") or "")


def _positive_refs(question: dict[str, Any]) -> list[dict[str, Any]]:
    refs = (question.get("metadata") or {}).get("evidence_refs", [])
    if not isinstance(refs, list):
        return []
    return [
        ref
        for ref in refs
        if isinstance(ref, dict)
        and str(ref.get("kind") or "supporting") in {"supporting", "required"}
    ]


def load_evidence_sidecars(paths: Iterable[Path]) -> dict[str, list[dict[str, Any]]]:
    """Load the latest successful annotation for each question.

    Sidecars are append-only and may contain retries.  A later successful row
    supersedes earlier unresolved/error rows.
    """

    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        for row in iter_jsonl(path):
            qid = str(row.get("question_id") or "")
            if not qid:
                continue
            if row.get("status") in {"verified", "no_evidence_required"}:
                rows[qid] = row
            elif qid not in rows:
                rows[qid] = row
    return {
        qid: list(row.get("evidence_refs") or [])
        for qid, row in rows.items()
        if row.get("status") == "verified"
    }


def attach_sidecar_evidence(
    episode: dict[str, Any], sidecars: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    questions = []
    for question in episode.get("questions", []):
        qid = _question_id(question)
        if qid not in sidecars:
            questions.append(question)
            continue
        metadata = dict(question.get("metadata") or {})
        metadata["evidence_refs"] = sidecars[qid]
        questions.append({**question, "metadata": metadata})
    return {**episode, "questions": questions}


def build_raw_nodes(
    episode: dict[str, Any],
    *,
    window_tokens: int = WINDOW_TOKENS,
    tokenizer: Any = None,
) -> tuple[list[RawNode], int]:
    """Chunk an episode exactly as MemSeeker and add global corpus positions."""

    tokenizer = default_tokenizer() if tokenizer is None else tokenizer
    memories = list(episode.get("memories", []))
    docs = [
        {"id": str(memory.get("id") or ""), "contents": str(memory.get("text") or "")}
        for memory in memories
    ]
    chunks = chunk_documents(
        docs,
        config=MEMSEEKER_CHUNK_CONFIG,
        tokenizer=tokenizer,
    )
    memory_offsets: dict[str, int] = {}
    offset = 0
    separator_tokens = token_count("\n\n", tokenizer)
    for index, memory in enumerate(memories):
        memory_id = str(memory.get("id") or "")
        memory_offsets[memory_id] = offset
        offset += token_count(str(memory.get("text") or ""), tokenizer)
        if index + 1 < len(memories):
            offset += separator_tokens

    nodes = []
    for chunk in chunks:
        memory_id = str(chunk.get("parent_id") or "")
        local_start = int(chunk["token_start"])
        local_end = int(chunk["token_end"])
        global_start = memory_offsets[memory_id] + local_start
        global_end = memory_offsets[memory_id] + local_end
        center = global_start + max(0, global_end - global_start - 1) // 2
        nodes.append(
            RawNode(
                node_id=str(chunk["ref"]),
                memory_id=memory_id,
                local_token_start=local_start,
                local_token_end=local_end,
                global_token_start=global_start,
                global_token_end=global_end,
                window_id=center // window_tokens,
                text=str(chunk.get("contents") or ""),
            )
        )
    return nodes, offset


def build_evidence_atoms(
    nodes: Sequence[RawNode], *, tokenizer: Any = None
) -> list[EvidenceAtom]:
    """Create finer evaluator-only atoms inside immutable retrieval nodes.

    Exact evidence reuse is measured on these atoms.  The tested systems still
    retrieve the original ~1024-token raw nodes; atoms are never agent-visible.
    """

    tokenizer = default_tokenizer() if tokenizer is None else tokenizer
    atoms: list[EvidenceAtom] = []
    for node in nodes:
        chunks = chunk_documents(
            [{"id": node.node_id, "contents": node.text}],
            config=EVIDENCE_ATOM_CONFIG,
            tokenizer=tokenizer,
        )
        for index, chunk in enumerate(chunks, start=1):
            relative_start = int(chunk["token_start"])
            relative_end = int(chunk["token_end"])
            atoms.append(
                EvidenceAtom(
                    atom_id=f"{node.node_id}:A{index}",
                    raw_node_id=node.node_id,
                    memory_id=node.memory_id,
                    local_token_start=node.local_token_start + relative_start,
                    local_token_end=node.local_token_start + relative_end,
                    global_token_start=node.global_token_start + relative_start,
                    global_token_end=node.global_token_start + relative_end,
                    window_id=(node.global_token_start + relative_start) // WINDOW_TOKENS,
                    text=str(chunk.get("contents") or ""),
                )
            )
    return atoms


def _ref_token_interval(
    ref: dict[str, Any], memory_text: str, tokenizer: Any
) -> tuple[int, int] | None:
    start = ref.get("token_start")
    end = ref.get("token_end")
    if isinstance(start, int) and isinstance(end, int) and 0 <= start < end:
        return start, end
    char_start = ref.get("char_start")
    char_end = ref.get("char_end")
    if (
        isinstance(char_start, int)
        and isinstance(char_end, int)
        and 0 <= char_start < char_end <= len(memory_text)
    ):
        # BPE tokenization is not prefix-stable at an arbitrary character
        # boundary: the final prefix token may merge with the first span token.
        # Expand by one token on each side so a gold span straddling a chunk
        # boundary maps to both supporting nodes rather than the wrong side.
        start_token = token_count(memory_text[:char_start], tokenizer)
        end_token = token_count(memory_text[:char_end], tokenizer)
        return (
            max(0, start_token - 1),
            end_token + 1,
        )
    return None


def map_question_evidence(
    episode: dict[str, Any],
    question: dict[str, Any],
    nodes: Sequence[RawNode],
    *,
    tokenizer: Any = None,
) -> list[str]:
    """Map evaluator-only evidence spans to immutable MemSeeker raw nodes."""

    tokenizer = default_tokenizer() if tokenizer is None else tokenizer
    explicit = (question.get("metadata") or {}).get("evidence_node_ids")
    if isinstance(explicit, list) and explicit:
        known = {node.node_id for node in nodes}
        resolved = sorted({str(value) for value in explicit if str(value) in known})
        if resolved:
            return resolved
    memories = {
        str(memory.get("id") or ""): str(memory.get("text") or "")
        for memory in episode.get("memories", [])
    }
    nodes_by_memory: dict[str, list[RawNode]] = defaultdict(list)
    for node in nodes:
        nodes_by_memory[node.memory_id].append(node)
    selected: set[str] = set()
    for ref in _positive_refs(question):
        memory_id = str(ref.get("memory_id") or "")
        options = nodes_by_memory.get(memory_id, [])
        interval = _ref_token_interval(ref, memories.get(memory_id, ""), tokenizer)
        if interval is None:
            selected.update(node.node_id for node in options)
            continue
        start, end = interval
        selected.update(
            node.node_id
            for node in options
            if node.local_token_start < end and start < node.local_token_end
        )
    return sorted(selected)


def map_question_evidence_atoms(
    episode: dict[str, Any],
    question: dict[str, Any],
    atoms: Sequence[EvidenceAtom],
    *,
    tokenizer: Any = None,
) -> list[str]:
    tokenizer = default_tokenizer() if tokenizer is None else tokenizer
    explicit = (question.get("metadata") or {}).get("evidence_atom_ids")
    if isinstance(explicit, list) and explicit:
        known = {atom.atom_id for atom in atoms}
        resolved = sorted({str(value) for value in explicit if str(value) in known})
        if resolved:
            return resolved
    memories = {
        str(memory.get("id") or ""): str(memory.get("text") or "")
        for memory in episode.get("memories", [])
    }
    atoms_by_memory: dict[str, list[EvidenceAtom]] = defaultdict(list)
    for atom in atoms:
        atoms_by_memory[atom.memory_id].append(atom)
    selected: set[str] = set()
    for ref in _positive_refs(question):
        memory_id = str(ref.get("memory_id") or "")
        options = atoms_by_memory.get(memory_id, [])
        interval = _ref_token_interval(ref, memories.get(memory_id, ""), tokenizer)
        if interval is None:
            selected.update(atom.atom_id for atom in options)
            continue
        start, end = interval
        selected.update(
            atom.atom_id
            for atom in options
            if atom.local_token_start < end and start < atom.local_token_end
        )
    return sorted(selected)


def revisit_metrics(
    evidence_sets: Sequence[Sequence[str]],
    unit_windows: dict[str, int],
    *,
    num_windows: int,
    unit_parents: dict[str, str] | None = None,
) -> dict[str, float | int]:
    """Compute intensity, normalized concentration, and exact evidence reuse."""

    q_count = len(evidence_sets)
    if num_windows <= 0:
        raise ValueError("num_windows must be positive")
    loads = [0.0] * num_windows
    incidences: list[str] = []
    for raw in evidence_sets:
        unit_ids = sorted({unit_id for unit_id in raw if unit_id in unit_windows})
        incidences.extend(unit_ids)
        windows = sorted({unit_windows[unit_id] for unit_id in unit_ids})
        if not windows:
            continue
        mass = 1.0 / len(windows)
        for window in windows:
            if 0 <= window < num_windows:
                loads[window] += mass

    intensity = q_count / num_windows
    if q_count and num_windows > 1:
        probabilities = [value / q_count for value in loads]
        concentration = (
            num_windows * sum(value * value for value in probabilities) - 1.0
        ) / (num_windows - 1.0)
        concentration = min(1.0, max(0.0, concentration))
    else:
        concentration = 0.0
    repeat_count = len(incidences) - len(set(incidences))
    overlap = repeat_count / len(incidences) if incidences else 0.0

    pairwise = []
    normalized_sets = [set(values) for values in evidence_sets]
    for left_index, left in enumerate(normalized_sets):
        for right in normalized_sets[left_index + 1 :]:
            union = left | right
            if union:
                pairwise.append(len(left & right) / len(union))
    result: dict[str, float | int] = {
        "questions": q_count,
        "windows": num_windows,
        "intensity_5k": intensity,
        "concentration": concentration,
        "evidence_overlap": overlap,
        "pairwise_evidence_jaccard": (
            sum(pairwise) / len(pairwise) if pairwise else 0.0
        ),
        "evidence_atom_incidences": len(incidences),
        "unique_evidence_atoms": len(set(incidences)),
    }
    if unit_parents:
        parent_incidences = [unit_parents[value] for value in incidences]
        parent_repeats = len(parent_incidences) - len(set(parent_incidences))
        result["raw_node_overlap"] = (
            parent_repeats / len(parent_incidences) if parent_incidences else 0.0
        )
        result["unique_raw_nodes"] = len(set(parent_incidences))
    return result


def profile_episode(
    benchmark: str,
    episode: dict[str, Any],
    *,
    sidecars: dict[str, list[dict[str, Any]]] | None = None,
    include_nodes: bool = False,
) -> dict[str, Any]:
    if sidecars:
        episode = attach_sidecar_evidence(episode, sidecars)
    nodes, total_tokens = build_raw_nodes(episode)
    atoms = build_evidence_atoms(nodes)
    windows = max(1, math.ceil(total_tokens / WINDOW_TOKENS))
    atom_windows = {atom.atom_id: atom.window_id for atom in atoms}
    atom_parents = {atom.atom_id: atom.raw_node_id for atom in atoms}
    question_rows = []
    evidence_sets = []
    for question in episode.get("questions", []):
        mapped_nodes = map_question_evidence(episode, question, nodes)
        mapped_atoms = map_question_evidence_atoms(episode, question, atoms)
        if mapped_atoms:
            evidence_sets.append(mapped_atoms)
        question_rows.append(
            {
                "question_id": _question_id(question),
                "category": str(question.get("category") or ""),
                "evidence_node_ids": mapped_nodes,
                "evidence_atom_ids": mapped_atoms,
                "has_supporting_evidence": bool(mapped_atoms),
            }
        )
    supported_metrics = revisit_metrics(
        evidence_sets,
        atom_windows,
        num_windows=windows,
        unit_parents=atom_parents,
    )
    result: dict[str, Any] = {
        "benchmark": benchmark,
        "source_episode_id": str(episode.get("episode_id") or ""),
        "corpus_tokens": total_tokens,
        "windows_5k": windows,
        "raw_nodes": len(nodes),
        "questions": len(question_rows),
        "questions_with_evidence": sum(
            bool(row["evidence_node_ids"]) for row in question_rows
        ),
        "natural_question_intensity_5k": len(question_rows) / windows,
        "supported_question_metrics": supported_metrics,
        "question_profiles": question_rows,
        "serialization": "memory texts in normalized order separated by two newlines",
    }
    if include_nodes:
        result["node_profiles"] = [node.as_dict() for node in nodes]
        result["evidence_atom_profiles"] = [atom.as_dict() for atom in atoms]
    return result


def _summary(profiles: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not profiles:
        return {"episodes": 0, "questions": 0}
    lengths = sorted(int(row["corpus_tokens"]) for row in profiles)

    def percentile(fraction: float) -> int:
        return lengths[round((len(lengths) - 1) * fraction)]

    return {
        "episodes": len(profiles),
        "questions": sum(int(row["questions"]) for row in profiles),
        "questions_with_evidence": sum(
            int(row["questions_with_evidence"]) for row in profiles
        ),
        "corpus_tokens": {
            "p10": percentile(0.10),
            "p50": percentile(0.50),
            "p90": percentile(0.90),
        },
    }


def _default_sidecars(data_root: Path, benchmark: str) -> list[Path]:
    evidence_root = data_root / "evidence"
    candidates = [evidence_root / f"{benchmark}.original.jsonl"]
    if benchmark in {"lme", "locomo"}:
        candidates.append(evidence_root / "upstream-restored.jsonl")
    if benchmark == "hotpot":
        candidates.append(evidence_root / "hotpotqa-source.original.jsonl")
    if benchmark == "ama":
        candidates.append(evidence_root / "ama-revisit-selected.jsonl")
    return candidates


def profile_command(args: argparse.Namespace) -> None:
    benchmark = args.benchmark
    dataset = load_dataset(args.data_root / DATASET_FILES[benchmark])
    sidecars = load_evidence_sidecars(_default_sidecars(args.data_root, benchmark))
    profiles = []
    episodes = dataset.get("episodes", [])
    if args.limit is not None:
        episodes = episodes[: max(0, args.limit)]
    for episode in episodes:
        profiles.append(
            profile_episode(
                benchmark,
                episode,
                sidecars=sidecars,
                include_nodes=args.include_nodes,
            )
        )
    dump_jsonl(args.output, profiles)
    summary = {
        "benchmark": benchmark,
        **_summary(profiles),
        "window_tokens": WINDOW_TOKENS,
        "raw_node_target_tokens": RAW_NODE_TARGET_TOKENS,
    }
    if args.summary:
        dump_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def target_question_count(corpus_tokens: int, intensity: str) -> int:
    windows = max(1, math.ceil(corpus_tokens / WINDOW_TOKENS))
    return max(1, round(INTENSITY_TARGETS[intensity] * windows))


def corpus_token_count(episode: dict[str, Any], tokenizer: Any = None) -> int:
    tokenizer = default_tokenizer() if tokenizer is None else tokenizer
    memories = list(episode.get("memories", []))
    separator_tokens = token_count("\n\n", tokenizer)
    return sum(
        token_count(str(memory.get("text") or ""), tokenizer)
        for memory in memories
    ) + max(0, len(memories) - 1) * separator_tokens


def _eligible_atoms(atoms: Sequence[EvidenceAtom]) -> list[EvidenceAtom]:
    return [atom for atom in atoms if token_count(atom.text) >= 48]


def construct_evidence_assignment(
    atoms: Sequence[EvidenceAtom],
    *,
    question_count: int,
    num_windows: int,
    concentration: str,
    overlap: str,
    seed: int,
    evidence_arity: int = 1,
    trials: int = 2_000,
) -> dict[str, Any]:
    """Construct evidence-first slots before any question text is generated.

    The randomized search operates only on immutable node/window identifiers.
    It keeps evidence arity fixed within a source, which prevents overlap strata
    from silently becoming reasoning-depth strata.  Generated LME items default
    to one atom; controlled multi-hop items come from HotpotQA-Shared.
    """

    if question_count < 2:
        raise ValueError("question_count must be at least two")
    candidates = _eligible_atoms(atoms)
    by_window: dict[int, list[EvidenceAtom]] = defaultdict(list)
    for atom in candidates:
        by_window[atom.window_id].append(atom)
    windows = sorted(by_window)
    if not windows:
        raise ValueError("corpus contains no eligible evidence nodes")
    rng = random.Random(seed)
    atom_windows = {atom.atom_id: atom.window_id for atom in atoms}
    atom_parents = {atom.atom_id: atom.raw_node_id for atom in atoms}
    target_c = CONCENTRATION_TARGETS[concentration]
    target_o = OVERLAP_TARGETS[overlap]
    total_incidences = question_count * evidence_arity
    unique_atom_count = max(
        evidence_arity,
        min(len(candidates), round(total_incidences * (1.0 - target_o))),
    )
    best: tuple[float, list[list[str]], dict[str, Any]] | None = None

    for _ in range(max(1, trials)):
        # Equal mass over H active windows has normalized HHI approximately C.
        ideal_h = num_windows / (1.0 + target_c * max(0, num_windows - 1))
        h = max(1, min(len(windows), round(ideal_h + rng.uniform(-1.0, 1.0))))
        active_windows = rng.sample(windows, h)
        pool = [atom for window in active_windows for atom in by_window[window]]
        if len(pool) < unique_atom_count:
            continue
        selected_atoms = rng.sample(pool, unique_atom_count)
        flat = [atom.atom_id for atom in selected_atoms]
        flat.extend(
            rng.choice(selected_atoms).atom_id
            for _ in range(total_incidences - unique_atom_count)
        )
        rng.shuffle(flat)
        evidence_sets = [
            flat[index : index + evidence_arity]
            for index in range(0, len(flat), evidence_arity)
        ]
        if any(len(set(group)) != len(group) for group in evidence_sets):
            continue
        metrics = revisit_metrics(
            evidence_sets,
            atom_windows,
            num_windows=num_windows,
            unit_parents=atom_parents,
        )
        score = abs(float(metrics["concentration"]) - target_c) + abs(
            float(metrics["evidence_overlap"]) - target_o
        )
        if best is None or score < best[0]:
            best = (score, evidence_sets, metrics)
    if best is None:
        raise RuntimeError("could not construct an evidence assignment")
    score, evidence_sets, metrics = best
    return {
        "target": {
            "concentration_level": concentration,
            "concentration": target_c,
            "overlap_level": overlap,
            "evidence_overlap": target_o,
            "evidence_arity": evidence_arity,
        },
        "realized": metrics,
        "objective_error": score,
        "question_slots": [
            {
                "slot_id": f"q{index:03d}",
                "evidence_atom_ids": evidence_set,
                "evidence_node_ids": sorted(
                    {atom_parents[atom_id] for atom_id in evidence_set}
                ),
            }
            for index, evidence_set in enumerate(evidence_sets, start=1)
        ],
    }


def select_existing_questions(
    question_profiles: Sequence[dict[str, Any]],
    unit_windows: dict[str, int],
    *,
    question_count: int,
    num_windows: int,
    concentration: str,
    overlap: str,
    seed: int,
    trials: int = 10_000,
    unit_parents: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Select an original-question subset closest to a predeclared regime."""

    candidates = [row for row in question_profiles if row.get("evidence_atom_ids")]
    if len(candidates) < question_count:
        raise ValueError(
            f"need {question_count} evidenced questions, found {len(candidates)}"
        )
    rng = random.Random(seed)
    target_c = CONCENTRATION_TARGETS[concentration]
    target_o = OVERLAP_TARGETS[overlap]
    best: tuple[float, list[dict[str, Any]], dict[str, Any]] | None = None
    for _ in range(max(1, trials)):
        selected = rng.sample(candidates, question_count)
        metrics = revisit_metrics(
            [row["evidence_atom_ids"] for row in selected],
            unit_windows,
            num_windows=num_windows,
            unit_parents=unit_parents,
        )
        score = abs(float(metrics["concentration"]) - target_c) + abs(
            float(metrics["evidence_overlap"]) - target_o
        )
        if best is None or score < best[0]:
            best = (score, selected, metrics)
            if score < 0.02:
                break
    if best is None:
        raise RuntimeError("could not select existing questions")
    score, selected, metrics = best
    return {
        "target": {
            "concentration_level": concentration,
            "concentration": target_c,
            "overlap_level": overlap,
            "evidence_overlap": target_o,
        },
        "realized": metrics,
        "objective_error": score,
        "questions": selected,
    }


def assignment_command(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.data_root / DATASET_FILES[args.benchmark])
    episode = next(
        (
            item
            for item in dataset.get("episodes", [])
            if str(item.get("episode_id") or "") == args.episode_id
        ),
        None,
    )
    if episode is None:
        raise SystemExit(f"episode not found: {args.episode_id}")
    nodes, total_tokens = build_raw_nodes(episode)
    atoms = build_evidence_atoms(nodes)
    windows = max(1, math.ceil(total_tokens / WINDOW_TOKENS))
    question_count = args.questions or target_question_count(total_tokens, args.intensity)
    assignment = construct_evidence_assignment(
        atoms,
        question_count=question_count,
        num_windows=windows,
        concentration=args.concentration,
        overlap=args.overlap,
        seed=args.seed,
        evidence_arity=args.evidence_arity,
        trials=args.trials,
    )
    value = {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "source_episode_id": args.episode_id,
        "corpus_tokens": total_tokens,
        "windows_5k": windows,
        "target_intensity_level": args.intensity,
        "target_intensity_5k": INTENSITY_TARGETS[args.intensity],
        "nodes": [node.as_dict(include_text=args.include_text) for node in nodes],
        "evidence_atoms": [
            atom.as_dict(include_text=args.include_text) for atom in atoms
        ],
        **assignment,
    }
    dump_json(args.output, value)
    print(json.dumps({key: value[key] for key in (
        "benchmark", "source_episode_id", "corpus_tokens", "windows_5k",
        "target_intensity_5k", "target", "realized", "objective_error",
    )}, ensure_ascii=False, indent=2))


def select_command(args: argparse.Namespace) -> None:
    dataset = load_dataset(args.data_root / DATASET_FILES[args.benchmark])
    episode = next(
        (
            item
            for item in dataset.get("episodes", [])
            if str(item.get("episode_id") or "") == args.episode_id
        ),
        None,
    )
    if episode is None:
        raise SystemExit(f"episode not found: {args.episode_id}")
    sidecars = load_evidence_sidecars(_default_sidecars(args.data_root, args.benchmark))
    episode = attach_sidecar_evidence(episode, sidecars)
    nodes, total_tokens = build_raw_nodes(episode)
    atoms = build_evidence_atoms(nodes)
    windows = max(1, math.ceil(total_tokens / WINDOW_TOKENS))
    atom_windows = {atom.atom_id: atom.window_id for atom in atoms}
    atom_parents = {atom.atom_id: atom.raw_node_id for atom in atoms}
    question_profiles = []
    for question in episode.get("questions", []):
        question_profiles.append(
            {
                "question_id": _question_id(question),
                "category": str(question.get("category") or ""),
                "evidence_node_ids": map_question_evidence(episode, question, nodes),
                "evidence_atom_ids": map_question_evidence_atoms(
                    episode, question, atoms
                ),
            }
        )
    question_count = args.questions or target_question_count(total_tokens, args.intensity)
    result = select_existing_questions(
        question_profiles,
        atom_windows,
        question_count=question_count,
        num_windows=windows,
        concentration=args.concentration,
        overlap=args.overlap,
        seed=args.seed,
        trials=args.trials,
        unit_parents=atom_parents,
    )
    value = {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "source_episode_id": args.episode_id,
        "corpus_tokens": total_tokens,
        "windows_5k": windows,
        "target_intensity_level": args.intensity,
        "target_intensity_5k": INTENSITY_TARGETS[args.intensity],
        **result,
    }
    dump_json(args.output, value)
    print(
        json.dumps(
            {
                "benchmark": args.benchmark,
                "source_episode_id": args.episode_id,
                "questions": question_count,
                "target": result["target"],
                "realized": result["realized"],
                "objective_error": result["objective_error"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def quota_command(args: argparse.Namespace) -> None:
    rows = []
    for intensity, sources in DEFAULT_CELL_QUOTA.items():
        for concentration_index, concentration in enumerate(CONCENTRATION_TARGETS):
            cell_sources = [
                benchmark
                for benchmark, count in sources.items()
                for _ in range(count)
            ]
            if len(cell_sources) != 6:
                raise AssertionError(f"{intensity}: expected six slots per cell")
            # Exactly three low- and three high-overlap episodes per cell.  The
            # rotation prevents a benchmark with an odd quota from always being
            # assigned to the same overlap stratum.
            overlap_pattern = ["low", "high", "low", "high", "low", "high"]
            shift = concentration_index % len(overlap_pattern)
            overlap_pattern = overlap_pattern[shift:] + overlap_pattern[:shift]
            ordinals: Counter[str] = Counter()
            for benchmark, overlap in zip(cell_sources, overlap_pattern):
                    ordinals[benchmark] += 1
                    rows.append(
                        {
                            "cell_id": f"{intensity}-{concentration}",
                            "intensity": intensity,
                            "target_intensity_5k": INTENSITY_TARGETS[intensity],
                            "concentration": concentration,
                            "target_concentration": CONCENTRATION_TARGETS[concentration],
                            "overlap": overlap,
                            "target_evidence_overlap": OVERLAP_TARGETS[overlap],
                            "benchmark": benchmark,
                            "ordinal": ordinals[benchmark],
                            "source_episode_id": None,
                            "status": "unassigned",
                        }
                    )
    counts = Counter(row["benchmark"] for row in rows)
    dump_json(
        args.output,
        {
            "schema_version": 1,
            "window_tokens": WINDOW_TOKENS,
        "raw_node_target_tokens": RAW_NODE_TARGET_TOKENS,
            "evidence_atom_target_tokens": EVIDENCE_ATOM_CONFIG.target_tokens,
            "intensity_targets": INTENSITY_TARGETS,
            "concentration_targets": CONCENTRATION_TARGETS,
            "overlap_targets": OVERLAP_TARGETS,
            "episode_variants": len(rows),
            "benchmark_episode_variants": dict(sorted(counts.items())),
            "slots": rows,
        },
    )
    print(json.dumps({"episode_variants": len(rows), "by_benchmark": counts}, default=dict))


def _stable_order(episodes: Sequence[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    def key(episode: dict[str, Any]) -> str:
        episode_id = str(episode.get("episode_id") or "")
        return hashlib.sha256(f"{seed}:{episode_id}".encode("utf-8")).hexdigest()

    return sorted(episodes, key=key)


def _preferred_questions(benchmark: str, intensity: str) -> int:
    preferences = {
        ("lme", "low"): 5,
        ("lme", "medium"): 21,
        ("locomo", "medium"): 4,
        ("locomo", "high"): 16,
        ("ama", "low"): 5,
        ("ama", "medium"): 5,
        ("ama", "high"): 8,
    }
    return preferences.get((benchmark, intensity), 8)


def plan_command(args: argparse.Namespace) -> None:
    quota = json.loads(args.quota.read_text(encoding="utf-8"))
    slots = list(quota.get("slots", []))
    tokenizer = default_tokenizer()
    datasets = {
        benchmark: load_dataset(args.data_root / DATASET_FILES[benchmark])
        for benchmark in {str(slot["benchmark"]) for slot in slots}
        if benchmark != "hotpot"
    }
    episode_cache: dict[tuple[str, str], dict[str, Any]] = {}
    token_cache: dict[tuple[str, str], int] = {}
    used: dict[str, Counter[str]] = defaultdict(Counter)

    for benchmark, dataset in datasets.items():
        for episode in dataset.get("episodes", []):
            episode_id = str(episode.get("episode_id") or "")
            episode_cache[(benchmark, episode_id)] = episode

    for slot_index, slot in enumerate(slots):
        benchmark = str(slot["benchmark"])
        intensity = str(slot["intensity"])
        if benchmark == "hotpot":
            slot.update(
                {
                    "status": "needs_shared_pack",
                    "target_questions": 4 if intensity == "medium" else 16,
                    "target_corpus_tokens": 20_000,
                    "estimated_new_questions": None,
                }
            )
            continue
        dataset = datasets[benchmark]
        candidates = _stable_order(dataset.get("episodes", []), args.seed + slot_index)
        ranked = []
        for episode in candidates:
            episode_id = str(episode.get("episode_id") or "")
            key = (benchmark, episode_id)
            if key not in token_cache:
                token_cache[key] = corpus_token_count(episode, tokenizer)
            total_tokens = token_cache[key]
            questions = target_question_count(total_tokens, intensity)
            if not 4 <= questions <= 24:
                continue
            # Prefer unused source corpora.  LoCoMo has only ten upstream
            # conversations for fifteen variants, so a second use is allowed
            # after all suitable conversations have been represented.
            reuse_penalty = used[benchmark][episode_id] * 100
            preferred = _preferred_questions(benchmark, intensity)
            ranked.append(
                (
                    reuse_penalty + abs(questions - preferred),
                    episode_id,
                    total_tokens,
                    questions,
                    len(episode.get("questions", [])),
                )
            )
        if not ranked:
            raise RuntimeError(f"no eligible {benchmark} corpus for {intensity}")
        ranked.sort()
        _, episode_id, total_tokens, questions, native_questions = ranked[0]
        used[benchmark][episode_id] += 1
        slot.update(
            {
                "source_episode_id": episode_id,
                "status": "source_selected",
                "corpus_tokens": total_tokens,
                "windows_5k": max(1, math.ceil(total_tokens / WINDOW_TOKENS)),
                "target_questions": questions,
                "native_questions_available": native_questions,
                "estimated_new_questions": max(0, questions - native_questions),
                "source_reuse_index": used[benchmark][episode_id],
            }
        )

    by_benchmark = Counter(str(slot["benchmark"]) for slot in slots)
    by_cell = Counter(str(slot["cell_id"]) for slot in slots)
    predicted_questions = sum(int(slot.get("target_questions") or 0) for slot in slots)
    predicted_new = sum(
        int(slot.get("estimated_new_questions") or 0)
        for slot in slots
        if slot.get("estimated_new_questions") is not None
    )
    value = {
        **{key: value for key, value in quota.items() if key != "slots"},
        "seed": args.seed,
        "episode_variants": len(slots),
        "predicted_questions": predicted_questions,
        "predicted_new_questions_excluding_hotpot": predicted_new,
        "by_benchmark": dict(sorted(by_benchmark.items())),
        "by_cell": dict(sorted(by_cell.items())),
        "slots": slots,
    }
    dump_json(args.output, value)
    print(
        json.dumps(
            {
                "episode_variants": len(slots),
                "predicted_questions": predicted_questions,
                "predicted_new_questions_excluding_hotpot": predicted_new,
                "by_benchmark": by_benchmark,
                "by_cell": by_cell,
            },
            ensure_ascii=False,
            default=dict,
            indent=2,
        )
    )


def _regime_is_close(result: dict[str, Any]) -> bool:
    target = result["target"]
    realized = result["realized"]
    return (
        abs(float(target["concentration"]) - float(realized["concentration"])) <= 0.15
        and abs(
            float(target["evidence_overlap"])
            - float(realized["evidence_overlap"])
        )
        <= 0.12
    )


def _style_examples(episode: dict[str, Any], *, limit: int = 2) -> list[dict[str, Any]]:
    """Retain Suite-1 wording examples without leaking them into evidence."""

    result = []
    for question in episode.get("questions", [])[:limit]:
        result.append(
            {
                "question": str(question.get("question") or ""),
                "category": str(question.get("category") or ""),
            }
        )
    return result


def construct_feasible_generated_assignment(
    atoms: Sequence[EvidenceAtom],
    *,
    question_count: int,
    num_windows: int,
    concentration: str,
    overlap: str,
    seed: int,
    trials: int,
    min_arity: int = 1,
    max_arity: int = 4,
) -> dict[str, Any]:
    """Choose the smallest evidence arity that meets the frozen regime."""

    best = None
    for evidence_arity in range(min_arity, max_arity + 1):
        candidate = construct_evidence_assignment(
            atoms,
            question_count=question_count,
            num_windows=num_windows,
            concentration=concentration,
            overlap=overlap,
            seed=seed,
            evidence_arity=evidence_arity,
            trials=trials,
        )
        if best is None or candidate["objective_error"] < best["objective_error"]:
            best = candidate
        if _regime_is_close(candidate):
            return candidate
    assert best is not None
    return best


def materialize_command(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    slots = list(plan.get("slots", []))
    benchmarks = {
        str(slot["benchmark"])
        for slot in slots
        if str(slot["benchmark"]) != "hotpot"
    }
    datasets = {
        benchmark: load_dataset(args.data_root / DATASET_FILES[benchmark])
        for benchmark in benchmarks
    }
    episode_lookup = {
        (benchmark, str(episode.get("episode_id") or "")): episode
        for benchmark, dataset in datasets.items()
        for episode in dataset.get("episodes", [])
    }
    sidecars = {
        benchmark: load_evidence_sidecars(
            _default_sidecars(args.data_root, benchmark)
        )
        for benchmark in benchmarks
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ama_queue: dict[str, dict[str, Any]] = {}
    counters: Counter[str] = Counter()

    for slot_index, slot in enumerate(slots):
        benchmark = str(slot["benchmark"])
        if benchmark == "hotpot":
            slot["materialization_status"] = "needs_shared_pack"
            counters[slot["materialization_status"]] += 1
            continue

        source_episode_id = str(slot["source_episode_id"])
        episode = episode_lookup[(benchmark, source_episode_id)]
        episode = attach_sidecar_evidence(episode, sidecars[benchmark])
        nodes, total_tokens = build_raw_nodes(episode)
        atoms = build_evidence_atoms(nodes)
        windows = max(1, math.ceil(total_tokens / WINDOW_TOKENS))
        target_questions = int(slot["target_questions"])
        atom_windows = {atom.atom_id: atom.window_id for atom in atoms}
        atom_parents = {atom.atom_id: atom.raw_node_id for atom in atoms}
        question_profiles = [
            {
                "question_id": _question_id(question),
                "category": str(question.get("category") or ""),
                "evidence_node_ids": map_question_evidence(
                    episode, question, nodes
                ),
                "evidence_atom_ids": map_question_evidence_atoms(
                    episode, question, atoms
                ),
            }
            for question in episode.get("questions", [])
        ]
        evidenced = [row for row in question_profiles if row["evidence_atom_ids"]]
        if benchmark == "ama" and len(evidenced) < target_questions:
            queue = ama_queue.setdefault(
                source_episode_id,
                {
                    "benchmark": "ama",
                    "source_episode_id": source_episode_id,
                    "question_ids": [row["question_id"] for row in question_profiles],
                    "required_by_slots": [],
                },
            )
            queue["required_by_slots"].append(slot_index)
            slot["materialization_status"] = "needs_evidence_annotation"
            slot["evidenced_original_questions"] = len(evidenced)
            counters[slot["materialization_status"]] += 1
            continue

        if benchmark == "lme":
            result = construct_feasible_generated_assignment(
                atoms,
                question_count=target_questions,
                num_windows=windows,
                concentration=str(slot["concentration"]),
                overlap=str(slot["overlap"]),
                seed=args.seed + slot_index,
                trials=args.trials,
                min_arity=args.evidence_arity,
            )
            selected_atom_ids = {
                atom_id
                for row in result["question_slots"]
                for atom_id in row["evidence_atom_ids"]
            }
            result["selected_evidence_atoms"] = [
                atom.as_dict(include_text=True)
                for atom in atoms
                if atom.atom_id in selected_atom_ids
            ]
            result["question_source"] = "generated"
            result["style_examples"] = _style_examples(episode)
        else:
            result = select_existing_questions(
                question_profiles,
                atom_windows,
                question_count=target_questions,
                num_windows=windows,
                concentration=str(slot["concentration"]),
                overlap=str(slot["overlap"]),
                seed=args.seed + slot_index,
                trials=args.trials,
                unit_parents=atom_parents,
            )
            result["question_source"] = "original"
            if benchmark in {"locomo", "ama"} and not _regime_is_close(result):
                result = construct_feasible_generated_assignment(
                    atoms,
                    question_count=target_questions,
                    num_windows=windows,
                    concentration=str(slot["concentration"]),
                    overlap=str(slot["overlap"]),
                    seed=args.seed + slot_index,
                    trials=args.trials,
                )
                selected_atom_ids = {
                    atom_id
                    for row in result["question_slots"]
                    for atom_id in row["evidence_atom_ids"]
                }
                result["selected_evidence_atoms"] = [
                    atom.as_dict(include_text=True)
                    for atom in atoms
                    if atom.atom_id in selected_atom_ids
                ]
                result["question_source"] = "generated"
                result["style_examples"] = _style_examples(episode)

        assignment_name = (
            f"{slot_index:03d}-{benchmark}-{slot['cell_id']}-{slot['overlap']}.json"
        )
        assignment_path = args.output_dir / assignment_name
        close = _regime_is_close(result)
        dump_json(
            assignment_path,
            {
                "schema_version": 1,
                "benchmark": benchmark,
                "source_episode_id": source_episode_id,
                "corpus_tokens": total_tokens,
                "windows_5k": windows,
                "target_intensity_level": slot["intensity"],
                "target_intensity_5k": slot["target_intensity_5k"],
                "regime_accepted": close,
                **result,
            },
        )
        slot.update(
            {
                "assignment_file": assignment_name,
                "materialization_status": (
                    "ready_for_generation"
                    if result["question_source"] == "generated" and close
                    else "ready_original_questions" if close
                    else "needs_assignment_review"
                ),
                "realized_concentration": result["realized"]["concentration"],
                "realized_evidence_overlap": result["realized"]["evidence_overlap"],
                "assignment_objective_error": result["objective_error"],
            }
        )
        counters[slot["materialization_status"]] += 1

    queue_path = args.output_dir / "ama-evidence-queue.json"
    dump_json(
        queue_path,
        {
            "schema_version": 1,
            "source_episodes": len(ama_queue),
            "questions": sum(len(row["question_ids"]) for row in ama_queue.values()),
            "items": list(ama_queue.values()),
        },
    )
    plan["slots"] = slots
    plan["materialization"] = {
        "status_counts": dict(sorted(counters.items())),
        "assignment_directory": str(args.output_dir),
        "ama_evidence_queue": str(queue_path),
    }
    dump_json(args.output, plan)
    print(json.dumps(plan["materialization"], ensure_ascii=False, indent=2))


def hotpot_pack_command(args: argparse.Namespace) -> None:
    from .revisit_hotpot import hotpot_pack_command as run

    run(args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Construct the controlled revisit suite")
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile = subparsers.add_parser("profile", help="profile normalized Suite-1 corpora")
    profile.add_argument("--benchmark", choices=tuple(DATASET_FILES), required=True)
    profile.add_argument("--data-root", type=Path, default=DATA_ROOT)
    profile.add_argument("--output", type=Path, required=True)
    profile.add_argument("--summary", type=Path)
    profile.add_argument("--limit", type=int)
    profile.add_argument("--include-nodes", action="store_true")
    profile.set_defaults(func=profile_command)

    assignment = subparsers.add_parser(
        "assign", help="freeze evidence-node slots before question generation"
    )
    assignment.add_argument("--benchmark", choices=tuple(DATASET_FILES), required=True)
    assignment.add_argument("--episode-id", required=True)
    assignment.add_argument("--intensity", choices=tuple(INTENSITY_TARGETS), required=True)
    assignment.add_argument("--concentration", choices=tuple(CONCENTRATION_TARGETS), required=True)
    assignment.add_argument("--overlap", choices=tuple(OVERLAP_TARGETS), required=True)
    assignment.add_argument("--questions", type=int)
    assignment.add_argument("--evidence-arity", type=int, default=1)
    assignment.add_argument("--trials", type=int, default=2_000)
    assignment.add_argument("--seed", type=int, default=42)
    assignment.add_argument("--data-root", type=Path, default=DATA_ROOT)
    assignment.add_argument("--output", type=Path, required=True)
    assignment.add_argument("--include-text", action="store_true")
    assignment.set_defaults(func=assignment_command)

    select = subparsers.add_parser(
        "select", help="select original questions for a controlled regime"
    )
    select.add_argument("--benchmark", choices=tuple(DATASET_FILES), required=True)
    select.add_argument("--episode-id", required=True)
    select.add_argument("--intensity", choices=tuple(INTENSITY_TARGETS), required=True)
    select.add_argument("--concentration", choices=tuple(CONCENTRATION_TARGETS), required=True)
    select.add_argument("--overlap", choices=tuple(OVERLAP_TARGETS), required=True)
    select.add_argument("--questions", type=int)
    select.add_argument("--trials", type=int, default=10_000)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--data-root", type=Path, default=DATA_ROOT)
    select.add_argument("--output", type=Path, required=True)
    select.set_defaults(func=select_command)

    quota = subparsers.add_parser("quota", help="write the unassigned 54-episode quota")
    quota.add_argument("--output", type=Path, required=True)
    quota.set_defaults(func=quota_command)

    plan = subparsers.add_parser(
        "plan", help="bind quota slots to length-compatible Suite-1 corpora"
    )
    plan.add_argument("--quota", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--data-root", type=Path, default=DATA_ROOT)
    plan.add_argument("--seed", type=int, default=42)
    plan.set_defaults(func=plan_command)

    materialize = subparsers.add_parser(
        "materialize",
        help="select original questions or freeze generated evidence slots",
    )
    materialize.add_argument("--plan", type=Path, required=True)
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--output-dir", type=Path, required=True)
    materialize.add_argument("--data-root", type=Path, default=DATA_ROOT)
    materialize.add_argument("--evidence-arity", type=int, default=1)
    materialize.add_argument("--trials", type=int, default=5_000)
    materialize.add_argument("--seed", type=int, default=42)
    materialize.set_defaults(func=materialize_command)

    hotpot_pack = subparsers.add_parser(
        "hotpot-pack",
        help="construct shared 20k-token HotpotQA corpora and evidence assignments",
    )
    hotpot_pack.add_argument("--plan", type=Path, required=True)
    hotpot_pack.add_argument("--output", type=Path, required=True)
    hotpot_pack.add_argument("--output-dir", type=Path, required=True)
    hotpot_pack.add_argument("--dataset-output", type=Path, required=True)
    hotpot_pack.add_argument("--data-root", type=Path, default=DATA_ROOT)
    hotpot_pack.add_argument("--trials", type=int, default=5_000)
    hotpot_pack.add_argument("--seed", type=int, default=42)
    hotpot_pack.set_defaults(func=hotpot_pack_command)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
