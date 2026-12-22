"""Build shared-corpus HotpotQA assignments for the controlled revisit suite."""
from __future__ import annotations

import json
import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from memseeker.src.chunking import default_tokenizer, token_count

from .io import dump_json, load_dataset
from .revisit import (
    CONCENTRATION_TARGETS,
    DATASET_FILES,
    OVERLAP_TARGETS,
    WINDOW_TOKENS,
    build_raw_nodes,
    revisit_metrics,
)


@dataclass(frozen=True)
class HotpotSeed:
    episode_id: str
    question_id: str
    question: str
    answer: str
    category: str
    evidence_refs: tuple[dict[str, Any], ...]
    evidence_memories: tuple[dict[str, Any], ...]

    @property
    def memory_ids(self) -> frozenset[str]:
        return frozenset(str(memory["id"]) for memory in self.evidence_memories)


def _first_question(episode: dict[str, Any]) -> dict[str, Any]:
    questions = episode.get("questions", [])
    return questions[0] if isinstance(questions, list) and questions else {}


def hotpot_seeds(dataset: dict[str, Any]) -> list[HotpotSeed]:
    result = []
    for episode in dataset.get("episodes", []):
        question = _first_question(episode)
        refs = tuple((question.get("metadata") or {}).get("evidence_refs", []))
        if not 2 <= len(refs) <= 4:
            continue
        memories = {
            str(memory.get("id") or ""): memory
            for memory in episode.get("memories", [])
        }
        evidence_memory_ids = []
        valid = True
        for ref in refs:
            memory_id = str(ref.get("memory_id") or "")
            memory = memories.get(memory_id)
            start, end = ref.get("char_start"), ref.get("char_end")
            if (
                memory is None
                or not isinstance(start, int)
                or not isinstance(end, int)
                or not 0 <= start < end <= len(str(memory.get("text") or ""))
            ):
                valid = False
                break
            evidence_memory_ids.append(memory_id)
        if not valid:
            continue
        unique_memories = tuple(
            memories[memory_id] for memory_id in dict.fromkeys(evidence_memory_ids)
        )
        answers = question.get("gold_answers", [])
        if not answers:
            continue
        result.append(
            HotpotSeed(
                episode_id=str(episode.get("episode_id") or ""),
                question_id=str(question.get("idx") or ""),
                question=str(question.get("question") or ""),
                answer=str(answers[0]),
                category=str(question.get("category") or ""),
                evidence_refs=refs,
                evidence_memories=unique_memories,
            )
        )
    return result


def _select_disjoint_seeds(
    seeds: Sequence[HotpotSeed], count: int, *, rng: random.Random
) -> list[HotpotSeed]:
    shuffled = list(seeds)
    rng.shuffle(shuffled)
    selected = []
    used_memories: set[str] = set()
    for seed in shuffled:
        if seed.memory_ids & used_memories:
            continue
        selected.append(seed)
        used_memories.update(seed.memory_ids)
        if len(selected) == count:
            return selected
    raise RuntimeError(f"could not find {count} disjoint HotpotQA evidence sets")


def _repeat_counts(question_count: int, unique_count: int) -> list[int]:
    counts = [1] * unique_count
    for index in range(question_count - unique_count):
        counts[index % unique_count] += 1
    return counts


def _normalized_concentration(loads: Sequence[int]) -> float:
    total = sum(loads)
    if total <= 0 or len(loads) <= 1:
        return 0.0
    probabilities = [value / total for value in loads]
    width = len(loads)
    return (width * sum(value * value for value in probabilities) - 1) / (
        width - 1
    )


def _assign_windows(
    repeat_counts: Sequence[int],
    *,
    target: float,
    rng: random.Random,
    trials: int,
    width: int = 4,
) -> tuple[list[int], float]:
    best: tuple[float, list[int], float] | None = None

    def balanced(active_width: int) -> list[int]:
        loads = [0] * active_width
        result = [0] * len(repeat_counts)
        for index in sorted(
            range(len(repeat_counts)), key=lambda value: repeat_counts[value], reverse=True
        ):
            window = min(range(active_width), key=lambda value: loads[value])
            result[index] = window
            loads[window] += repeat_counts[index]
        return result

    candidates = [[0] * len(repeat_counts)]
    candidates.extend(balanced(active_width) for active_width in range(1, width + 1))
    candidates.extend(
        [rng.randrange(width) for _ in repeat_counts]
        for _ in range(max(1, trials))
    )
    for assignments in candidates:
        loads = [0] * width
        for window, count in zip(assignments, repeat_counts):
            loads[window] += count
        realized = _normalized_concentration(loads)
        error = abs(realized - target)
        if best is None or error < best[0]:
            best = (error, assignments, realized)
    assert best is not None
    return best[1], best[2]


def _truncate_tokens(text: str, limit: int, tokenizer: Any) -> str:
    if tokenizer is None:
        return text[: limit * 3]
    tokens = tokenizer.encode(text)
    if len(tokens) <= limit:
        return text
    return str(tokenizer.decode(tokens[:limit]))


def _compose_window(
    support_memories: Sequence[dict[str, Any]],
    distractors: Sequence[dict[str, Any]],
    *,
    token_target: int,
    tokenizer: Any,
) -> tuple[str, dict[str, int], int]:
    blocks: list[tuple[str, str]] = []
    seen: set[str] = set()
    for memory in [*support_memories, *distractors]:
        memory_id = str(memory.get("id") or "")
        if not memory_id or memory_id in seen:
            continue
        seen.add(memory_id)
        blocks.append((memory_id, str(memory.get("text") or "")))
    starts: dict[str, int] = {}
    parts: list[str] = []
    cursor = 0
    for memory_id, text in blocks:
        separator = "\n\n" if parts else ""
        candidate = "".join(parts) + separator + text
        if token_count(candidate, tokenizer) > token_target:
            remaining = token_target - token_count("".join(parts) + separator, tokenizer)
            if remaining > 32:
                starts[memory_id] = cursor + len(separator)
                parts.append(separator + _truncate_tokens(text, remaining, tokenizer))
            break
        starts[memory_id] = cursor + len(separator)
        parts.append(separator + text)
        cursor += len(separator) + len(text)
    composed = "".join(parts)
    return composed, starts, token_count(composed, tokenizer)


def _native_evidence_units(
    episode: dict[str, Any], nodes: Sequence[Any], tokenizer: Any
) -> tuple[list[dict[str, Any]], list[list[str]], dict[str, int], dict[str, str]]:
    """Use Hotpot's native sentence spans instead of lossy fixed atom bins."""

    memories = {
        str(memory["id"]): str(memory.get("text") or "")
        for memory in episode.get("memories", [])
    }
    global_bases = {
        memory_id: min(
            node.global_token_start - node.local_token_start
            for node in nodes
            if node.memory_id == memory_id
        )
        for memory_id in memories
    }
    units: dict[str, dict[str, Any]] = {}
    evidence_sets = []
    unit_windows: dict[str, int] = {}
    unit_parents: dict[str, str] = {}
    for question in episode.get("questions", []):
        question_units = []
        for ref in (question.get("metadata") or {}).get("evidence_refs", []):
            memory_id = str(ref["memory_id"])
            char_start, char_end = int(ref["char_start"]), int(ref["char_end"])
            text = memories[memory_id]
            local_start = token_count(text[:char_start], tokenizer)
            local_end = token_count(text[:char_end], tokenizer)
            global_start = global_bases[memory_id] + local_start
            global_end = global_bases[memory_id] + local_end
            overlapping = [
                node
                for node in nodes
                if node.memory_id == memory_id
                and node.local_token_start < local_end
                and local_start < node.local_token_end
            ]
            if not overlapping:
                raise RuntimeError(f"native evidence did not map to a node: {ref}")
            raw_node_id = overlapping[0].node_id
            atom_id = f"H:{memory_id}:{char_start}:{char_end}"
            evidence_text = text[char_start:char_end]
            units.setdefault(
                atom_id,
                {
                    "atom_id": atom_id,
                    "raw_node_id": raw_node_id,
                    "memory_id": memory_id,
                    "local_token_start": local_start,
                    "local_token_end": local_end,
                    "global_token_start": global_start,
                    "global_token_end": global_end,
                    "window_id": global_start // WINDOW_TOKENS,
                    "text_sha256": hashlib.sha256(
                        evidence_text.encode("utf-8")
                    ).hexdigest(),
                    "text": evidence_text,
                    "unit_type": "native_supporting_sentence",
                },
            )
            unit_windows[atom_id] = global_start // WINDOW_TOKENS
            unit_parents[atom_id] = raw_node_id
            question_units.append(atom_id)
        evidence_sets.append(sorted(set(question_units)))
    return list(units.values()), evidence_sets, unit_windows, unit_parents


def build_shared_pack(
    seeds: Sequence[HotpotSeed],
    all_memories: Sequence[dict[str, Any]],
    *,
    pack_id: str,
    question_count: int,
    concentration: str,
    overlap: str,
    seed: int,
    trials: int = 5_000,
    window_count: int = 4,
) -> dict[str, Any]:
    rng = random.Random(seed)
    target_overlap = OVERLAP_TARGETS[overlap]
    # Never create more than one generated variant from a native question.
    # For the high-overlap stratum, 50% reuse remains inside the declared
    # 0.55 +/- 0.12 tolerance and avoids near-duplicate generated variants.
    unique_count = max(
        1,
        math.ceil(question_count / 2),
        round(question_count * (1.0 - target_overlap)),
    )
    selected = _select_disjoint_seeds(seeds, unique_count, rng=rng)
    repeats = _repeat_counts(question_count, unique_count)
    assignments, planned_c = _assign_windows(
        repeats,
        target=CONCENTRATION_TARGETS[concentration],
        rng=rng,
        trials=trials,
        width=window_count,
    )

    support_by_window: list[list[dict[str, Any]]] = [
        [] for _ in range(window_count)
    ]
    for item, window in zip(selected, assignments):
        support_by_window[window].extend(item.evidence_memories)
    forbidden = {memory_id for item in selected for memory_id in item.memory_ids}
    distractor_pool = [
        memory
        for memory in all_memories
        if str(memory.get("id") or "") not in forbidden
    ]
    rng.shuffle(distractor_pool)
    tokenizer = default_tokenizer()
    separator_tokens = token_count("\n\n", tokenizer)
    per_window_target = (
        window_count * WINDOW_TOKENS - (window_count - 1) * separator_tokens
    ) // window_count
    memories = []
    source_starts: list[dict[str, int]] = []
    distractor_cursor = 0
    for window in range(window_count):
        # A generous independent slice is enough to fill one 5k window while
        # keeping supporting paragraphs at the front and therefore in-bin.
        options = distractor_pool[distractor_cursor : distractor_cursor + 80]
        distractor_cursor += 80
        text, starts, _ = _compose_window(
            support_by_window[window],
            options,
            token_target=per_window_target,
            tokenizer=tokenizer,
        )
        memory_id = f"{pack_id}:window-{window}"
        memories.append(
            {
                "id": memory_id,
                "text": text,
                "created_at": "",
                "metadata": {
                    "window_index": window,
                    "source": "hotpotqa-shared",
                },
            }
        )
        source_starts.append(starts)

    memory_locations: dict[str, tuple[str, int]] = {}
    for window, starts in enumerate(source_starts):
        target_memory_id = str(memories[window]["id"])
        for source_memory_id, char_start in starts.items():
            memory_locations[source_memory_id] = (target_memory_id, char_start)
    for item in selected:
        missing = item.memory_ids - memory_locations.keys()
        if missing:
            raise RuntimeError(f"support paragraphs were truncated from {pack_id}: {missing}")

    questions = []
    slot_seeds: list[tuple[HotpotSeed, int]] = []
    for item, count in zip(selected, repeats):
        for occurrence in range(count):
            remapped_refs = []
            for ref in item.evidence_refs:
                source_memory_id = str(ref["memory_id"])
                target_memory_id, block_start = memory_locations[source_memory_id]
                remapped_refs.append(
                    {
                        **ref,
                        "memory_id": target_memory_id,
                        "char_start": block_start + int(ref["char_start"]),
                        "char_end": block_start + int(ref["char_end"]),
                        "provenance": "hotpotqa_shared_remap",
                    }
                )
            query_id = f"{pack_id}:q{len(questions) + 1:03d}"
            questions.append(
                {
                    "idx": query_id,
                    "question": item.question,
                    "gold_answers": [item.answer],
                    "category": item.category,
                    "judge": {
                        "type": "hotpotqa_llm",
                        "diagnostic": "hotpotqa_official",
                    },
                    "metadata": {
                        "evidence_refs": remapped_refs,
                        "source_episode_id": item.episode_id,
                        "source_question_id": item.question_id,
                        "source_occurrence": occurrence,
                        "generation_required": occurrence > 0,
                    },
                }
            )
            slot_seeds.append((item, occurrence))

    episode = {"episode_id": pack_id, "memories": memories, "questions": questions}
    nodes, total_tokens = build_raw_nodes(episode)
    evidence_units, evidence_sets, atom_windows, atom_parents = _native_evidence_units(
        episode, nodes, tokenizer
    )
    if any(not values for values in evidence_sets):
        raise RuntimeError(f"{pack_id}: at least one question lost all evidence")
    num_windows = max(1, math.ceil(total_tokens / WINDOW_TOKENS))
    metrics = revisit_metrics(
        evidence_sets,
        atom_windows,
        num_windows=num_windows,
        unit_parents=atom_parents,
    )
    question_slots = []
    fixed_questions = []
    for index, (question, evidence_ids, seed_row) in enumerate(
        zip(questions, evidence_sets, slot_seeds), start=1
    ):
        item, occurrence = seed_row
        generation_required = occurrence > 0
        question_slots.append(
            {
                "slot_id": f"q{index:03d}",
                "question_id": question["idx"],
                "evidence_atom_ids": evidence_ids,
                "evidence_node_ids": sorted(
                    {atom_parents[atom_id] for atom_id in evidence_ids}
                ),
                "generation_required": generation_required,
                "seed_question": item.question,
                "seed_answer": item.answer,
            }
        )
        if not generation_required:
            fixed_questions.append(question)
    target = {
        "concentration_level": concentration,
        "concentration": CONCENTRATION_TARGETS[concentration],
        "overlap_level": overlap,
        "evidence_overlap": target_overlap,
        "unique_native_questions": unique_count,
    }
    objective_error = abs(metrics["concentration"] - target["concentration"]) + abs(
        metrics["evidence_overlap"] - target["evidence_overlap"]
    )
    accepted = (
        abs(metrics["concentration"] - target["concentration"]) <= 0.15
        and abs(metrics["evidence_overlap"] - target["evidence_overlap"]) <= 0.12
    )
    return {
        "schema_version": 1,
        "benchmark": "hotpot",
        "source_episode_id": pack_id,
        "corpus_tokens": total_tokens,
        "windows_5k": num_windows,
        "question_source": "mixed",
        "regime_accepted": accepted,
        "target": target,
        "realized": metrics,
        "planned_query_concentration": planned_c,
        "objective_error": objective_error,
        "episode": episode,
        "fixed_questions": fixed_questions,
        "question_slots": question_slots,
        "style_examples": [
            {"question": item.question, "category": item.category}
            for item in selected[:3]
        ],
        "selected_evidence_atoms": [
            atom for atom in evidence_units
        ],
    }


def hotpot_pack_command(args: Any) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    dataset = load_dataset(args.data_root / DATASET_FILES["hotpot"])
    seeds = hotpot_seeds(dataset)
    all_memories = [
        memory
        for episode in dataset.get("episodes", [])
        for memory in episode.get("memories", [])
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    packed_episodes = []
    counts: Counter[str] = Counter()
    for slot_index, slot in enumerate(plan.get("slots", [])):
        if str(slot.get("benchmark")) != "hotpot":
            continue
        pack_id = f"hotpot-shared-{slot_index:03d}"
        question_count = int(slot["target_questions"])
        window_count = 4
        # With four queries, 55% exact reuse leaves only two unique evidence
        # sets, whose lowest possible four-window concentration is 1/3.  Scale
        # both Q and corpus length by four to preserve medium intensity while
        # making the low-concentration/high-overlap cell feasible.
        if (
            question_count == 4
            and str(slot["concentration"]) == "low"
            and str(slot["overlap"]) == "high"
        ):
            question_count = 16
            window_count = 16
            slot["target_questions"] = question_count
            slot["target_corpus_tokens"] = window_count * WINDOW_TOKENS
            slot["feasibility_expansion"] = "Q4/W4 -> Q16/W16"
        assignment = build_shared_pack(
            seeds,
            all_memories,
            pack_id=pack_id,
            question_count=question_count,
            concentration=str(slot["concentration"]),
            overlap=str(slot["overlap"]),
            seed=args.seed + slot_index,
            trials=args.trials,
            window_count=window_count,
        )
        assignment["target_intensity_level"] = str(slot["intensity"])
        assignment["target_intensity_5k"] = float(slot["target_intensity_5k"])
        filename = (
            f"{slot_index:03d}-hotpot-{slot['cell_id']}-{slot['overlap']}.json"
        )
        dump_json(args.output_dir / filename, assignment)
        status = (
            "ready_mixed_questions"
            if assignment["regime_accepted"]
            else "needs_assignment_review"
        )
        slot.update(
            {
                "source_episode_id": pack_id,
                "assignment_file": filename,
                "materialization_status": status,
                "realized_concentration": assignment["realized"]["concentration"],
                "realized_evidence_overlap": assignment["realized"]["evidence_overlap"],
                "assignment_objective_error": assignment["objective_error"],
            }
        )
        counts[status] += 1
        packed_episodes.append(assignment["episode"])
    dump_json(
        args.dataset_output,
        {
            "schema_version": 1,
            "benchmark": "hotpotqa-shared",
            "status": "question_scaffold_requires_generated_variant_merge",
            "episodes": packed_episodes,
        },
    )
    plan["hotpot_materialization"] = {
        "status_counts": dict(sorted(counts.items())),
        "dataset": str(args.dataset_output),
    }
    plan["predicted_questions"] = sum(
        int(slot.get("target_questions") or 0) for slot in plan.get("slots", [])
    )
    if isinstance(plan.get("materialization"), dict):
        plan["materialization"]["status_counts"] = dict(
            sorted(
                Counter(
                    str(slot.get("materialization_status") or "unknown")
                    for slot in plan.get("slots", [])
                ).items()
            )
        )
    dump_json(args.output, plan)
    print(json.dumps(plan["hotpot_materialization"], ensure_ascii=False, indent=2))
