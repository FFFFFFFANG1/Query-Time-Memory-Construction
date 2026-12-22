"""Generate evidence-grounded questions for the controlled revisit suite.

The input is an immutable evidence assignment produced by ``bench.revisit``.
Generation is deliberately downstream of assignment: a model may verbalize a
question, but it cannot choose where the question lands in the corpus or which
evidence units are reused.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Sequence

from .io import dump_json, load_dataset, recover_jsonl, write_jsonl_row
from .llm import ChatModel
from .prompts import ACCURACY_PROMPT, AMA_JUDGE, HOTPOTQA_JUDGE
from .query_dedup import OpenAIQueryEmbedder, QueryRecord, SemanticQueryDeduplicator
from .scoring import _yes_no, hotpot_answer_metrics, parse_json


GENERATOR_SYSTEM = """You create a natural textual-memory QA item from fixed evidence.
Use every REQUIRED evidence passage and do not use outside facts. The question must
require the passages to answer, but must not mention passage IDs, evidence, text,
passages, context, memory, a corpus, or this instruction. Ask as if the remembered
information were naturally available to the respondent. Give a concise oracle
answer and a plausible hard negative answer. Do not expose chain-of-thought.
Return JSON only with keys: question, answer, hard_negative, reasoning_type,
used_evidence_ids, answer_support."""


VERIFIER_SYSTEM = """You validate a generated textual-memory QA item using only the
fixed evidence. Calculations, comparison, temporal ordering, and aggregation from
the supplied facts are allowed. Reject if the question is unnatural, ambiguous,
refers to "the text", "the passage", "the context", or "the memory", leaks passage
IDs, can be answered without all REQUIRED passages, uses outside
facts, or if the oracle answer is unsupported. Also reject if the hard negative is
actually correct. When a SOURCE QUESTION is supplied, reject superficial
paraphrases: the candidate must ask for a different relation, direction, entity,
attribute, comparison, or answer while remaining supported by the same evidence.
Do not expose chain-of-thought.
Return JSON only with keys: accepted (boolean), answer (brief independently derived
answer), required_evidence_ids (minimal sufficient list), reason (brief),
hard_negative_is_wrong (boolean)."""


REASONING_TYPES = (
    "single-hop factual",
    "multi-hop composition",
    "temporal comparison",
    "set aggregation",
    "attribute comparison",
)


def _as_ids(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def _render_evidence(atom_ids: list[str], atoms: dict[str, dict[str, Any]]) -> str:
    blocks = []
    for atom_id in atom_ids:
        atom = atoms[atom_id]
        blocks.append(f"[{atom_id}]\n{str(atom.get('text') or '').strip()}")
    return "\n\n".join(blocks)


def _style_example(assignment: dict[str, Any]) -> str:
    examples = assignment.get("style_examples")
    if isinstance(examples, list) and examples:
        row = examples[0]
        if isinstance(row, dict):
            return str(row.get("question") or "")
        return str(row)
    benchmark = str(assignment.get("benchmark") or "memory")
    return f"Write in the concise question style of the {benchmark} benchmark."


def generation_prompt(
    assignment: dict[str, Any],
    slot: dict[str, Any],
    atoms: dict[str, dict[str, Any]],
    *,
    avoid_questions: Sequence[str] = (),
) -> str:
    atom_ids = _as_ids(slot.get("evidence_atom_ids"))
    ordinal = int(str(slot.get("slot_id", "q001")).lstrip("q") or 1)
    reasoning_type = (
        "single-hop factual"
        if len(atom_ids) == 1
        else REASONING_TYPES[1 + (ordinal - 1) % (len(REASONING_TYPES) - 1)]
    )
    avoid_block = ""
    if avoid_questions:
        rendered = "\n".join(
            f"- {question}" for question in list(avoid_questions)[-12:]
        )
        avoid_block = (
            "\nREJECTED NEAR-DUPLICATE QUERIES (negative examples):\n"
            f"{rendered}\n"
            "Do not paraphrase these questions, preserve their information need "
            "with narrower or broader qualifiers, or ask for the same answer via "
            "the same distinguishing relation. Silently infer what answer each "
            "negative example demands, then choose a different answer-bearing "
            "fact from the evidence. Change the relation and the answer, not just "
            "the wording or how many attributes are requested. Useful alternatives "
            "include identifying an entity from an attribute, asking for a named "
            "source or venue, a cause, a purpose, a location, or a consequence when "
            "that information is literally present. Never bundle a previously "
            "asked fact with extra fields merely to make it look different.\n"
        )
    return (
        f"SOURCE BENCHMARK: {assignment.get('benchmark', '')}\n"
        f"STYLE GUIDANCE: {_style_example(assignment)}\n"
        f"PREFERRED REASONING TYPE: {reasoning_type}\n"
        f"REQUIRED EVIDENCE IDS: {json.dumps(atom_ids, ensure_ascii=False)}\n"
        f"SOURCE QUESTION TO DIFFERENTIATE FROM: "
        f"{slot.get('seed_question', '(none)')}\n"
        "If a source question is supplied, create a meaningfully different "
        "question, not a superficial paraphrase. Prefer reversing the source "
        "relation so the answer changes, asking for a different evidence-backed "
        "attribute, or requesting a concise multi-field answer that makes every "
        "required passage necessary. Do not add unsupported constraints merely "
        "to make the wording look different. Never inherit a relation or premise "
        "from the source question unless it is explicitly supported by the fixed "
        "evidence. When passages independently describe different entities, prefer "
        "an explicit attribute comparison: ask which stated roles or attributes "
        "the entities share and which entity has an additional stated attribute, "
        "or ask which entity has a named distinguishing attribute and one attribute "
        "of the other. Include every requested value in the answer. This comparison "
        "must use only attributes literally present in the evidence.\n"
        f"{avoid_block}\n"
        f"EVIDENCE:\n{_render_evidence(atom_ids, atoms)}"
    )


def verification_prompt(
    slot: dict[str, Any], atoms: dict[str, dict[str, Any]], candidate: dict[str, Any]
) -> str:
    atom_ids = _as_ids(slot.get("evidence_atom_ids"))
    return (
        f"REQUIRED EVIDENCE IDS: {json.dumps(atom_ids, ensure_ascii=False)}\n\n"
        f"EVIDENCE:\n{_render_evidence(atom_ids, atoms)}\n\n"
        f"SOURCE QUESTION TO DIFFERENTIATE FROM:\n"
        f"{slot.get('seed_question', '(none)')}\n"
        f"SOURCE ANSWER:\n{slot.get('seed_answer', '(none)')}\n\n"
        f"CANDIDATE:\n{json.dumps(candidate, ensure_ascii=False)}"
    )


def structurally_valid(
    candidate: dict[str, Any], required_ids: list[str]
) -> tuple[bool, str]:
    question = str(candidate.get("question") or "").strip()
    answer = str(candidate.get("answer") or "").strip()
    hard_negative = str(candidate.get("hard_negative") or "").strip()
    used = _as_ids(candidate.get("used_evidence_ids"))
    if not question or not answer or not hard_negative:
        return False, "missing question, answer, or hard_negative"
    if answer.casefold() == hard_negative.casefold():
        return False, "hard_negative equals answer"
    if set(used) != set(required_ids) or len(used) != len(required_ids):
        return False, "used_evidence_ids must equal the fixed assignment"
    lowered = question.casefold()
    if any(atom_id.casefold() in lowered for atom_id in required_ids):
        return False, "question leaks an evidence ID"
    forbidden = ("provided text", "the text", "the passage", "the context", "the memory")
    if any(phrase in lowered for phrase in forbidden):
        return False, "question contains benchmark-context language"
    return True, ""


class RevisitQuestionGenerator:
    """Thread-local Flash generator plus independent Pro verifier."""

    def __init__(self, *, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.local = threading.local()

    def _models(self) -> tuple[ChatModel, ChatModel]:
        if not hasattr(self.local, "flash"):
            flash = ChatModel.from_agent_env()
            flash.disable_thinking = True
            pro = ChatModel.from_judge_env()
            pro.disable_thinking = True
            self.local.flash = flash
            self.local.pro = pro
        return self.local.flash, self.local.pro

    @staticmethod
    def _call(
        model: ChatModel, *, prompt: str, system: str, max_tokens: int
    ) -> tuple[dict[str, Any], dict[str, int], float]:
        raw = model.complete(prompt=prompt, system=system, max_tokens=max_tokens)
        return parse_json(raw), dict(model.last_usage), float(model.last_latency_s)

    def generate(
        self,
        assignment: dict[str, Any],
        slot: dict[str, Any],
        atoms: dict[str, dict[str, Any]],
        *,
        prior_feedback: str = "",
        avoid_questions: Sequence[str] = (),
    ) -> dict[str, Any]:
        flash, pro = self._models()
        required_ids = _as_ids(slot.get("evidence_atom_ids"))
        feedback = prior_feedback
        attempts: list[dict[str, Any]] = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                prompt = generation_prompt(
                    assignment,
                    slot,
                    atoms,
                    avoid_questions=avoid_questions,
                )
                if feedback:
                    prompt += f"\n\nPREVIOUS ATTEMPT FAILED: {feedback}\nCreate a different item."
                candidate, gen_usage, gen_latency = self._call(
                    flash, prompt=prompt, system=GENERATOR_SYSTEM, max_tokens=1000
                )
                valid, structural_reason = structurally_valid(candidate, required_ids)
                if not valid:
                    attempts.append(
                        {
                            "attempt": attempt,
                            "stage": "structural",
                            "accepted": False,
                            "reason": structural_reason,
                            "generation_usage": gen_usage,
                            "generation_latency_s": gen_latency,
                        }
                    )
                    feedback = structural_reason
                    continue
                verified, verify_usage, verify_latency = self._call(
                    pro,
                    prompt=verification_prompt(slot, atoms, candidate),
                    system=VERIFIER_SYSTEM,
                    max_tokens=900,
                )
                minimal = _as_ids(verified.get("required_evidence_ids"))
                accepted = (
                    bool(verified.get("accepted"))
                    and bool(verified.get("hard_negative_is_wrong"))
                    and set(minimal) == set(required_ids)
                    and len(minimal) == len(required_ids)
                )
                reason = str(verified.get("reason") or "").strip()
                verifier_answer = str(verified.get("answer") or "").strip()
                if not accepted:
                    if bool(verified.get("accepted")) and (
                        set(minimal) != set(required_ids)
                        or len(minimal) != len(required_ids)
                    ):
                        omitted = sorted(set(required_ids) - set(minimal))
                        reason = (
                            "The verifier found the candidate answerable without every "
                            f"required evidence passage; omitted IDs: {omitted}. Ask a "
                            "different relation or a concise multi-field question whose "
                            "answer genuinely requires every assigned passage."
                        )
                    elif bool(verified.get("accepted")) and not bool(
                        verified.get("hard_negative_is_wrong")
                    ):
                        reason = "The verifier found the hard negative potentially correct."
                judge_gate = None
                if accepted:
                    benchmark = str(assignment.get("benchmark") or "")
                    judge_template = {
                        "hotpot": HOTPOTQA_JUDGE,
                        "ama": AMA_JUDGE,
                    }.get(benchmark, ACCURACY_PROMPT)
                    common = {
                        "question": str(candidate["question"]),
                        "gold_answer": verifier_answer,
                    }
                    if benchmark == "ama":
                        oracle_raw = pro.complete(
                            prompt=judge_template.format(
                                context="",
                                **common,
                                generated_answer=str(candidate["answer"]),
                            ),
                            system="",
                            max_tokens=300,
                        )
                        oracle_usage = dict(pro.last_usage)
                        oracle_latency = float(pro.last_latency_s)
                        negative_raw = pro.complete(
                            prompt=judge_template.format(
                                context="",
                                **common,
                                generated_answer=str(candidate["hard_negative"]),
                            ),
                            system="",
                            max_tokens=300,
                        )
                        negative_usage = dict(pro.last_usage)
                        negative_latency = float(pro.last_latency_s)
                        oracle_label = (
                            "CORRECT" if _yes_no(oracle_raw) == "yes" else "WRONG"
                        )
                        negative_label = (
                            "CORRECT" if _yes_no(negative_raw) == "yes" else "WRONG"
                        )
                    else:
                        oracle_judgment, oracle_usage, oracle_latency = self._call(
                            pro,
                            prompt=judge_template.format(
                                **common, generated_answer=str(candidate["answer"])
                            ),
                            system="",
                            max_tokens=300,
                        )
                        negative_judgment, negative_usage, negative_latency = self._call(
                            pro,
                            prompt=judge_template.format(
                                **common,
                                generated_answer=str(candidate["hard_negative"]),
                            ),
                            system="",
                            max_tokens=300,
                        )
                        oracle_label = str(
                            oracle_judgment.get("label") or ""
                        ).upper()
                        negative_label = str(
                            negative_judgment.get("label") or ""
                        ).upper()
                    judge_gate = {
                        "judge_type": {
                            "hotpot": "hotpotqa_llm",
                            "ama": "ama_official",
                        }.get(benchmark, "aml_binary"),
                        "oracle_label": oracle_label,
                        "hard_negative_label": negative_label,
                        "oracle_usage": oracle_usage,
                        "hard_negative_usage": negative_usage,
                        "oracle_latency_s": oracle_latency,
                        "hard_negative_latency_s": negative_latency,
                    }
                    if benchmark == "hotpot":
                        judge_gate["official_diagnostic"] = {
                            "oracle": hotpot_answer_metrics(
                                str(candidate["answer"]), verifier_answer
                            ),
                            "hard_negative": hotpot_answer_metrics(
                                str(candidate["hard_negative"]), verifier_answer
                            ),
                        }
                    accepted = oracle_label == "CORRECT" and negative_label == "WRONG"
                    if not accepted:
                        reason = "LLM judge gate rejected oracle or accepted hard negative"
                attempts.append(
                    {
                        "attempt": attempt,
                        "stage": "pro_verify",
                        "accepted": accepted,
                        "reason": reason,
                        "generation_usage": gen_usage,
                        "verification_usage": verify_usage,
                        "generation_latency_s": gen_latency,
                        "verification_latency_s": verify_latency,
                        "llm_judge_gate": judge_gate,
                        "candidate_question": str(candidate["question"]).strip(),
                        "candidate_answer": str(candidate["answer"]).strip(),
                    }
                )
                if accepted:
                    return {
                        "status": "verified",
                        "question": str(candidate["question"]).strip(),
                        "answer": verifier_answer or str(candidate["answer"]).strip(),
                        "draft_answer": str(candidate["answer"]).strip(),
                        "hard_negative": str(candidate["hard_negative"]).strip(),
                        "reasoning_type": str(candidate.get("reasoning_type") or "").strip(),
                        "evidence_atom_ids": required_ids,
                        "attempts": attempts,
                    }
                feedback = reason or "the independent verifier rejected the item"
            except Exception as exc:
                feedback = f"{type(exc).__name__}: {exc}"
                attempts.append(
                    {
                        "attempt": attempt,
                        "stage": "error",
                        "accepted": False,
                        "reason": feedback,
                    }
                )
                if attempt < self.max_attempts:
                    time.sleep(min(20.0, 2.0**attempt))
        return {"status": "unresolved", "evidence_atom_ids": required_ids, "attempts": attempts}


Task = tuple[Path, dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]


def assignment_tasks(
    paths: Iterable[Path], *, include_review: bool = False
) -> list[Task]:
    tasks = []
    for path in sorted(paths):
        assignment = json.loads(path.read_text(encoding="utf-8"))
        if assignment.get("question_source") not in {"generated", "mixed"}:
            continue
        if assignment.get("regime_accepted") is False and not include_review:
            continue
        atoms = {
            str(atom["atom_id"]): atom
            for atom in assignment.get("selected_evidence_atoms", [])
        }
        for slot in assignment.get("question_slots", []):
            if slot.get("generation_required") is False:
                continue
            required = _as_ids(slot.get("evidence_atom_ids"))
            missing = [atom_id for atom_id in required if atom_id not in atoms]
            if missing:
                raise ValueError(f"{path}: missing evidence atoms {missing}")
            tasks.append((path, assignment, slot, atoms))
    return tasks


def _task_id(path: Path, slot: dict[str, Any]) -> str:
    return f"{path.stem}:{slot.get('slot_id', '')}"


def _evidence_revision(slot: dict[str, Any]) -> int:
    return len(slot.get("evidence_repair_history") or [])


def _gold_answer(question: dict[str, Any]) -> str:
    answers = question.get("gold_answers", [])
    return str(answers[0]) if isinstance(answers, list) and answers else ""


def latest_task_rows(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return the last durable checkpoint row for each generation task."""

    latest = {}
    for row in rows:
        task_id = str(row.get("task_id") or "")
        if task_id:
            latest[task_id] = row
    return latest


def duplicate_examples(row: dict[str, Any]) -> list[str]:
    """Recover negative examples from a prior refill checkpoint."""

    result = []
    for history in row.get("refill_history", []):
        if not isinstance(history, dict):
            continue
        gate = history.get("semantic_dedup_gate") or {}
        values = [history.get("question"), gate.get("duplicate_question")]
        for attempt in history.get("generation_attempts", []):
            reason = str(attempt.get("reason") or "").casefold()
            if any(
                marker in reason
                for marker in ("paraphrase", "same relation", "same answer", "superficial")
            ):
                values.append(attempt.get("candidate_question"))
        for value in values:
            question = str(value or "").strip()
            if question and question not in result:
                result.append(question)
    return result[-12:]


def seed_deduplicator(
    deduplicator: SemanticQueryDeduplicator,
    paths: Iterable[Path],
    existing: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Audit native/resumed questions and return generated rows to invalidate."""

    native_by_episode: dict[str, list[QueryRecord]] = {}
    revisions: dict[str, int] = {}
    for path in sorted(set(paths)):
        assignment = json.loads(path.read_text(encoding="utf-8"))
        # A source corpus may be reused by several controlled episode variants.
        # Duplicate scope is the materialized episode, not the source corpus.
        episode_id = path.stem
        native_by_episode.setdefault(episode_id, [])
        for slot in assignment.get("question_slots", []):
            revisions[_task_id(path, slot)] = _evidence_revision(slot)
        for question in assignment.get("fixed_questions", []):
            native_by_episode[episode_id].append(
                QueryRecord(
                    record_id=f"native:{question.get('idx', '')}",
                    question=str(question.get("question") or ""),
                    answer=_gold_answer(question),
                )
            )
    resumed_by_episode: dict[str, list[QueryRecord]] = {}
    trusted_by_episode: dict[str, list[QueryRecord]] = {}
    for row in latest_task_rows(existing).values():
        if row.get("status") != "verified" or not row.get("question"):
            continue
        task_id = str(row.get("task_id") or "")
        if int(row.get("evidence_revision") or 0) != revisions.get(task_id, 0):
            continue
        episode_id = Path(
            str(row.get("assignment_file") or row.get("source_episode_id") or "")
        ).stem
        target = (
            trusted_by_episode
            if (row.get("semantic_dedup_gate") or {}).get("accepted") is True
            else resumed_by_episode
        )
        target.setdefault(episode_id, []).append(
            QueryRecord(
                record_id=task_id,
                question=str(row.get("question") or ""),
                answer=str(row.get("answer") or ""),
            )
        )
    invalidated: dict[str, dict[str, Any]] = {}
    for episode_id, records in native_by_episode.items():
        deduplicator.seed_episode(episode_id, records)
        audit = deduplicator.audit_episode(episode_id)
        if audit["duplicates"]:
            pairs = ", ".join(
                f"{row['record_id']}~{row['candidate_record_id']}"
                for row in audit["duplicates"]
            )
            raise ValueError(
                f"{episode_id}: semantic duplicates in native queries: {pairs}"
            )
        # A durable accepted gate proves that this row was compared against all
        # previously indexed and same-round candidates before commit.  Re-seed
        # it directly; only legacy rows without that proof need another LLM pass.
        deduplicator.seed_episode(
            episode_id, trusted_by_episode.get(episode_id, [])
        )
        decisions = deduplicator.filter_batch(
            episode_id, resumed_by_episode.get(episode_id, [])
        )
        invalidated.update(
            {
                task_id: decision
                for task_id, decision in decisions.items()
                if not decision["accepted"]
            }
        )
    return invalidated


def merge_verified_questions(
    dataset: dict[str, Any],
    paths: Iterable[Path],
    generated_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Replace generated scaffold slots with their latest verified variants."""

    latest = latest_task_rows(generated_rows)
    slot_targets: dict[str, tuple[str, str]] = {}
    for path, assignment, slot, _ in assignment_tasks(paths):
        task_id = _task_id(path, slot)
        slot_targets[task_id] = (
            str(assignment.get("source_episode_id") or ""),
            str(slot.get("question_id") or ""),
        )
    missing = sorted(
        task_id
        for task_id in slot_targets
        if latest.get(task_id, {}).get("status") != "verified"
    )
    if missing:
        raise ValueError(f"cannot merge: {len(missing)} generated slots are not verified")

    questions = {
        (str(episode.get("episode_id") or ""), str(question.get("idx") or "")): question
        for episode in dataset.get("episodes", [])
        for question in episode.get("questions", [])
    }
    for task_id, (episode_id, question_id) in slot_targets.items():
        target = questions.get((episode_id, question_id))
        if target is None:
            raise ValueError(f"cannot merge {task_id}: missing dataset question {question_id}")
        row = latest[task_id]
        target["question"] = str(row["question"])
        target["gold_answers"] = [str(row["answer"])]
        metadata = target.setdefault("metadata", {})
        metadata.update(
            {
                "generation_required": False,
                "generated_variant": True,
                "generation_task_id": task_id,
                "reasoning_type": str(row.get("reasoning_type") or ""),
                "hard_negative": str(row.get("hard_negative") or ""),
                "evidence_atom_ids": list(row.get("evidence_atom_ids") or []),
            }
        )

    total_questions = sum(
        len(episode.get("questions", [])) for episode in dataset.get("episodes", [])
    )
    dataset["status"] = "verified_generated_variants_merged"
    dataset["generation"] = {
        "generated_variants": len(slot_targets),
        "native_questions": total_questions - len(slot_targets),
        "total_questions": total_questions,
        "semantic_dedup": "bge-m3-recall-plus-llm-judge",
    }
    return dataset


def merge_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Merge latest verified revisit questions into a dataset scaffold"
    )
    parser.add_argument("--assignment-dir", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--dataset-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", default="hotpot")
    args = parser.parse_args(argv)

    paths = list(args.assignment_dir.glob(f"*-{args.benchmark}-*.json"))
    generated, _ = recover_jsonl(args.generated)
    dataset = load_dataset(args.dataset_input)
    merged = merge_verified_questions(dataset, paths, generated)
    dump_json(args.output, merged)
    print(json.dumps(merged["generation"], ensure_ascii=False, indent=2))


def _atom_richness(atom: Any) -> tuple[int, int, str]:
    """Prefer information-dense replacement atoms, deterministically."""

    text = str(atom.text or "")
    words = re.findall(r"[\w'-]+", text.casefold())
    clauses = sum(text.count(mark) for mark in (".", ";", ":", ","))
    return (len(set(words)) + 4 * clauses, len(words), atom.atom_id)


def repair_stalled_evidence(
    *,
    assignment_dir: Path,
    generated_path: Path,
    benchmark: str,
    data_root: Path,
    min_failures: int = 3,
    task_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Swap stalled evidence atoms without changing the causal grid metrics.

    Each atom is replaced by another atom in the same 5k window.  A singleton
    atom is swapped for an unused atom; a repeated atom is swapped for an atom
    already used elsewhere in the episode.  This preserves both the incidence
    count and the number of unique atoms, so concentration and exact overlap are
    invariant while the generator receives a genuinely different fact.
    """

    from .revisit import (
        DATASET_FILES,
        _eligible_atoms,
        build_evidence_atoms,
        build_raw_nodes,
        revisit_metrics,
    )

    rows, _ = recover_jsonl(generated_path)
    latest = latest_task_rows(rows)
    explicit = {str(value) for value in task_ids if str(value)}
    selected = set(explicit)
    if not explicit:
        selected.update(
            task_id
            for task_id, row in latest.items()
            if row.get("status") != "verified"
            and len(row.get("refill_history") or []) >= min_failures
        )
    if not selected:
        return []

    dataset = load_dataset(data_root / DATASET_FILES[benchmark])
    episode_lookup = {
        str(episode.get("episode_id") or ""): episode
        for episode in dataset.get("episodes", [])
    }
    by_assignment: dict[str, list[str]] = defaultdict(list)
    for task_id in selected:
        assignment_stem = task_id.rsplit(":", 1)[0]
        by_assignment[assignment_stem].append(task_id)

    changes: list[dict[str, Any]] = []
    for assignment_stem, assignment_tasks_to_repair in sorted(by_assignment.items()):
        assignment_path = assignment_dir / f"{assignment_stem}.json"
        assignment = json.loads(assignment_path.read_text(encoding="utf-8"))
        if str(assignment.get("benchmark") or "") != benchmark:
            raise ValueError(f"{assignment_path}: benchmark mismatch")
        source_id = str(assignment.get("source_episode_id") or "")
        episode = episode_lookup[source_id]
        nodes, _ = build_raw_nodes(episode)
        all_atoms = _eligible_atoms(build_evidence_atoms(nodes))
        atoms = {atom.atom_id: atom for atom in all_atoms}
        current_counts = Counter(
            atom_id
            for slot in assignment.get("question_slots", [])
            for atom_id in _as_ids(slot.get("evidence_atom_ids"))
        )
        old_metrics = dict(assignment.get("realized") or {})
        handled: set[str] = set()
        retired_atoms = {
            str(swap.get(key) or "")
            for value in assignment.get("question_slots", [])
            for history in value.get("evidence_repair_history", [])
            for swap in history.get("swaps", [])
            for key in ("from_atom_id", "to_atom_id")
        }

        for task_id in sorted(assignment_tasks_to_repair):
            if task_id in handled:
                continue
            slot_id = task_id.rsplit(":", 1)[1]
            slot = next(
                value
                for value in assignment.get("question_slots", [])
                if str(value.get("slot_id") or "") == slot_id
            )
            old_ids = _as_ids(slot.get("evidence_atom_ids"))
            new_ids = list(old_ids)
            occupied = set(old_ids)
            swaps = []
            globally_repaired = False
            for index, old_id in enumerate(old_ids):
                old_atom = atoms[old_id]
                old_is_repeated = current_counts[old_id] > 1
                candidates = [
                    atom
                    for atom in all_atoms
                    if atom.window_id == old_atom.window_id
                    and atom.atom_id not in occupied
                    and atom.atom_id not in retired_atoms
                    and (
                        current_counts[atom.atom_id] > 0
                        if old_is_repeated
                        else current_counts[atom.atom_id] == 0
                    )
                ]
                if not candidates:
                    # If this is the only used atom in its window, replace every
                    # occurrence as one equivalence class.  All affected tasks
                    # receive a new evidence revision and will be regenerated.
                    candidates = [
                        atom
                        for atom in all_atoms
                        if atom.window_id == old_atom.window_id
                        and current_counts[atom.atom_id] == 0
                        and atom.atom_id not in occupied
                        and atom.atom_id not in retired_atoms
                    ]
                    if not candidates:
                        raise ValueError(
                            f"{task_id}: no metric-preserving evidence replacement "
                            f"for {old_id} in window {old_atom.window_id}"
                        )
                    candidates.sort(
                        key=lambda atom: (
                            atom.raw_node_id != old_atom.raw_node_id,
                            _atom_richness(atom),
                        ),
                        reverse=True,
                    )
                    replacement = candidates[0]
                    affected = [
                        value
                        for value in assignment.get("question_slots", [])
                        if old_id in _as_ids(value.get("evidence_atom_ids"))
                    ]
                    swap = {
                        "from_atom_id": old_id,
                        "to_atom_id": replacement.atom_id,
                        "window_id": old_atom.window_id,
                        "reason": "semantic_dedup_group_evidence_replacement",
                    }
                    for affected_slot in affected:
                        values = [
                            replacement.atom_id if value == old_id else value
                            for value in _as_ids(
                                affected_slot.get("evidence_atom_ids")
                            )
                        ]
                        affected_slot["evidence_atom_ids"] = values
                        affected_slot["evidence_node_ids"] = sorted(
                            {atoms[value].raw_node_id for value in values}
                        )
                        affected_slot.setdefault(
                            "evidence_repair_history", []
                        ).append(
                            {
                                "revision": _evidence_revision(affected_slot) + 1,
                                "swaps": [swap],
                            }
                        )
                        affected_task_id = (
                            f"{assignment_stem}:"
                            f"{affected_slot.get('slot_id', '')}"
                        )
                        handled.add(affected_task_id)
                        changes.append(
                            {
                                "task_id": affected_task_id,
                                "evidence_revision": _evidence_revision(
                                    affected_slot
                                ),
                                "swaps": [swap],
                            }
                        )
                    current_counts[replacement.atom_id] = current_counts[old_id]
                    current_counts[old_id] = 0
                    globally_repaired = True
                    break
                candidates.sort(
                    key=lambda atom: (
                        atom.raw_node_id != old_atom.raw_node_id,
                        _atom_richness(atom),
                    ),
                    reverse=True,
                )
                replacement = candidates[0]
                current_counts[old_id] -= 1
                current_counts[replacement.atom_id] += 1
                occupied.remove(old_id)
                occupied.add(replacement.atom_id)
                new_ids[index] = replacement.atom_id
                swaps.append(
                    {
                        "from_atom_id": old_id,
                        "to_atom_id": replacement.atom_id,
                        "window_id": old_atom.window_id,
                        "reason": "semantic_dedup_rounds_exhausted",
                    }
                )
            if globally_repaired:
                continue
            slot["evidence_atom_ids"] = new_ids
            slot["evidence_node_ids"] = sorted(
                {atoms[atom_id].raw_node_id for atom_id in new_ids}
            )
            slot.setdefault("evidence_repair_history", []).append(
                {"revision": _evidence_revision(slot) + 1, "swaps": swaps}
            )
            changes.append(
                {
                    "task_id": task_id,
                    "evidence_revision": _evidence_revision(slot),
                    "swaps": swaps,
                }
            )
            handled.add(task_id)

        evidence_sets = [
            _as_ids(slot.get("evidence_atom_ids"))
            for slot in assignment.get("question_slots", [])
        ]
        atom_windows = {atom.atom_id: atom.window_id for atom in all_atoms}
        atom_parents = {atom.atom_id: atom.raw_node_id for atom in all_atoms}
        new_metrics = revisit_metrics(
            evidence_sets,
            atom_windows,
            num_windows=int(assignment["windows_5k"]),
            unit_parents=atom_parents,
        )
        for key in ("concentration", "evidence_overlap"):
            if abs(float(new_metrics[key]) - float(old_metrics[key])) > 1e-12:
                raise AssertionError(
                    f"{assignment_path}: repair changed {key}: "
                    f"{old_metrics[key]} -> {new_metrics[key]}"
                )
        assignment["realized"] = new_metrics
        selected_ids = {
            atom_id for values in evidence_sets for atom_id in values
        }
        assignment["selected_evidence_atoms"] = [
            atom.as_dict(include_text=True)
            for atom in all_atoms
            if atom.atom_id in selected_ids
        ]
        assignment.setdefault("evidence_repair", {})["repairs"] = sum(
            len(slot.get("evidence_repair_history") or [])
            for slot in assignment.get("question_slots", [])
        )
        dump_json(assignment_path, assignment)
    return changes


def repair_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Replace evidence for generation slots stalled by semantic dedup"
    )
    parser.add_argument("--assignment-dir", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("lme", "locomo", "ama"), required=True)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--min-failures", type=int, default=3)
    parser.add_argument("--task-id", action="append", default=[])
    args = parser.parse_args(argv)
    changes = repair_stalled_evidence(
        assignment_dir=args.assignment_dir,
        generated_path=args.generated,
        benchmark=args.benchmark,
        data_root=args.data_root,
        min_failures=max(1, args.min_failures),
        task_ids=args.task_id,
    )
    print(json.dumps({"repaired": len(changes), "changes": changes}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate and verify controlled revisit QA")
    parser.add_argument("--assignment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", default="lme")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=8,
        help="maximum generate, batch-dedup, and refill rounds",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--semantic-dedup",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="embedding recall plus LLM duplicate gate (enabled by default)",
    )
    parser.add_argument(
        "--dedup-threshold",
        type=float,
        default=0.75,
        help="minimum cosine similarity sent to the semantic duplicate judge",
    )
    parser.add_argument(
        "--include-review",
        action="store_true",
        help="also generate assignments that missed the declared regime tolerance",
    )
    args = parser.parse_args(argv)

    paths = list(args.assignment_dir.glob(f"*-{args.benchmark}-*.json"))
    all_tasks = assignment_tasks(paths, include_review=args.include_review)
    existing, _ = recover_jsonl(args.output)
    latest_existing = latest_task_rows(existing)
    task_revisions = {
        _task_id(task[0], task[2]): _evidence_revision(task[2])
        for task in all_tasks
    }
    dedup_enabled = True if args.semantic_dedup is None else bool(args.semantic_dedup)
    if args.dry_run:
        complete = {
            task_id
            for task_id, row in latest_existing.items()
            if row.get("status") == "verified"
            and int(row.get("evidence_revision") or 0)
            == task_revisions.get(task_id, 0)
        }
        tasks = [
            task
            for task in all_tasks
            if _task_id(task[0], task[2]) not in complete
        ]
        if args.limit is not None:
            tasks = tasks[: max(0, args.limit)]
        assignment_names = {task[0].name for task in tasks}
        print(
            json.dumps(
                {
                    "assignments": len(assignment_names),
                    "pending_tasks": len(tasks),
                    "semantic_dedup": dedup_enabled,
                },
                ensure_ascii=False,
            )
        )
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generator = RevisitQuestionGenerator(max_attempts=max(1, args.max_attempts))
    deduplicator = None
    invalidated: dict[str, dict[str, Any]] = {}
    if dedup_enabled:
        deduplicator = SemanticQueryDeduplicator(
            embedder=OpenAIQueryEmbedder.from_bench_env(),
            judge=ChatModel.from_judge_env(),
            threshold=args.dedup_threshold,
        )
        invalidated = seed_deduplicator(deduplicator, paths, existing)
    complete = {
        task_id
        for task_id, row in latest_existing.items()
        if row.get("status") == "verified"
        and int(row.get("evidence_revision") or 0)
        == task_revisions.get(task_id, 0)
        and task_id not in invalidated
    }
    tasks = [
        task
        for task in all_tasks
        if _task_id(task[0], task[2]) not in complete
    ]
    if args.limit is not None:
        tasks = tasks[: max(0, args.limit)]

    def run(
        task: Task, prior_feedback: str, avoid_questions: Sequence[str]
    ) -> dict[str, Any]:
        path, assignment, slot, atoms = task
        task_id = _task_id(path, slot)
        try:
            result = generator.generate(
                assignment,
                slot,
                atoms,
                prior_feedback=prior_feedback,
                avoid_questions=avoid_questions,
            )
            evidence_refs = [
                {
                    key: atoms[atom_id].get(key)
                    for key in (
                        "atom_id",
                        "raw_node_id",
                        "memory_id",
                        "local_token_start",
                        "local_token_end",
                        "global_token_start",
                        "global_token_end",
                        "window_id",
                        "text_sha256",
                    )
                }
                for atom_id in _as_ids(slot.get("evidence_atom_ids"))
            ]
            return {
                "schema_version": 1,
                "task_id": task_id,
                "assignment_file": path.name,
                "benchmark": assignment.get("benchmark"),
                "source_episode_id": assignment.get("source_episode_id"),
                "slot_id": slot.get("slot_id"),
                "evidence_revision": _evidence_revision(slot),
                "evidence_refs": evidence_refs,
                **result,
            }
        except Exception as exc:
            return {
                "schema_version": 1,
                "task_id": task_id,
                "assignment_file": path.name,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }

    task_by_id = {_task_id(task[0], task[2]): task for task in tasks}
    pending = sorted(task_by_id)
    feedback: dict[str, str] = {}
    avoid_questions: dict[str, list[str]] = {
        task_id: [] for task_id in pending
    }
    for task_id in pending:
        prior = latest_existing.get(task_id, {})
        task_revision = _evidence_revision(task_by_id[task_id][2])
        prior_revision = int(prior.get("evidence_revision") or 0)
        if task_revision == prior_revision:
            avoid_questions[task_id].extend(duplicate_examples(prior))
        if avoid_questions[task_id]:
            feedback[task_id] = (
                "Prior candidates repeated an existing information need. Use the "
                "negative examples below and ask a materially different question."
            )
    refill_history: dict[str, list[dict[str, Any]]] = {
        task_id: list(latest_existing.get(task_id, {}).get("refill_history", []))
        for task_id in pending
    }
    last_rows: dict[str, dict[str, Any]] = {}
    for task_id, decision in invalidated.items():
        if task_id not in refill_history:
            continue
        duplicate_question = str(
            decision.get("duplicate_question") or "an episode query"
        )
        feedback[task_id] = (
            "A resumed candidate was a semantic duplicate of: "
            f"{duplicate_question}. Ask for materially different information while "
            "using exactly the same required evidence."
        )
        for question in (
            duplicate_question,
            str(latest_existing.get(task_id, {}).get("question") or ""),
        ):
            if question and question not in avoid_questions[task_id]:
                avoid_questions[task_id].append(question)
        refill_history[task_id].append(
            {
                "round": 0,
                "status": "resume_audit_semantic_duplicate",
                "question": latest_existing.get(task_id, {}).get("question"),
                "answer": latest_existing.get(task_id, {}).get("answer"),
                "semantic_dedup_gate": decision,
            }
        )
    verified = 0
    max_rounds = max(1, int(args.max_rounds))
    mode = "a" if args.output.exists() else "w"
    with args.output.open(mode, encoding="utf-8") as stream:
        for task_id, decision in invalidated.items():
            if task_id not in task_by_id:
                continue
            write_jsonl_row(
                stream,
                {
                    "schema_version": 1,
                    "task_id": task_id,
                    "status": "invalidated_duplicate",
                    "semantic_dedup_gate": decision,
                },
            )
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
            for round_index in range(1, max_rounds + 1):
                if not pending:
                    break
                round_ids = list(pending)
                futures = {
                    pool.submit(
                        run,
                        task_by_id[task_id],
                        feedback.get(task_id, ""),
                        tuple(avoid_questions.get(task_id, [])),
                    ): task_id
                    for task_id in round_ids
                }
                rows: dict[str, dict[str, Any]] = {}
                generated = 0
                for future in as_completed(futures):
                    task_id = futures[future]
                    row = future.result()
                    rows[task_id] = row
                    last_rows[task_id] = row
                    generated += 1
                    print(
                        json.dumps(
                            {
                                "round": round_index,
                                "generated": generated,
                                "round_total": len(round_ids),
                                "pending_before_round": len(round_ids),
                            }
                        ),
                        flush=True,
                    )

                decisions: dict[str, dict[str, Any]] = {}
                candidates_by_episode: dict[str, list[QueryRecord]] = {}
                for task_id, row in rows.items():
                    if row.get("status") != "verified":
                        continue
                    episode_id = Path(str(row.get("assignment_file") or "")).stem
                    candidates_by_episode.setdefault(episode_id, []).append(
                        QueryRecord(
                            record_id=task_id,
                            question=str(row.get("question") or ""),
                            answer=str(row.get("answer") or ""),
                        )
                    )
                if deduplicator is not None:
                    for episode_id in sorted(candidates_by_episode):
                        decisions.update(
                            deduplicator.filter_batch(
                                episode_id, candidates_by_episode[episode_id]
                            )
                        )
                else:
                    decisions = {
                        record.record_id: {
                            "accepted": True,
                            "threshold": None,
                            "indexed_queries": None,
                            "nearest_similarity": None,
                            "embedding_candidates": 0,
                            "comparisons": [],
                            "duplicate_of": None,
                            "duplicate_question": None,
                        }
                        for records in candidates_by_episode.values()
                        for record in records
                    }

                next_pending = []
                rejected = 0
                for task_id in round_ids:
                    row = rows[task_id]
                    decision = decisions.get(task_id)
                    if row.get("status") == "verified" and decision and decision["accepted"]:
                        row["generation_round"] = round_index
                        row["semantic_dedup_gate"] = decision
                        row["refill_history"] = refill_history[task_id]
                        write_jsonl_row(stream, row)
                        verified += 1
                        continue

                    next_pending.append(task_id)
                    if decision is not None:
                        rejected += 1
                        duplicate_question = str(
                            decision.get("duplicate_question") or "an episode query"
                        )
                        feedback[task_id] = (
                            "The previous candidate was a semantic duplicate of: "
                            f"{duplicate_question}. Ask for different information while "
                            "using exactly the same required evidence."
                        )
                        for question in (
                            duplicate_question,
                            str(row.get("question") or ""),
                        ):
                            if question and question not in avoid_questions[task_id]:
                                avoid_questions[task_id].append(question)
                        refill_history[task_id].append(
                            {
                                "round": round_index,
                                "status": "semantic_duplicate",
                                "question": row.get("question"),
                                "answer": row.get("answer"),
                                "generation_attempts": row.get("attempts", []),
                                "semantic_dedup_gate": decision,
                            }
                        )
                    else:
                        reason = str(row.get("error") or "")
                        attempts = row.get("attempts", [])
                        if not reason and attempts:
                            reason = str(attempts[-1].get("reason") or "")
                        feedback[task_id] = (
                            reason or "The previous round did not produce a verified item."
                        )
                        for attempt in attempts:
                            attempt_reason = str(attempt.get("reason") or "").casefold()
                            candidate_question = str(
                                attempt.get("candidate_question") or ""
                            )
                            if (
                                candidate_question
                                and any(
                                    marker in attempt_reason
                                    for marker in (
                                        "paraphrase",
                                        "same relation",
                                        "same answer",
                                        "superficial",
                                    )
                                )
                                and candidate_question not in avoid_questions[task_id]
                            ):
                                avoid_questions[task_id].append(candidate_question)
                        refill_history[task_id].append(
                            {
                                "round": round_index,
                                "status": str(row.get("status") or "error"),
                                "generation_attempts": attempts,
                                "error": row.get("error"),
                            }
                        )
                pending = next_pending
                print(
                    json.dumps(
                        {
                            "round": round_index,
                            "verified_this_round": len(round_ids) - len(pending),
                            "semantic_duplicates": rejected,
                            "verified_total": verified,
                            "pending_after_round": len(pending),
                        }
                    ),
                    flush=True,
                )

        for task_id in pending:
            task = task_by_id[task_id]
            path, assignment, slot, _ = task
            final_row = {
                "schema_version": 1,
                "task_id": task_id,
                "assignment_file": path.name,
                "benchmark": assignment.get("benchmark"),
                "source_episode_id": assignment.get("source_episode_id"),
                "slot_id": slot.get("slot_id"),
                "status": "unresolved",
                "rounds_exhausted": max_rounds,
                "refill_history": refill_history[task_id],
            }
            if last_rows.get(task_id, {}).get("error"):
                final_row["error"] = last_rows[task_id]["error"]
            write_jsonl_row(stream, final_row)

    print(
        json.dumps(
            {
                "verified": verified,
                "unresolved": len(pending),
                "rounds_allowed": max_rounds,
            }
        ),
        flush=True,
    )
if __name__ == "__main__":
    main()
