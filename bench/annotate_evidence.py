from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .constants import DATA_ROOT
from .io import load_dataset, load_json, write_jsonl_row
from .llm import ChatModel
from .scoring import parse_json
from memseeker.src.bm25 import LocalBM25
from memseeker.src.chunking import MEMSEEKER_CHUNK_CONFIG, chunk_documents, default_tokenizer


STEP_MENTION = re.compile(r"(?i)\b(?:step|steps|turn|turns)\s*(?:#\s*)?(\d+)")
STEP_RANGE = re.compile(
    r"(?i)\b(?:from|between)?\s*(?:step|steps|turn|turns)\s*"
    r"(\d+)\s*(?:-|–|—|to|through|and)\s*(?:step|steps|turn|turns)?\s*(\d+)"
)
SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    source_id: str
    memory_id: str
    text: str
    token_start: int
    token_end: int

    def ref(self, *, provenance: str) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "memory_id": self.memory_id,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "kind": "supporting",
            "provenance": provenance,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
        }


def _normalize(text: str) -> str:
    return SPACE.sub(" ", str(text or "")).strip().lower()


def _quoted_in_candidates(quote: str, candidates: dict[str, Candidate]) -> bool:
    needle = _normalize(quote)
    if len(needle) < 8:
        return False
    return any(needle in _normalize(candidate.text) for candidate in candidates.values())


def _step_numbers(text: str, available: set[int]) -> set[int]:
    result = {int(value) for value in STEP_MENTION.findall(text)} & available
    for start_text, end_text in STEP_RANGE.findall(text):
        start, end = int(start_text), int(end_text)
        if start > end:
            start, end = end, start
        if end - start <= 100:
            result.update(value for value in range(start, end + 1) if value in available)
    lowered = text.lower()
    if available and ("final step" in lowered or "last step" in lowered):
        result.add(max(available))
    return result


def _chunks(episode: dict[str, Any]) -> list[Candidate]:
    parent_docs = [
        {"id": str(memory["id"]), "contents": str(memory.get("text") or "")}
        for memory in episode.get("memories", [])
    ]
    rows = chunk_documents(
        parent_docs,
        config=MEMSEEKER_CHUNK_CONFIG,
        tokenizer=default_tokenizer(),
    )
    result = []
    for row in rows:
        memory_id = str(row.get("parent_id") or "")
        start, end = int(row["token_start"]), int(row["token_end"])
        result.append(
            Candidate(
                candidate_id=str(row["ref"]),
                source_id=f"{memory_id}::tok-{start}-{end}",
                memory_id=memory_id,
                text=str(row.get("contents") or ""),
                token_start=start,
                token_end=end,
            )
        )
    return result


def _candidate_query(benchmark: str, question: dict[str, Any]) -> str:
    parts = [str(question.get("question") or "")]
    if benchmark == "ama":
        parts.extend(str(value) for value in question.get("gold_answers", []))
    else:
        parts.extend(str(value) for value in (question.get("judge") or {}).get("rubrics", []))
    return "\n".join(parts)


def _ranked_candidates(
    chunks: list[Candidate], query: str, *, top_k: int
) -> list[Candidate]:
    docs = [
        {"id": candidate.candidate_id, "contents": candidate.text}
        for candidate in chunks
    ]
    hits = LocalBM25(docs).search(query, topk=min(top_k, len(docs)))
    by_id = {candidate.candidate_id: candidate for candidate in chunks}
    return [by_id[str(hit["id"])] for hit in hits if str(hit["id"]) in by_id]


def _ama_rule_candidates(
    episode: dict[str, Any], question: dict[str, Any], chunks: list[Candidate]
) -> list[Candidate]:
    memory_by_step = {
        int((memory.get("metadata") or {}).get("turn_idx")): str(memory["id"])
        for memory in episode.get("memories", [])
    }
    available = set(memory_by_step)
    question_steps = _step_numbers(str(question.get("question") or ""), available)
    answer_steps = _step_numbers(
        "\n".join(str(value) for value in question.get("gold_answers", [])), available
    )
    steps = question_steps | answer_steps
    by_memory: dict[str, list[Candidate]] = {}
    for candidate in chunks:
        by_memory.setdefault(candidate.memory_id, []).append(candidate)
    selected: list[Candidate] = []
    for step in sorted(steps):
        options = by_memory.get(memory_by_step[step], [])
        selected.extend(options[:4])
    return selected[:16]


def _render_candidates(candidates: list[Candidate]) -> tuple[str, dict[str, Candidate]]:
    mapping: dict[str, Candidate] = {}
    blocks = []
    for index, candidate in enumerate(candidates, start=1):
        label = f"E{index}"
        mapping[label] = candidate
        blocks.append(
            f"[{label}] memory_id={candidate.memory_id} "
            f"tokens={candidate.token_start}:{candidate.token_end}\n{candidate.text}"
        )
    return "\n\n".join(blocks), mapping


def _target_description(benchmark: str, question: dict[str, Any]) -> str:
    if benchmark == "ama":
        answer = "\n".join(str(value) for value in question.get("gold_answers", []))
        return f"REFERENCE ANSWER:\n{answer}"
    rubrics = "\n".join(
        f"- {value}" for value in (question.get("judge") or {}).get("rubrics", [])
    )
    return (
        "EVALUATION RUBRICS:\n"
        f"{rubrics}\n\n"
        "Only context-dependent facts require evidence. Pure formatting or writing "
        "instructions do not require a supporting span."
    )


SELECT_SYSTEM = """You annotate gold evidence for a textual-memory benchmark.
Select the smallest candidate set that contains the facts needed to answer the
question. Never select a candidate merely because it is topically related. Return
JSON only: {"evidence_ids":["E1"],"status":"complete|partial|no_evidence_required",
"missing":"brief description"}. If the question itself states every factual
premise needed for the answer, return no_evidence_required and no evidence IDs."""


VERIFY_SYSTEM = """You verify evidence annotations for a textual-memory benchmark.
Use only the supplied evidence. Decide whether it is sufficient to answer the
question consistently with the reference answer or context-dependent rubrics.
The final answer need not appear verbatim in evidence: arithmetic, aggregation,
comparison, temporal reasoning, and other derivations from raw premises are valid.
Return JSON only with: sufficient (boolean), answer (brief oracle answer),
evidence_ids (minimal sufficient subset), supporting_quotes (a list of objects with
evidence_id and an exact verbatim quote from that evidence), and missing. A pure
formatting instruction or a question that states all required factual premises
needs no quote and should use no_evidence_required=true.
Do not expose chain-of-thought."""


class EvidenceAnnotator:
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

    def _call(
        self,
        model: ChatModel,
        *,
        prompt: str,
        system: str,
        max_tokens: int,
    ) -> tuple[dict[str, Any], dict[str, int]]:
        last_error = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                raw = model.complete(prompt=prompt, system=system, max_tokens=max_tokens)
                return parse_json(raw), dict(model.last_usage)
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_attempts:
                    time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(last_error)

    def select(
        self,
        benchmark: str,
        question: dict[str, Any],
        candidates: list[Candidate],
    ) -> tuple[list[Candidate], dict[str, Any]]:
        flash, _ = self._models()
        rendered, mapping = _render_candidates(candidates)
        prompt = (
            f"QUESTION:\n{question.get('question', '')}\n\n"
            f"{_target_description(benchmark, question)}\n\n"
            f"CANDIDATE EVIDENCE:\n{rendered}"
        )
        parsed, usage = self._call(
            flash, prompt=prompt, system=SELECT_SYSTEM, max_tokens=800
        )
        ids = [str(value) for value in parsed.get("evidence_ids", [])]
        selected = [mapping[value] for value in ids if value in mapping]
        return selected, {
            "evidence_ids": ids,
            "status": str(parsed.get("status") or ""),
            "missing": str(parsed.get("missing") or ""),
            "usage": usage,
        }

    def verify(
        self,
        benchmark: str,
        question: dict[str, Any],
        candidates: list[Candidate],
    ) -> tuple[bool, list[Candidate], dict[str, Any]]:
        _, pro = self._models()
        rendered, mapping = _render_candidates(candidates)
        prompt = (
            f"QUESTION:\n{question.get('question', '')}\n\n"
            f"{_target_description(benchmark, question)}\n\n"
            f"PROPOSED EVIDENCE:\n{rendered or '(none)'}"
        )
        parsed, usage = self._call(
            pro, prompt=prompt, system=VERIFY_SYSTEM, max_tokens=1400
        )
        no_evidence = bool(parsed.get("no_evidence_required", False))
        missing = str(parsed.get("missing") or "").strip()
        missing_clear = _normalize(missing) in {"", "none", "n/a", "not applicable"}
        ids = [str(value) for value in parsed.get("evidence_ids", [])]
        minimal = [mapping[value] for value in ids if value in mapping]
        quotes = parsed.get("supporting_quotes", [])
        quote_ok = bool(quotes) and all(
            isinstance(item, dict)
            and str(item.get("evidence_id") or "") in mapping
            and _quoted_in_candidates(str(item.get("quote") or ""), mapping)
            for item in quotes
        )
        sufficient = bool(parsed.get("sufficient", False)) and missing_clear and (
            no_evidence or (bool(minimal) and quote_ok)
        )
        return sufficient, minimal, {
            "answer": str(parsed.get("answer") or ""),
            "missing": missing,
            "no_evidence_required": no_evidence,
            "quotes_valid": quote_ok,
            "usage": usage,
        }


def annotate_question(
    annotator: EvidenceAnnotator,
    benchmark: str,
    episode: dict[str, Any],
    question: dict[str, Any],
    chunks: list[Candidate],
) -> dict[str, Any]:
    query = _candidate_query(benchmark, question)
    rule = _ama_rule_candidates(episode, question, chunks) if benchmark == "ama" else []
    attempts = []
    selected: list[Candidate] = []
    provenance = "llm_verified"
    accepted_no_evidence = False

    if rule:
        sufficient, minimal, verification = annotator.verify(
            benchmark, question, rule
        )
        attempts.append({"stage": "rule_verify", **verification})
        if sufficient:
            if verification["no_evidence_required"]:
                accepted_no_evidence = True
            else:
                selected = minimal
                provenance = "rule_pro_verified"

    for top_k in (16, 32):
        if selected or accepted_no_evidence:
            break
        ranked = _ranked_candidates(chunks, query, top_k=top_k)
        pool = list(
            {
                candidate.source_id: candidate
                for candidate in [*rule, *ranked]
            }.values()
        )
        proposed, selection = annotator.select(benchmark, question, pool)
        sufficient, minimal, verification = annotator.verify(
            benchmark, question, proposed
        )
        attempts.append(
            {
                "stage": f"retrieve_{top_k}",
                "selection": selection,
                "verification": verification,
            }
        )
        if sufficient:
            if verification["no_evidence_required"]:
                accepted_no_evidence = True
            else:
                selected = minimal
            break
        query = f"{query}\n{selection.get('missing', '')}\n{verification.get('missing', '')}"

    status = (
        "no_evidence_required"
        if accepted_no_evidence
        else ("verified" if selected else "unresolved")
    )
    return {
        "benchmark": benchmark,
        "episode_id": str(episode.get("episode_id") or ""),
        "question_id": str(question.get("idx") or ""),
        "status": status,
        "evidence_refs": [
            candidate.ref(provenance=provenance) for candidate in selected
        ],
        "attempts": attempts,
    }


def _selected_episodes(
    dataset: dict[str, Any], selected_ids: set[str]
) -> list[dict[str, Any]]:
    result = []
    for episode in dataset.get("episodes", []):
        questions = [
            question
            for question in episode.get("questions", [])
            if str(question.get("idx") or "") in selected_ids
        ]
        if questions:
            result.append({**episode, "questions": questions})
    return result


def _load_completed(path: Path) -> set[str]:
    if not path.exists():
        return set()
    result = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") in {"verified", "no_evidence_required"}:
                result.add(str(row.get("question_id") or ""))
    return result


def _load_selection_ids(path: Path) -> set[str]:
    value = load_json(path)
    if isinstance(value, list):
        return {str(item) for item in value}
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a list or object")
    result = {str(item) for item in value.get("question_ids", [])}
    for row in value.get("items", []):
        if isinstance(row, dict):
            result.update(str(item) for item in row.get("question_ids", []))
    if not result:
        raise ValueError(f"{path}: no question_ids found")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Annotate original AMA/CL evidence with Flash candidates and Pro verification"
    )
    parser.add_argument("--benchmark", choices=("ama", "clbench", "clbench-life"), required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--fixed", type=Path, default=DATA_ROOT / "fixed.json")
    parser.add_argument(
        "--selection",
        type=Path,
        help="JSON list/object containing question_ids; overrides --fixed",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parallel", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args(argv)

    dataset = load_dataset(args.data_root / f"{args.benchmark}.json")
    if args.selection:
        selected_ids = _load_selection_ids(args.selection)
    else:
        fixed = load_json(args.fixed)
        selected_ids = set(str(value) for value in fixed["full"][args.benchmark])
    completed = _load_completed(args.output)
    episodes = _selected_episodes(dataset, selected_ids - completed)
    if args.limit is not None:
        remaining = max(0, int(args.limit))
        limited = []
        for episode in episodes:
            if remaining <= 0:
                break
            questions = episode["questions"][:remaining]
            limited.append({**episode, "questions": questions})
            remaining -= len(questions)
        episodes = limited

    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotator = EvidenceAnnotator(max_attempts=args.max_attempts)
    write_lock = threading.Lock()
    counters = {"verified": 0, "no_evidence_required": 0, "unresolved": 0, "errors": 0}

    # Chunk each immutable corpus once, then parallelize at question granularity.
    # AMA episode trajectories can contain many selected questions; episode-level
    # futures otherwise leave most workers idle.
    chunk_cache = {
        str(episode.get("episode_id") or ""): _chunks(episode)
        for episode in episodes
    }
    tasks = [
        (episode, question)
        for episode in episodes
        for question in episode["questions"]
    ]

    def run_question(
        episode: dict[str, Any], question: dict[str, Any]
    ) -> dict[str, Any]:
        episode_id = str(episode.get("episode_id") or "")
        try:
            return annotate_question(
                annotator,
                args.benchmark,
                episode,
                question,
                chunk_cache[episode_id],
            )
        except Exception as exc:
            return {
                "benchmark": args.benchmark,
                "episode_id": episode_id,
                "question_id": str(question.get("idx") or ""),
                "status": "error",
                "evidence_refs": [],
                "error": f"{type(exc).__name__}: {exc}",
            }

    mode = "a" if args.output.exists() else "w"
    with args.output.open(mode, encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
            futures = [
                pool.submit(run_question, episode, question)
                for episode, question in tasks
            ]
            for future in as_completed(futures):
                row = future.result()
                with write_lock:
                    write_jsonl_row(handle, row)
                    key = (
                        row.get("status", "errors")
                        if row.get("status") in counters
                        else "errors"
                    )
                    counters[key] += 1
                done = sum(counters.values())
                print(json.dumps({"done": done, **counters}), flush=True)


if __name__ == "__main__":
    main()
