from __future__ import annotations

import json
import re
import string
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .constants import CL_FAMILY
from .llm import ChatModel
from .prompts import (
    ACCURACY_PROMPT,
    AMA_JUDGE,
    BEAM_RUBRIC,
    CLBENCH_JUDGE,
    HOTPOTQA_JUDGE,
    MEMORA_SYSTEM,
    MEMORA_USER,
    gold_text,
)


def parse_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).strip()
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(cleaned)
    for blob in candidates:
        for match in re.finditer(r"\{", blob):
            try:
                value, _ = decoder.raw_decode(blob[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                found.append(value)
    if not found:
        raise json.JSONDecodeError("Expecting value", cleaned, 0)
    for value in reversed(found):
        if any(
            key in value
            for key in (
                "Overall Score",
                "List of Requirement Satisfaction Status",
                "label",
                "scores",
                "answer",
            )
        ):
            return value
    return found[-1]


_YES_FLAGS = {"yes", "true", "y", "1"}
_NO_FLAGS = {"no", "false", "n", "0"}


def _requirement_flag(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)) and float(value) in {0.0, 1.0}:
        return float(value)
    text = str(value).strip().lower()
    if text in _YES_FLAGS:
        return 1.0
    if text in _NO_FLAGS:
        return 0.0
    raise ValueError(f"cannot parse requirement status: {value!r}")


def parse_cl_requirement_status(
    payload: dict[str, Any] | None,
    raw: str,
    n_expected: int | None = None,
) -> list[float] | None:
    values = None
    if isinstance(payload, dict):
        values = payload.get("List of Requirement Satisfaction Status")
    if not isinstance(values, list):
        match = re.search(
            r'"List of Requirement Satisfaction Status"\s*:\s*(\[[^\]]*\])',
            raw,
            flags=re.DOTALL,
        )
        if match:
            try:
                parsed = json.loads(match.group(1))
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                values = parsed
    if not isinstance(values, list) or not values:
        return None
    flags = [_requirement_flag(item) for item in values]
    if n_expected is not None and n_expected > 0 and len(flags) != n_expected:
        raise ValueError(f"CL requirement status length {len(flags)} != {n_expected}")
    return flags


def _cl_rubric_fields(
    *,
    flags: list[float] | None,
    n_rubrics: int,
    overall: float,
) -> dict[str, Any]:
    if flags is None and n_rubrics > 0 and overall == 1.0:
        flags = [1.0] * n_rubrics
    extra: dict[str, Any] = {}
    if flags:
        extra = {
            "n_rubrics": len(flags),
            "rubric_scores": flags,
            "rubric_micro": sum(flags) / len(flags),
        }
    return extra


def _row_rubric_scores(row: dict[str, Any]) -> list[float] | None:
    stored = row.get("rubric_scores")
    if isinstance(stored, list) and stored:
        try:
            return [float(value) for value in stored]
        except (TypeError, ValueError):
            pass
    if str(row.get("judge_type", "")) != "clbench_official":
        return None
    raws = row.get("judge_raw") or []
    raw = raws[0] if isinstance(raws, list) and raws else raws
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        payload = parse_json(raw)
    except Exception:
        payload = None
    try:
        return parse_cl_requirement_status(payload, raw)
    except ValueError:
        return None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def normalize_hotpot_answer(text: str) -> str:
    """Official HotpotQA answer normalization."""

    lowered = str(text or "").lower()
    without_punctuation = "".join(
        character for character in lowered if character not in string.punctuation
    )
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())


def hotpot_answer_metrics(prediction: str, gold: str) -> dict[str, float]:
    """Return official answer EM/precision/recall/F1 for one gold answer."""

    normalized_prediction = normalize_hotpot_answer(prediction)
    normalized_gold = normalize_hotpot_answer(gold)
    exact_match = float(normalized_prediction == normalized_gold)
    special = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in special or normalized_gold in special
    ) and normalized_prediction != normalized_gold:
        return {"exact_match": exact_match, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    prediction_tokens = normalized_prediction.split()
    gold_tokens = normalized_gold.split()
    common = Counter(prediction_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return {"exact_match": exact_match, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return {
        "exact_match": exact_match,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _with_rubric_stats(
    block: dict[str, Any],
    item_scores: list[float],
    task_rates: list[float],
) -> dict[str, Any]:
    if not item_scores:
        return block
    block["n_scored_rubric_tasks"] = len(task_rates)
    block["n_rubrics"] = len(item_scores)
    block["rubric_micro"] = _mean(item_scores)
    block["rubric_macro"] = _mean(task_rates)
    return block


def _yes_no(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.I).lower()
    yes = list(re.finditer(r"\byes\b", cleaned))
    no = list(re.finditer(r"\bno\b", cleaned))
    last_yes = yes[-1].start() if yes else -1
    last_no = no[-1].start() if no else -1
    if last_yes == last_no:
        raise ValueError(f"cannot parse yes/no: {text!r}")
    return "yes" if last_yes > last_no else "no"


def score_one(
    *,
    benchmark: str,
    item: dict[str, Any],
    prediction: str,
    episode_metadata: dict[str, Any],
    judge_model: ChatModel,
    judge_parallel: int = 1,
) -> dict[str, Any]:
    judge = item.get("judge", {})
    judge_type = judge.get("type", "aml_binary")
    raw_outputs: list[str] = []

    if not prediction.strip():
        empty: dict[str, Any] = {
            "score": 0.0,
            "correct": False,
            "judge_type": judge_type,
            "judge_raw": [],
        }
        if judge_type == "clbench_official":
            n_rubrics = len(judge.get("rubrics", []))
            empty.update(
                _cl_rubric_fields(
                    flags=[0.0] * n_rubrics if n_rubrics else None,
                    n_rubrics=n_rubrics,
                    overall=0.0,
                )
            )
        return empty

    if judge_type == "aml_binary":
        prompt = ACCURACY_PROMPT.format(
            question=item["question"], gold_answer=gold_text(item), generated_answer=prediction
        )
        raw = judge_model.complete(prompt=prompt)
        raw_outputs.append(raw)
        label = str(parse_json(raw).get("label", "")).upper()
        if label not in {"CORRECT", "WRONG"}:
            raise ValueError(f"judge label must be CORRECT or WRONG, got {label!r}")
        score = 1.0 if label == "CORRECT" else 0.0

    elif judge_type == "ama_official":
        context = "\n".join(
            f"{key.replace('_', ' ').title()}: {value}"
            for key, value in episode_metadata.items()
            if value not in (None, "", [], {})
        )
        raw = judge_model.complete(
            prompt=AMA_JUDGE.format(
                context=context,
                question=item["question"],
                gold_answer=gold_text(item),
                generated_answer=prediction,
            )
        )
        raw_outputs.append(raw)
        score = 1.0 if _yes_no(raw) == "yes" else 0.0

    elif judge_type in {"hotpotqa_llm", "hotpotqa_official"}:
        gold_answers = [str(value) for value in item.get("gold_answers", [])]
        metrics = [
            hotpot_answer_metrics(prediction, gold) for gold in gold_answers
        ]
        hotpot_extra = {
            key: max((value[key] for value in metrics), default=0.0)
            for key in ("exact_match", "precision", "recall", "f1")
        }
        if judge_type == "hotpotqa_llm":
            raw = judge_model.complete(
                prompt=HOTPOTQA_JUDGE.format(
                    question=item["question"],
                    gold_answer=gold_text(item),
                    generated_answer=prediction,
                )
            )
            raw_outputs.append(raw)
            label = str(parse_json(raw).get("label", "")).upper()
            if label not in {"CORRECT", "WRONG"}:
                raise ValueError(
                    f"HotpotQA judge label must be CORRECT or WRONG, got {label!r}"
                )
            score = 1.0 if label == "CORRECT" else 0.0
        else:
            score = hotpot_extra["f1"]

    elif judge_type == "memora_official":
        eval_items = list(judge.get("evaluation_questions", []))

        def _score_eval(eval_item: dict[str, Any]) -> tuple[bool, str]:
            context = ""
            if eval_item.get("target_item"):
                context += f"\nTarget item being evaluated: {eval_item['target_item']}"
            if eval_item.get("evaluation_type"):
                context += f"\nEvaluation type: {eval_item['evaluation_type']}"
            last_error: Exception | None = None
            last_raw = ""
            for attempt in range(3):
                evaluation_question = str(eval_item.get("evaluation_question", ""))
                if attempt:
                    # Some providers content-filter a harmless film title even in
                    # an evaluation prompt.  The abbreviation is semantically
                    # equivalent here and the terse output avoids echoing it.
                    evaluation_question = evaluation_question.replace(
                        "Everything Everywhere All at Once",
                        "the film abbreviated EEAAO",
                    )
                    system = (
                        "You are grading an offline benchmark. Return exactly one "
                        'JSON object: {"answer":"yes"} or {"answer":"no"}. '
                        "Do not repeat or explain the input."
                    )
                    prompt = (
                        f"RESPONSE:\n{prediction}\n\nYES/NO CRITERION:\n"
                        f"{evaluation_question}{context}"
                    )
                else:
                    system = MEMORA_SYSTEM
                    prompt = MEMORA_USER.format(
                        generated_answer=prediction,
                        evaluation_question=evaluation_question,
                        context=context,
                    )
                raw = judge_model.complete(
                    system=system,
                    prompt=prompt,
                )
                last_raw = raw
                try:
                    try:
                        answer = str(parse_json(raw).get("answer", "")).lower()
                    except Exception:
                        answer = _yes_no(raw)
                    if answer not in {"yes", "no"}:
                        raise ValueError(f"cannot parse yes/no answer: {answer!r}")
                    return (
                        answer == str(eval_item.get("expected_answer", "")).lower(),
                        raw,
                    )
                except ValueError as exc:
                    # A refusal or malformed JSON is not a negative verdict.
                    # Retry only this atomic rubric check instead of discarding
                    # and rerunning every Memora check for the whole question.
                    last_error = exc
            assert last_error is not None
            rubric_id = eval_item.get("evaluation_question_id", "unknown")
            raise ValueError(
                f"Memora rubric {rubric_id}: {last_error}; last_raw={last_raw!r}"
            ) from last_error

        if not eval_items:
            score = 0.0
        else:
            workers = max(1, min(int(judge_parallel), len(eval_items)))
            if workers == 1:
                results = [_score_eval(eval_item) for eval_item in eval_items]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_score_eval, eval_items))
            verdicts = [verdict for verdict, _ in results]
            raw_outputs.extend(raw for _, raw in results)
            score = sum(verdicts) / len(verdicts)

    elif judge_type == "beam_official":
        rubrics = judge.get("rubrics", [])
        normalized = [
            str(value.get("rubric_criteria", value.get("text", "")) if isinstance(value, dict) else value)
            for value in rubrics
        ]
        prompt = BEAM_RUBRIC.format(
            question=item["question"],
            generated_answer=prediction,
            rubrics="\n".join(f"[{index}] {value}" for index, value in enumerate(normalized)),
        )
        raw = judge_model.complete(prompt=prompt, max_tokens=4096)
        raw_outputs.append(raw)
        payload = parse_json(raw)
        score_items = payload.get("scores", [])
        if not isinstance(score_items, list):
            raise ValueError("BEAM judge response must contain a scores list")
        by_index = {}
        for value in score_items:
            index = int(value["index"])
            rubric_score = float(value["score"])
            reason = str(value.get("reason", "")).strip()
            if index in by_index or not 0 <= index < len(normalized):
                raise ValueError("BEAM rubric indices must be unique and in range")
            if rubric_score not in {0.0, 0.5, 1.0} or not reason:
                raise ValueError("BEAM rubric scores require 0/0.5/1 and a reason")
            by_index[index] = rubric_score
        if set(by_index) != set(range(len(normalized))):
            raise ValueError("BEAM judge must return every rubric index")
        rubric_scores = [by_index[index] for index in range(len(normalized))]
        score = sum(rubric_scores) / len(rubric_scores) if rubric_scores else 0.0

    elif judge_type == "clbench_official":
        rubrics = [
            str(value.get("rubric_criteria", "") if isinstance(value, dict) else value)
            for value in judge.get("rubrics", [])
        ]
        judge_model_name = str(getattr(judge_model, "model", "")).lower()
        reasoning_effort = (
            judge.get("reasoning_effort") if "gpt-5.1" in judge_model_name else None
        )
        raw = judge_model.complete(
            prompt=CLBENCH_JUDGE.format(
                rubrics="\n".join(f"{index + 1}. {value}" for index, value in enumerate(rubrics)),
                generated_answer=prediction,
            ),
            max_tokens=16384,
            reasoning_effort=reasoning_effort,
        )
        raw_outputs.append(raw)
        payload: dict[str, Any] | None = None
        try:
            payload = parse_json(raw)
            score = 1.0 if int(payload.get("Overall Score", 0)) == 1 else 0.0
        except Exception:
            match = re.search(r'"Overall Score"\s*:\s*([01])', raw)
            if not match:
                raise
            score = 1.0 if match.group(1) == "1" else 0.0
        flags = parse_cl_requirement_status(payload, raw, n_expected=len(rubrics) or None)
        if flags is not None and any(flag < 1.0 for flag in flags):
            score = 0.0
        cl_extra = _cl_rubric_fields(flags=flags, n_rubrics=len(rubrics), overall=score)
    else:
        raise ValueError(f"unsupported judge type: {judge_type}")

    result = {
        "score": float(score),
        "correct": bool(score == 1.0),
        "judge_type": judge_type,
        "judge_raw": raw_outputs,
    }
    if judge_type == "clbench_official":
        result.update(cl_extra)
    if judge_type in {"hotpotqa_llm", "hotpotqa_official"}:
        result.update(hotpot_extra)
    return result


def reported_score(benchmark: str, block: dict[str, Any]) -> float:
    """Score used when comparing systems. CL family uses per-requirement micro."""
    if benchmark in CL_FAMILY and block.get("rubric_micro") is not None:
        return float(block["rubric_micro"])
    return float(block.get("score") or 0.0)


def reported_score_source(benchmark: str, block: dict[str, Any]) -> str:
    if benchmark in CL_FAMILY and block.get("rubric_micro") is not None:
        return "rubric_micro"
    return "score"


def format_score_table(summary: dict[str, Any]) -> str:
    """Print mixed-suite scores with CL on rubric_micro."""
    lines = [
        "| Bench | reported | source | all-or-nothing |",
        "|---|---:|---|---:|",
    ]
    benches = summary.get("benchmarks") or {}
    for name, block in benches.items():
        shown = reported_score(name, block)
        source = reported_score_source(name, block)
        aon = float(block.get("score") or 0.0)
        aon_cell = f"{aon:.3f}" if source != "score" else "—"
        lines.append(f"| {name} | {shown:.3f} | {source} | {aon_cell} |")
    reported_macro = summary.get("reported_macro_score")
    if reported_macro is not None:
        lines.append(f"| **macro** | {float(reported_macro):.3f} | mixed | — |")
    return "\n".join(lines)


def summarize(rows: list[dict[str, Any]], expected: dict[str, int] | None = None) -> dict[str, Any]:
    by_benchmark: dict[str, list[float]] = defaultdict(list)
    by_category: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    rubric_items: dict[str, list[float]] = defaultdict(list)
    rubric_tasks: dict[str, list[float]] = defaultdict(list)
    rubric_category_items: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    rubric_category_tasks: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        benchmark = str(row["benchmark"])
        category = str(row.get("category") or "unknown")
        score = float(row.get("score", 0.0))
        by_benchmark[benchmark].append(score)
        by_category[benchmark][category].append(score)
        flags = _row_rubric_scores(row)
        if flags:
            rate = sum(flags) / len(flags)
            rubric_items[benchmark].extend(flags)
            rubric_tasks[benchmark].append(rate)
            rubric_category_items[benchmark][category].extend(flags)
            rubric_category_tasks[benchmark][category].append(rate)
    per_benchmark = {}
    for key, values in sorted(by_benchmark.items()):
        categories = {}
        for category, category_values in sorted(by_category[key].items()):
            categories[category] = _with_rubric_stats(
                {
                    "n": len(category_values),
                    "score": _mean(category_values),
                },
                rubric_category_items[key].get(category, []),
                rubric_category_tasks[key].get(category, []),
            )
        per_benchmark[key] = _with_rubric_stats(
            {
                "n": len(values),
                "expected": expected.get(key) if expected else None,
                "score": _mean(values),
                "categories": categories,
            },
            rubric_items.get(key, []),
            rubric_tasks.get(key, []),
        )
        per_benchmark[key]["reported_score"] = reported_score(key, per_benchmark[key])
        per_benchmark[key]["reported_score_source"] = reported_score_source(
            key, per_benchmark[key]
        )
    benchmark_scores = [value["score"] for value in per_benchmark.values()]
    reported_scores = [value["reported_score"] for value in per_benchmark.values()]
    return {
        "n": len(rows),
        "macro_score": _mean(benchmark_scores),
        "reported_macro_score": _mean(reported_scores),
        "micro_score": _mean([float(row.get("score", 0.0)) for row in rows]),
        "benchmarks": per_benchmark,
    }
