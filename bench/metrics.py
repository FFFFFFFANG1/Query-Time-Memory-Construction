from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .usage import LlmUsage, has_stage


ITERATION_KEYS = ("budget_used", "n_loops")


def _number(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        if key not in row or row[key] is None or row[key] == "":
            continue
        try:
            return float(row[key])
        except (TypeError, ValueError):
            continue
    return None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _has_answer(row: dict[str, Any]) -> bool:
    prediction = str(row.get("prediction") or "").strip()
    return bool(prediction) and prediction != "[NO_ANSWER]"


def _episode_key(row: dict[str, Any]) -> tuple[str, str]:
    episode = str(row.get("episode_id") or "").strip()
    if episode:
        return str(row.get("benchmark") or ""), episode
    return str(row.get("benchmark") or ""), str(row.get("idx") or "")


def _ingest_by_episode(rows: list[dict[str, Any]]) -> dict[tuple[str, str], LlmUsage]:
    found: dict[tuple[str, str], LlmUsage] = {}
    for row in rows:
        if not has_stage(row, "ingest_episode"):
            continue
        found[_episode_key(row)] = LlmUsage.from_fields(row, "ingest_episode")
    return found


def resolve_row_usage(
    row: dict[str, Any],
    ingest_share: LlmUsage,
) -> tuple[LlmUsage, LlmUsage, LlmUsage, LlmUsage]:
    search = LlmUsage.from_fields(row, "search")
    if has_stage(row, "ingest_episode"):
        ingest = ingest_share
    else:
        ingest = LlmUsage.from_fields(row, "ingest")
    if has_stage(row, "answer"):
        answer = LlmUsage.from_fields(row, "answer")
    else:
        answer = LlmUsage(
            n_llm_calls=_number(row, ("n_llm_calls",)) or 0.0,
            prompt_tokens=_number(row, ("prompt_tokens",)) or 0.0,
            completion_tokens=_number(row, ("completion_tokens",)) or 0.0,
            total_tokens=_number(row, ("total_tokens",)) or 0.0,
            latency_s=_number(row, ("total_time_s",)) or 0.0,
        )
    return ingest, search, answer, ingest + search + answer


def _block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answered = sum(_has_answer(row) for row in rows)
    episode_ingest = _ingest_by_episode(rows)
    episode_counts = Counter(_episode_key(row) for row in rows)
    ingest_calls: list[float] = []
    ingest_tokens: list[float] = []
    search_calls: list[float] = []
    search_tokens: list[float] = []
    answer_calls: list[float] = []
    answer_prompt: list[float] = []
    answer_tokens: list[float] = []
    total_calls: list[float] = []
    total_prompt: list[float] = []
    total_tokens: list[float] = []
    total_time: list[float] = []
    retrieved: list[float] = []
    iterations: list[float] = []
    embedding_calls: list[float] = []
    embedding_texts: list[float] = []
    embedding_tokens: list[float] = []
    for row in rows:
        share = episode_ingest.get(_episode_key(row), LlmUsage()).share(
            episode_counts[_episode_key(row)]
        )
        ingest, search, answer, total = resolve_row_usage(row, share)
        ingest_calls.append(ingest.n_llm_calls)
        ingest_tokens.append(ingest.total_tokens)
        search_calls.append(search.n_llm_calls)
        search_tokens.append(search.total_tokens)
        answer_calls.append(answer.n_llm_calls)
        answer_prompt.append(answer.prompt_tokens)
        answer_tokens.append(answer.total_tokens)
        total_calls.append(total.n_llm_calls)
        total_prompt.append(total.prompt_tokens)
        total_tokens.append(total.total_tokens)
        total_time.append(total.latency_s)
        retrieved_n = _number(row, ("n_retrieved",))
        if retrieved_n is not None:
            retrieved.append(retrieved_n)
        iteration = _number(row, ITERATION_KEYS)
        if iteration is not None:
            iterations.append(iteration)
        value = _number(row, ("n_embedding_calls",))
        if value is not None:
            embedding_calls.append(value)
        value = _number(row, ("n_embedding_texts",))
        if value is not None:
            embedding_texts.append(value)
        value = _number(row, ("embedding_tokens",))
        if value is not None:
            embedding_tokens.append(value)
    return {
        "n_total": len(rows),
        "n_answered": answered,
        # Full-run totals are the most direct cost of executing a frozen suite.
        # Means remain below for comparisons across cells with unequal numbers
        # of questions. Episode population is already counted exactly once via
        # the per-row ingest shares above.
        "total_llm_calls": sum(total_calls),
        "total_prompt_tokens": sum(total_prompt),
        "total_tokens": sum(total_tokens),
        "total_ingest_llm_calls": sum(ingest_calls),
        "total_ingest_tokens": sum(ingest_tokens),
        "total_search_llm_calls": sum(search_calls),
        "total_search_tokens": sum(search_tokens),
        "total_answer_llm_calls": sum(answer_calls),
        "total_answer_tokens": sum(answer_tokens),
        "total_embedding_calls": sum(embedding_calls) if embedding_calls else None,
        "total_embedding_texts": sum(embedding_texts) if embedding_texts else None,
        "total_embedding_tokens": sum(embedding_tokens) if embedding_tokens else None,
        "mean_iterations": _mean(iterations),
        "mean_llm_calls": _mean(total_calls),
        "mean_prompt_tokens": _mean(total_prompt),
        "mean_total_tokens": _mean(total_tokens),
        "median_total_tokens": _median(total_tokens),
        "mean_total_time_s": _mean(total_time),
        "median_total_time_s": _median(total_time),
        "mean_ingest_llm_calls": _mean(ingest_calls),
        "mean_ingest_total_tokens": _mean(ingest_tokens),
        "mean_search_llm_calls": _mean(search_calls),
        "mean_search_total_tokens": _mean(search_tokens),
        "mean_answer_llm_calls": _mean(answer_calls),
        "mean_answer_prompt_tokens": _mean(answer_prompt),
        "mean_answer_total_tokens": _mean(answer_tokens),
        "mean_retrieved": _mean(retrieved),
        "mean_embedding_calls": _mean(embedding_calls),
        "mean_embedding_texts": _mean(embedding_texts),
        "mean_embedding_tokens": _mean(embedding_tokens),
        "finish_reason": dict(Counter(str(row.get("finish_reason") or "") for row in rows)),
    }


def collect_run_metrics(
    rows: list[dict[str, Any]],
    *,
    wall_time_s: float | None = None,
) -> dict[str, Any]:
    """Aggregate ingest + search + answer cost metrics that bench should always report."""

    metrics = _block(rows)
    metrics["n_with_prediction"] = metrics["n_answered"]
    metrics["mean_budget_used"] = metrics["mean_iterations"]
    metrics["wall_time_s"] = None if wall_time_s is None else float(wall_time_s)
    by_benchmark: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        benchmark = str(row.get("benchmark") or "").strip()
        if benchmark:
            grouped[benchmark].append(row)
    for benchmark, group in sorted(grouped.items()):
        by_benchmark[benchmark] = _block(group)
    if by_benchmark:
        metrics["by_benchmark"] = by_benchmark
    return metrics


def load_wall_time(answers: Path) -> float | None:
    """Read whole-run wall time persisted next to an answers/predictions file."""

    candidates = [
        answers.parent / "summary.json",
        answers.with_name(f"{answers.stem}.metrics.json"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("wall_time_s") is not None:
            try:
                return float(payload["wall_time_s"])
            except (TypeError, ValueError):
                continue
    return None


def persist_run_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _fmt_number(value: float | None, spec: str) -> str:
    if value is None:
        return "—"
    if spec.endswith("0f"):
        rounded = int(math.floor(float(value) + 0.5))
        return f"{rounded:,}" if spec.startswith(",") else str(rounded)
    return format(value, spec)


def _answered_cell(metrics: dict[str, Any]) -> str:
    total = int(metrics.get("n_total") or 0)
    answered = int(metrics.get("n_answered") or 0)
    return f"{answered}/{total}"


def _pct_delta(baseline: float, current: float) -> str:
    if baseline == 0:
        return "+0.0%" if current == 0 else "n/a"
    return f"{(current - baseline) / baseline:+.1%}"


_TABLE_ROWS: tuple[tuple[str, str, str], ...] = (
    ("total_llm_calls", "总 LLM calls", ",.0f"),
    ("total_tokens", "总 LLM tokens", ",.0f"),
    ("mean_iterations", "平均 iteration", ".3f"),
    ("mean_llm_calls", "平均 LLM calls", ".3f"),
    ("mean_ingest_llm_calls", "平均 ingest LLM calls", ".3f"),
    ("mean_answer_llm_calls", "平均 answer LLM calls", ".3f"),
    ("mean_prompt_tokens", "平均 prompt tokens", ",.0f"),
    ("mean_ingest_total_tokens", "平均 ingest tokens", ",.0f"),
    ("mean_answer_prompt_tokens", "平均 answer prompt tokens", ",.0f"),
    ("mean_total_tokens", "平均 total tokens", ",.0f"),
    ("mean_answer_total_tokens", "平均 answer total tokens", ",.0f"),
    ("median_total_tokens", "中位 total tokens", ",.0f"),
    ("mean_retrieved", "平均 retrieved", ".1f"),
    ("mean_embedding_calls", "平均 embedding calls", ".3f"),
    ("mean_embedding_texts", "平均 embedded texts", ".1f"),
    ("mean_embedding_tokens", "平均 embedding tokens", ",.0f"),
    ("median_total_time_s", "中位耗时", ".2f"),
    ("wall_time_s", "整轮墙钟", ",.1f"),
)


def format_run_metrics_table(metrics: dict[str, Any]) -> str:
    lines = ["| 指标 | 值 |", "|---|---:|"]
    for key, label, spec in _TABLE_ROWS:
        value = metrics.get(key)
        rendered = _fmt_number(value if value is None else float(value), spec)
        if key == "median_total_time_s" and value is not None:
            rendered += "s"
        elif key == "wall_time_s" and value is not None:
            rendered += "s"
        lines.append(f"| {label} | {rendered} |")
    lines.append(f"| 正常作答 | {_answered_cell(metrics)} |")
    return "\n".join(lines)


def format_compare_table(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    baseline_label: str = "Off",
    current_label: str = "On",
) -> str:
    lines = [
        f"| 指标 | {baseline_label} | {current_label} | 变化 |",
        "|---|---:|---:|---:|",
    ]
    for key, label, spec in _TABLE_ROWS:
        left = baseline.get(key)
        right = current.get(key)
        left_text = _fmt_number(None if left is None else float(left), spec)
        right_text = _fmt_number(None if right is None else float(right), spec)
        if key == "median_total_time_s":
            if left is not None:
                left_text += "s"
            if right is not None:
                right_text += "s"
        elif key == "wall_time_s":
            if left is not None:
                left_text += "s"
            if right is not None:
                right_text += "s"
        if left is None or right is None:
            delta = "—"
        else:
            delta = _pct_delta(float(left), float(right))
        lines.append(f"| {label} | {left_text} | {right_text} | {delta} |")
    left_n = int(baseline.get("n_answered") or 0)
    right_n = int(current.get("n_answered") or 0)
    lines.append(
        f"| 正常作答 | {_answered_cell(baseline)} | {_answered_cell(current)} | "
        f"{right_n - left_n:+d} |"
    )
    return "\n".join(lines)
