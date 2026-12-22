from __future__ import annotations

import argparse
import contextlib
import fcntl
from functools import wraps
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ContextManager, Iterator

import httpx

from .constants import BENCHMARKS, DATA_ROOT, FORMAT_SIZES, RESULT_LABEL
from .io import dump_json, recover_jsonl, write_jsonl_row
from .llm import ChatModel
from .memory_api import HttpMemorySystem, unpack_search_result
from .metrics import (
    collect_run_metrics,
    format_compare_table,
    format_run_metrics_table,
    load_wall_time,
    persist_run_metrics,
)
from .progress import TerminalProgress
from .prompts import render_answer_prompt
from .sampling import resolve_selection
from .scoring import format_score_table, score_one, summarize
from .usage import LlmUsage
from .revisit_runtime import (
    REVISIT,
    ORDERS,
    memory_source_metadata,
    score_contract,
    ordered_questions,
    selection as revisit_selection,
    summarize_revisit,
)


FORMAT_CHOICES = ("subset", "full", "all")
INGEST_STAGE = "add"
TaskKey = tuple[str, str]


def _serialized_revisit(function):
    """Coordinate resumed HTTP writers and judges before touching checkpoints."""

    @wraps(function)
    def wrapped(args):
        if REVISIT not in (getattr(args, "benchmark", None) or []):
            return function(args)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as stack:
            source = getattr(args, "answers", None)
            if source:
                source = Path(source)
                if source.resolve() == output.resolve():
                    raise ValueError("scores output must differ from answers input")
                native_lock = source.parent / ".run.lock"
                path = (
                    native_lock
                    if native_lock.exists()
                    else source.with_name(f".{source.name}.lock")
                )
                guard = stack.enter_context(path.open("a"))
                fcntl.flock(guard, fcntl.LOCK_SH)
            guard = stack.enter_context(
                output.with_name(f".{output.name}.lock").open("a")
            )
            fcntl.flock(guard, fcntl.LOCK_EX)
            return function(args)

    return wrapped


def _task_key(benchmark: Any, idx: Any) -> TaskKey:
    return str(benchmark), str(idx)


def _row_key(row: dict[str, Any]) -> TaskKey:
    return _task_key(row.get("benchmark"), row.get("idx"))


def _rows_by_key(rows: list[dict[str, Any]]) -> dict[TaskKey, dict[str, Any]]:
    result: dict[TaskKey, dict[str, Any]] = {}
    for row in rows:
        key = _row_key(row)
        if not all(key):
            raise ValueError(f"checkpoint row is missing benchmark/idx: {row}")
        result[key] = row
    return result


def _requested_benchmarks(args: argparse.Namespace) -> list[str] | None:
    values = [str(value) for value in (getattr(args, "benchmark", None) or [])]
    return list(dict.fromkeys(values)) or None


def _filter_selection(
    selection: dict[str, list[str]], benchmarks: list[str] | None
) -> dict[str, list[str]]:
    if not benchmarks:
        return selection
    missing = [benchmark for benchmark in benchmarks if benchmark not in selection]
    if missing:
        raise ValueError(f"selection is missing benchmark(s): {missing}")
    return {benchmark: selection[benchmark] for benchmark in benchmarks}


def _selection_keys(selection: dict[str, list[str]]) -> set[TaskKey]:
    return {
        _task_key(benchmark, idx)
        for benchmark in selection
        for idx in selection[benchmark]
    }


def _load_checkpoint(path: Path, *, resume: bool) -> list[dict[str, Any]]:
    if not resume or not path.exists():
        return []
    rows, repaired = recover_jsonl(path)
    if repaired:
        print(f"repaired JSONL checkpoint tail: {path}", file=sys.stderr)
    return rows


def _validate_reused_row(
    row: dict[str, Any],
    *,
    benchmark: str,
    item: dict[str, Any],
    random_sample: bool,
    seed: int,
    query_order: str = "primary",
) -> None:
    if benchmark == REVISIT and row.get("query_order", "primary") != query_order:
        raise ValueError(
            f"checkpoint query order mismatch for {benchmark}/{item.get('idx')}"
        )
    if str(row.get("question", "")) != str(item.get("question", "")):
        raise ValueError(
            f"checkpoint question mismatch for {benchmark}/{item.get('idx')}"
        )
    if "random" in row and bool(row.get("random")) != bool(random_sample):
        raise ValueError(
            f"checkpoint sampling mode mismatch for {benchmark}/{item.get('idx')}"
        )
    if random_sample and "seed" in row and int(row.get("seed")) != int(seed):
        raise ValueError(f"checkpoint seed mismatch for {benchmark}/{item.get('idx')}")


def _validate_checkpoint_sampling(
    rows_by_key: dict[TaskKey, dict[str, Any]],
    selected_keys: set[TaskKey],
    *,
    random_sample: bool,
    seed: int,
) -> None:
    for key in selected_keys & rows_by_key.keys():
        row = rows_by_key[key]
        if "random" in row and bool(row.get("random")) != bool(random_sample):
            raise ValueError(f"checkpoint sampling mode mismatch for {key[0]}/{key[1]}")
        if random_sample and "seed" in row and int(row.get("seed")) != int(seed):
            raise ValueError(f"checkpoint seed mismatch for {key[0]}/{key[1]}")


def _format_selections(
    args: argparse.Namespace,
) -> list[tuple[str, dict[str, list[str]]]]:
    wanted = _requested_benchmarks(args)
    if wanted and REVISIT in wanted:
        if wanted != [REVISIT]:
            raise ValueError(
                "controlled-revisit must run separately from mixed benchmarks"
            )
        return [
            ("full" if args.format == "all" else args.format, revisit_selection(args))
        ]
    if args.format != "all":
        return [
            (
                args.format,
                _filter_selection(
                    resolve_selection(
                        data_root=args.data_root,
                        format_name=args.format,
                        random_sample=args.random,
                        seed=args.seed,
                    ),
                    wanted,
                ),
            )
        ]

    full = _filter_selection(
        resolve_selection(
            data_root=args.data_root,
            format_name="full",
            random_sample=args.random,
            seed=args.seed,
        ),
        wanted,
    )
    subset = {
        benchmark: indices[: FORMAT_SIZES["subset"]]
        for benchmark, indices in full.items()
    }
    if not args.random:
        fixed_subset = _filter_selection(
            resolve_selection(
                data_root=args.data_root,
                format_name="subset",
                random_sample=False,
                seed=args.seed,
            ),
            wanted,
        )
        if subset != fixed_subset:
            raise ValueError("fixed subset must be the prefix of fixed full selection")
    return [("subset", subset), ("full", full)]


def selected_items(
    *, data_root: Path, selection: dict[str, list[str]], query_order: str = "primary"
) -> Iterator[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    from .io import load_dataset

    for benchmark in selection:
        if benchmark not in selection:
            continue
        selected = set(selection[benchmark])
        value = load_dataset(data_root / f"{benchmark}.json")
        found: set[str] = set()
        for episode in value["episodes"]:
            ordered = (
                ordered_questions(episode, query_order)
                if benchmark == REVISIT
                else episode["questions"]
            )
            questions = [item for item in ordered if str(item["idx"]) in selected]
            if questions:
                found.update(str(item["idx"]) for item in questions)
                yield benchmark, episode, questions
        missing = selected - found
        if missing:
            raise ValueError(
                f"{benchmark}: selected idx not found: {sorted(missing)[:5]}"
            )


AnswerUnit = tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]


def _worker_pool(workers: int) -> ContextManager[ThreadPoolExecutor | None]:
    """One pool for the whole stage, or none when running serially.

    Threads outlive a single wave so that each worker's cloned answer client is
    built once per run rather than once per wave.
    """

    if workers <= 1:
        return contextlib.nullcontext(None)
    return ThreadPoolExecutor(max_workers=workers)


def _map_tasks(
    worker: Any, tasks: list[Any], *, pool: ThreadPoolExecutor | None
) -> Iterator[Any]:
    """Run tasks serially or across the shared pool, yielding as they finish."""

    if pool is None or len(tasks) <= 1:
        for task in tasks:
            yield worker(task)
        return
    futures = [pool.submit(worker, task) for task in tasks]
    for future in as_completed(futures):
        yield future.result()


def _pending_units(
    *,
    args: argparse.Namespace,
    selection: dict[str, list[str]],
    rows_by_key: dict[TaskKey, dict[str, Any]],
) -> list[AnswerUnit]:
    units: list[AnswerUnit] = []
    for benchmark, episode, questions in selected_items(
        data_root=args.data_root,
        selection=selection,
        query_order=getattr(args, "query_order", "primary"),
    ):
        for item in questions:
            existing = rows_by_key.get(_task_key(benchmark, item["idx"]))
            if existing is not None:
                _validate_reused_row(
                    existing,
                    benchmark=benchmark,
                    item=item,
                    random_sample=args.random,
                    seed=args.seed,
                    query_order=getattr(args, "query_order", "primary"),
                )
        pending = [
            item
            for item in questions
            if _task_key(benchmark, item["idx"]) not in rows_by_key
        ]
        if pending:
            units.append((benchmark, episode, questions, pending))
    return units


class _ModelPerWorker:
    """Hands each worker thread its own answer client.

    `ChatModel` records `last_usage` and `last_latency_s` on itself, so sharing
    one client across workers would attribute tokens to the wrong question.
    """

    def __init__(self, template: ChatModel) -> None:
        self._template = template
        self._local = threading.local()

    def get(self) -> ChatModel:
        found = getattr(self._local, "model", None)
        if found is None:
            found = self._template.clone()
            self._local.model = found
        return found


@dataclass
class _EpisodeCount:
    """How many episodes have been written, for the counter beside the bar."""

    total: int
    done: int = 0

    def label(self) -> str:
        return f"{self.done}/{self.total}"


class _IngestWatch:
    """Mirror the participant's own ingest counters into the progress display.

    An episode's corpus is written with a single blocking `/add`, so the harness
    cannot tell from its side whether that call is on its first extraction block
    or its last. Asking the participant while it works is what turns a lane that
    would otherwise read `add ...` for an hour into `add block 12/37`.
    Participants without a `/progress` endpoint just keep the bare stage.
    """

    def __init__(
        self, memory_system: Any, progress: TerminalProgress, *, interval: float = 1.0,
    ) -> None:
        self._memory_system = memory_system
        self._progress = progress
        self._interval = max(0.1, float(interval))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_IngestWatch":
        if not callable(getattr(self._memory_system, "progress", None)):
            return self
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval * 4)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            snapshot = self._memory_system.progress()
            for episode_id, state in snapshot.items():
                if str(state.get("stage") or "") != INGEST_STAGE:
                    continue
                self._progress.count_lane(
                    str(episode_id),
                    stage=INGEST_STAGE,
                    done=int(state.get("done") or 0),
                    total=int(state.get("total") or 0),
                    unit=str(state.get("unit") or "block"),
                )


def _answer_row(
    *,
    args: argparse.Namespace,
    format_name: str,
    benchmark: str,
    episode: dict[str, Any],
    item: dict[str, Any],
    retrieved: list[dict[str, Any]],
    prediction: str,
    answer_model: str,
    add_usage: LlmUsage,
    ingest_share: LlmUsage,
    search_usage: LlmUsage,
    answer_usage: LlmUsage,
    ingest_detail: dict[str, Any],
    ingest_parts: int = 1,
    search_detail: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    total = ingest_share + search_usage + answer_usage
    search_detail = search_detail or {}
    ingest_embedding = ingest_detail.get("embedding_usage") or {}
    search_embedding = search_detail.get("embedding_usage") or {}
    n_questions = max(1, int(ingest_parts))
    ingest_embedding_calls = float(ingest_embedding.get("n_embedding_calls") or 0)
    ingest_embedding_texts = float(ingest_embedding.get("n_embedding_texts") or 0)
    ingest_embedding_tokens = float(ingest_embedding.get("embedding_tokens") or 0)
    search_embedding_calls = float(search_embedding.get("n_embedding_calls") or 0)
    search_embedding_texts = float(search_embedding.get("n_embedding_texts") or 0)
    search_embedding_tokens = float(search_embedding.get("embedding_tokens") or 0)
    return {
        "idx": str(item["idx"]),
        "benchmark": benchmark,
        "episode_id": episode["episode_id"],
        "question": item["question"],
        "category": item.get("category", ""),
        "subcategory": item.get("metadata", {}).get("subcategory", ""),
        "prediction": prediction,
        "retrieved_memories": retrieved if args.keep_retrieval else None,
        "n_retrieved": len(retrieved),
        "answer_model": answer_model,
        "format": format_name,
        "format_origin": format_name,
        "random": args.random,
        "seed": args.seed,
        "result_label": "controlled-revisit derived benchmark"
        if benchmark == REVISIT
        else RESULT_LABEL,
        **(
            {"query_order": getattr(args, "query_order", "primary")}
            if benchmark == REVISIT
            else {}
        ),
        **add_usage.as_fields("ingest_episode"),
        **ingest_share.as_fields("ingest"),
        **search_usage.as_fields("search"),
        **answer_usage.as_fields("answer"),
        "ingest_episode_embedding_calls": ingest_embedding_calls,
        "ingest_episode_embedding_texts": ingest_embedding_texts,
        "ingest_episode_embedding_tokens": ingest_embedding_tokens,
        "ingest_embedding_calls": ingest_embedding_calls / n_questions,
        "ingest_embedding_texts": ingest_embedding_texts / n_questions,
        "ingest_embedding_tokens": ingest_embedding_tokens / n_questions,
        "search_embedding_calls": search_embedding_calls,
        "search_embedding_texts": search_embedding_texts,
        "search_embedding_tokens": search_embedding_tokens,
        "n_embedding_calls": ingest_embedding_calls / n_questions
        + search_embedding_calls,
        "n_embedding_texts": ingest_embedding_texts / n_questions
        + search_embedding_texts,
        "embedding_tokens": ingest_embedding_tokens / n_questions
        + search_embedding_tokens,
        "n_llm_calls": total.n_llm_calls,
        "budget_used": int(search_detail.get("budget_used") or 1),
        "n_loops": int(
            search_detail.get("n_loops") or search_detail.get("budget_used") or 1
        ),
        "trajectory_path": search_detail.get("trajectory_path"),
        "prompt_tokens": total.prompt_tokens,
        "completion_tokens": total.completion_tokens,
        "total_tokens": total.total_tokens,
        "total_time_s": total.latency_s,
        "finish_reason": finish_reason
        or search_detail.get("participant_finish_reason")
        or ("terminate" if str(prediction).strip() else "empty"),
        "ingest_extraction_failed": bool(ingest_detail.get("extraction_failed")),
        **(
            {
                "population_cache_reused": bool(
                    ingest_detail["population_cache_reused"]
                ),
                "actual_population_llm_calls": ingest_detail.get(
                    "actual_population_llm_calls"
                ),
                "actual_population_time_s": ingest_detail.get(
                    "actual_population_time_s"
                ),
                "cold_population_time_s": ingest_detail.get(
                    "cold_population_latency_s"
                ),
            }
            if "population_cache_reused" in ingest_detail
            else {}
        ),
        "ingest_windows_failed": int(ingest_detail.get("n_windows_failed") or 0),
        "ingest_extraction_failures": list(
            ingest_detail.get("extraction_failures") or []
        ),
    }


def _answer_stage(
    *,
    args: argparse.Namespace,
    format_name: str,
    selection: dict[str, list[str]],
    memory_system: HttpMemorySystem,
    answer_model: ChatModel,
    rows_by_key: dict[TaskKey, dict[str, Any]],
    output: Any,
    loaded_episodes: set[str],
    episode_usage: dict[str, LlmUsage],
    episode_ingest: dict[str, dict[str, Any]],
) -> None:
    """Run `--parallel` episodes at a time, each one ingest-then-answer.

    Episodes are the only unit that runs concurrently. Within one episode
    everything is sequential: a memory design decides whether an incoming fact
    is new, an update, or a contradiction by looking at what it has already
    stored, so overlapping writes into one store let two conflicting facts both
    land as new. Answering waits for the whole corpus for the same reason -- a
    question served mid-ingest is answered from a partial memory.
    """

    selected_keys = _selection_keys(selection)
    reusable = selected_keys & rows_by_key.keys()
    progress = TerminalProgress(
        f"answer/{format_name}",
        total=len(selected_keys),
        initial=len(reusable),
        reused=len(reusable),
    )
    workers = max(1, int(getattr(args, "parallel", 1) or 1))
    units = _pending_units(args=args, selection=selection, rows_by_key=rows_by_key)
    if REVISIT in selection:
        units.sort(key=lambda unit: len(unit[3]), reverse=True)
    episodes = _EpisodeCount(
        total=sum(
            1
            for unit in units
            if f"{unit[0]}:{unit[1]['episode_id']}" not in loaded_episodes
        )
    )
    progress.set_counter("episodes", episodes.label())
    models = _ModelPerWorker(answer_model)
    guard = threading.Lock()

    def run_episode(unit: AnswerUnit) -> None:
        benchmark, episode, questions, pending = unit
        episode_id = f"{benchmark}:{episode['episode_id']}"
        if episode_id not in loaded_episodes:
            progress.set_lane(
                episode_id, label=episode_id, stage=INGEST_STAGE, unit="block"
            )
            usage, detail = memory_system.add(
                episode_id=episode_id,
                memories=[
                    {
                        key: memory[key]
                        for key in ("id", "text", "created_at")
                        if key in memory
                    }
                    for memory in episode["memories"]
                ]
                if benchmark == REVISIT
                else episode["memories"],
                metadata={
                    "benchmark": benchmark,
                    **(
                        {
                            "memory_metadata": memory_source_metadata(episode)
                        }
                        if benchmark == REVISIT
                        else episode.get("metadata", {})
                    ),
                },
            )
            if "cold_population_latency_s" in detail:
                detail["actual_population_time_s"] = usage.latency_s
                usage = replace(
                    usage, latency_s=float(detail["cold_population_latency_s"])
                )
            with guard:
                episode_usage[episode_id] = usage
                episode_ingest[episode_id] = detail
                loaded_episodes.add(episode_id)
                episodes.done += 1
                progress.set_counter("episodes", episodes.label())
        add_usage = episode_usage.get(episode_id, LlmUsage())
        ingest_detail = episode_ingest.get(episode_id) or {}
        ingest_share = add_usage.share(len(questions))
        client = models.get()

        def lane(stage: str, position: int) -> None:
            progress.set_lane(
                episode_id,
                label=episode_id,
                stage=stage,
                done=position,
                total=len(pending),
                unit="q",
            )

        for position, item in enumerate(pending, start=1):
            lane("search", position)
            search_failed = False
            try:
                (
                    retrieved,
                    search_usage,
                    participant_answer,
                    search_detail,
                ) = unpack_search_result(
                    memory_system.search(
                        episode_id=episode_id, query=item["question"], top_k=args.top_k,
                    )
                )
            except httpx.HTTPError as exc:
                if benchmark == REVISIT:
                    raise RuntimeError(
                        f"revisit search failed at {episode_id}/{item['idx']}; resume this episode"
                    ) from exc
                print(
                    f"{episode_id} search failed idx={item['idx']}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                retrieved = []
                search_usage = LlmUsage()
                participant_answer = ""
                search_detail = {}
                search_failed = True
            if search_failed:
                prediction = ""
                answer_usage = LlmUsage()
                answer_model = "error"
                finish_reason = "error"
            elif participant_answer is not None:
                prediction = participant_answer
                answer_usage = LlmUsage()
                answer_model = "participant"
                finish_reason = None
            else:
                lane("answer", position)
                prompt = render_answer_prompt(benchmark, item, retrieved)
                prediction = client.complete(prompt=prompt, max_tokens=args.max_tokens)
                answer_usage = LlmUsage.from_chat(
                    client.last_usage, latency_s=client.last_latency_s, n_llm_calls=1,
                )
                answer_model = client.model
                finish_reason = None
            row = _answer_row(
                args=args,
                format_name=format_name,
                benchmark=benchmark,
                episode=episode,
                item=item,
                retrieved=retrieved,
                prediction=prediction,
                answer_model=answer_model,
                add_usage=add_usage,
                ingest_share=ingest_share,
                search_usage=search_usage,
                answer_usage=answer_usage,
                ingest_detail=ingest_detail,
                ingest_parts=len(questions),
                search_detail=search_detail,
                finish_reason=finish_reason,
            )
            with guard:
                write_jsonl_row(output, row)
                rows_by_key[_row_key(row)] = row
                progress.update()
        progress.drop_lane(episode_id)

    with _IngestWatch(memory_system, progress):
        with _worker_pool(workers) as pool:
            for _ in _map_tasks(run_episode, units, pool=pool):
                pass
    progress.close()


@_serialized_revisit
def answer(args: argparse.Namespace) -> None:
    selections = _format_selections(args)
    checkpoint_rows = _load_checkpoint(args.output, resume=args.resume)
    rows_by_key = _rows_by_key(checkpoint_rows)
    selected_union = set().union(*(_selection_keys(value) for _, value in selections))
    _validate_checkpoint_sampling(
        rows_by_key, selected_union, random_sample=args.random, seed=args.seed,
    )
    pending = selected_union - rows_by_key.keys()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not pending:
        for format_name, selection in selections:
            count = len(_selection_keys(selection))
            progress = TerminalProgress(
                f"answer/{format_name}", total=count, initial=count, reused=count
            )
            progress.close()
        selected_rows = [
            rows_by_key[key] for key in selected_union if key in rows_by_key
        ]
        _emit_run_metrics(selected_rows, answers=args.output, persist=True)
        return

    memory_system = HttpMemorySystem(
        base_url=args.memory_url,
        api_key=args.memory_api_key or os.environ.get("MEMORY_API_KEY", ""),
        timeout=args.memory_timeout or args.timeout,
    )
    answer_model = ChatModel.from_agent_env()
    answer_model.timeout = args.timeout
    if any(REVISIT in chosen for _, chosen in selections):
        answer_model.api_gate_dir = str(
            Path(__file__).resolve().parents[1] / "cache/revisit/api-gate"
        )
    loaded_episodes: set[str] = set()
    episode_usage: dict[str, LlmUsage] = {}
    episode_ingest: dict[str, dict[str, Any]] = {}
    previous_wall_time = (load_wall_time(args.output) or 0.0) if args.resume else 0.0
    started = time.perf_counter()
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as output:
        for format_name, selection in selections:
            _answer_stage(
                args=args,
                format_name=format_name,
                selection=selection,
                memory_system=memory_system,
                answer_model=answer_model,
                rows_by_key=rows_by_key,
                output=output,
                loaded_episodes=loaded_episodes,
                episode_usage=episode_usage,
                episode_ingest=episode_ingest,
            )
    selected_rows = [rows_by_key[key] for key in selected_union if key in rows_by_key]
    _emit_run_metrics(
        selected_rows,
        answers=args.output,
        wall_time_s=previous_wall_time + time.perf_counter() - started,
        persist=True,
    )


def _metrics_path(answers: Path) -> Path:
    return answers.with_name(f"{answers.stem}.metrics.json")


def _emit_run_metrics(
    rows: list[dict[str, Any]],
    *,
    answers: Path,
    wall_time_s: float | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    metrics = collect_run_metrics(
        rows,
        wall_time_s=(
            wall_time_s if wall_time_s is not None else load_wall_time(answers)
        ),
    )
    if persist:
        persist_run_metrics(_metrics_path(answers), metrics)
    print(format_run_metrics_table(metrics))
    return metrics


def _summary_path(path: Path, format_name: str, *, cascade: bool) -> Path:
    if not cascade:
        return path
    suffix = path.suffix or ".json"
    return path.with_name(f"{path.stem}.{format_name}{suffix}")


def _score_row(
    *,
    args: argparse.Namespace,
    format_name: str,
    benchmark: str,
    episode: dict[str, Any],
    item: dict[str, Any],
    prediction: str,
    judge_model: ChatModel,
) -> dict[str, Any]:
    try:
        result = score_one(
            benchmark=benchmark,
            item=item,
            prediction=prediction,
            episode_metadata=episode.get("metadata", {}),
            judge_model=judge_model,
            judge_parallel=max(1, int(getattr(args, "parallel", 1))),
        )
        error = None
    except Exception as exc:
        if args.fail_fast:
            raise
        result = {
            "score": 0.0,
            "correct": False,
            "judge_type": item.get("judge", {}).get("type", ""),
            "judge_raw": [],
        }
        error = f"{type(exc).__name__}: {exc}"
    return {
        "idx": str(item["idx"]),
        "benchmark": benchmark,
        "episode_id": episode["episode_id"],
        "question": item["question"],
        "category": item.get("category", ""),
        "subcategory": item.get("metadata", {}).get("subcategory", ""),
        "prediction": prediction,
        "judge_model": judge_model.model,
        **({"score_contract": score_contract(benchmark, episode, item, judge_model)} if benchmark == REVISIT else {}),
        "format": format_name,
        "format_origin": format_name,
        "random": args.random,
        "seed": args.seed,
        "result_label": "controlled-revisit derived benchmark"
        if benchmark == REVISIT
        else RESULT_LABEL,
        **(
            {"query_order": getattr(args, "query_order", "primary")}
            if benchmark == REVISIT
            else {}
        ),
        "error": error,
        **(
            {
                key: episode["metadata"][key]
                for key in ("source_benchmark", "source_episode_id", "cell_id")
            }
            if benchmark == REVISIT
            else {}
        ),
        **result,
    }


def _evaluate_stage(
    *,
    args: argparse.Namespace,
    format_name: str,
    selection: dict[str, list[str]],
    predictions: dict[TaskKey, dict[str, Any]],
    judge_model: ChatModel,
    rows_by_key: dict[TaskKey, dict[str, Any]],
    output: Any,
    cascade: bool,
) -> None:
    selected_keys = _selection_keys(selection)
    units = list(selected_items(
        data_root=args.data_root, selection=selection,
        query_order=getattr(args, "query_order", "primary"),
    ))
    contracts = {
        _task_key(benchmark, item["idx"]): score_contract(benchmark, episode, item, judge_model)
        for benchmark, episode, questions in units if benchmark == REVISIT
        for item in questions
    }
    reusable = {
        key
        for key in selected_keys
        if key in rows_by_key
        and not rows_by_key[key].get("error")
        and (
            key[0] != REVISIT
            or (rows_by_key[key].get("prediction") == str(predictions.get(key, {}).get("prediction", ""))
                and rows_by_key[key].get("score_contract") == contracts.get(key))
        )
    }
    pending: list[tuple[TaskKey, str, dict[str, Any], dict[str, Any], str]] = []
    for benchmark, episode, questions in units:
        for item in questions:
            key = _task_key(benchmark, item["idx"])
            if key in reusable:
                _validate_reused_row(
                    rows_by_key[key],
                    benchmark=benchmark,
                    item=item,
                    random_sample=args.random,
                    seed=args.seed,
                    query_order=getattr(args, "query_order", "primary"),
                )
                continue
            prediction_row = predictions.get(key, {})
            if prediction_row:
                _validate_reused_row(
                    prediction_row,
                    benchmark=benchmark,
                    item=item,
                    random_sample=args.random,
                    seed=args.seed,
                    query_order=getattr(args, "query_order", "primary"),
                )
            pending.append(
                (
                    key,
                    benchmark,
                    episode,
                    item,
                    str(prediction_row.get("prediction", "")),
                )
            )

    progress = TerminalProgress(
        f"evaluate/{format_name}",
        total=len(selected_keys),
        initial=len(reusable),
        reused=len(reusable),
    )
    parallel = max(1, int(getattr(args, "parallel", 1)))
    write_lock = threading.Lock()

    def _commit(key: TaskKey, row: dict[str, Any], benchmark: str) -> None:
        with write_lock:
            write_jsonl_row(output, row)
            rows_by_key[key] = row
            progress.update(benchmark=benchmark, error=bool(row.get("error")))

    def _run_one(
        job: tuple[TaskKey, str, dict[str, Any], dict[str, Any], str]
    ) -> tuple[TaskKey, dict[str, Any], str]:
        key, benchmark, episode, item, prediction = job
        row = _score_row(
            args=args,
            format_name=format_name,
            benchmark=benchmark,
            episode=episode,
            item=item,
            prediction=prediction,
            judge_model=judge_model.clone()
            if hasattr(judge_model, "clone")
            else judge_model,
        )
        return key, row, benchmark

    try:
        if parallel == 1 or len(pending) <= 1:
            for job in pending:
                key, row, benchmark = _run_one(job)
                _commit(key, row, benchmark)
        else:
            with ThreadPoolExecutor(max_workers=min(parallel, len(pending))) as pool:
                futures = [pool.submit(_run_one, job) for job in pending]
                for future in as_completed(futures):
                    key, row, benchmark = future.result()
                    _commit(key, row, benchmark)
    except Exception:
        progress.close()
        raise
    progress.close()

    stage_rows = [rows_by_key[key] for key in selected_keys if key in rows_by_key]
    expected = {benchmark: len(indices) for benchmark, indices in selection.items()}
    summary = summarize(stage_rows, expected=expected)
    if REVISIT in selection:
        summary["revisit"] = summarize_revisit(stage_rows)
    stage_predictions = [
        predictions[key] for key in selected_keys if key in predictions
    ]
    run_metrics = collect_run_metrics(
        stage_predictions, wall_time_s=load_wall_time(args.answers),
    )
    summary.update(
        {
            "format": format_name,
            "random": args.random,
            "seed": args.seed,
            "judge_model": judge_model.model,
            "reused": len(reusable),
            "pending": len(selected_keys) - len(stage_rows),
            "errors": sum(bool(row.get("error")) for row in stage_rows),
            "result_label": "controlled-revisit derived benchmark"
            if REVISIT in selection
            else RESULT_LABEL,
            "run_metrics": run_metrics,
        }
    )
    stage_path = _summary_path(args.summary, format_name, cascade=cascade)
    dump_json(stage_path, summary)
    dump_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(format_score_table(summary))
    print(format_run_metrics_table(run_metrics))


@_serialized_revisit
def evaluate(args: argparse.Namespace) -> None:
    selections = _format_selections(args)
    answer_rows, repaired = recover_jsonl(args.answers)
    if repaired:
        print(f"repaired JSONL checkpoint tail: {args.answers}", file=sys.stderr)
    predictions = _rows_by_key(answer_rows)
    checkpoint_rows = _load_checkpoint(args.output, resume=args.resume)
    rows_by_key = _rows_by_key(checkpoint_rows)
    selected_union = set().union(*(_selection_keys(value) for _, value in selections))
    missing_predictions = selected_union - predictions.keys()
    if missing_predictions:
        example = sorted(missing_predictions)[:5]
        raise ValueError(
            f"answers checkpoint is missing {len(missing_predictions)} selected rows; "
            f"examples={example}. Resume `python -m bench answer` first."
        )
    _validate_checkpoint_sampling(
        predictions, selected_union, random_sample=args.random, seed=args.seed,
    )
    _validate_checkpoint_sampling(
        rows_by_key, selected_union, random_sample=args.random, seed=args.seed,
    )
    pending = {
        key
        for key in selected_union
        if key not in rows_by_key
        or rows_by_key[key].get("error")
        or (
            key[0] == REVISIT
            and rows_by_key[key].get("prediction")
            != predictions.get(key, {}).get("prediction")
        )
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    if pending:
        judge_env = getattr(args, "judge_env", None)
        judge_model: Any = ChatModel.from_judge_env(judge_env) if judge_env else ChatModel.from_judge_env()
        if getattr(args, "reasoning_effort", None):
            judge_model.reasoning_effort = args.reasoning_effort
            judge_model.disable_thinking = False
        judge_model.timeout = args.timeout
        if any(REVISIT in chosen for _, chosen in selections):
            judge_model.api_gate_dir = str(
                Path(__file__).resolve().parents[1] / "cache/revisit/api-gate"
            )
        parallel = max(1, int(getattr(args, "parallel", 1)))
        if parallel > 1:
            judge_model.limiter = threading.BoundedSemaphore(parallel)
    else:
        model = next(
            (
                str(row.get("judge_model"))
                for row in rows_by_key.values()
                if row.get("judge_model")
            ),
            "checkpoint",
        )
        judge_model = SimpleNamespace(model=model)
    with args.output.open("a" if args.resume else "w", encoding="utf-8") as output:
        for format_name, selection in selections:
            _evaluate_stage(
                args=args,
                format_name=format_name,
                selection=selection,
                predictions=predictions,
                judge_model=judge_model,
                rows_by_key=rows_by_key,
                output=output,
                cascade=len(selections) > 1,
            )


def _selected_answer_rows(
    args: argparse.Namespace, rows_by_key: dict[TaskKey, dict[str, Any]]
) -> list[dict[str, Any]]:
    if not getattr(args, "format", None) and not _requested_benchmarks(args):
        return list(rows_by_key.values())
    if not getattr(args, "format", None):
        args.format = "all"
    selected = set().union(
        *(_selection_keys(selection) for _, selection in _format_selections(args))
    )
    missing = selected - rows_by_key.keys()
    if missing:
        example = sorted(missing)[:5]
        raise ValueError(
            f"answers file is missing {len(missing)} selected rows; examples={example}"
        )
    return [rows_by_key[key] for key in selected]


def report(args: argparse.Namespace) -> None:
    rows, repaired = recover_jsonl(args.answers)
    if repaired:
        print(f"repaired JSONL checkpoint tail: {args.answers}", file=sys.stderr)
    rows_by_key = _rows_by_key(rows)
    selected_rows = _selected_answer_rows(args, rows_by_key)
    metrics = collect_run_metrics(
        selected_rows, wall_time_s=load_wall_time(args.answers),
    )
    if args.compare:
        compare_rows, compare_repaired = recover_jsonl(args.compare)
        if compare_repaired:
            print(f"repaired JSONL checkpoint tail: {args.compare}", file=sys.stderr)
        compare_metrics = collect_run_metrics(
            _selected_answer_rows(args, _rows_by_key(compare_rows)),
            wall_time_s=load_wall_time(args.compare),
        )
        table = format_compare_table(
            metrics,
            compare_metrics,
            baseline_label=args.baseline_label,
            current_label=args.label,
        )
        payload = {
            "baseline": metrics,
            "current": compare_metrics,
            "baseline_label": args.baseline_label,
            "label": args.label,
        }
    else:
        table = format_run_metrics_table(metrics)
        payload = metrics
    print(table)
    if args.output:
        dump_json(args.output, payload)


def _add_selection_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--data-root", type=Path, default=DATA_ROOT)
    command.add_argument(
        "--format",
        choices=FORMAT_CHOICES,
        default="all",
        help="all runs subset first, then reuses it while completing full",
    )
    command.add_argument(
        "--benchmark",
        action="append",
        choices=(*BENCHMARKS, REVISIT),
        help="limit to selected benchmark(s); default: all",
    )
    command.add_argument("--random", action="store_true")
    command.add_argument("--query-order", choices=ORDERS, default="primary")
    command.add_argument(
        "--episode",
        action="append",
        help="select complete controlled-revisit episode(s)",
    )
    command.add_argument("--seed", type=int, default=42)
    resume = command.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true")
    resume.add_argument(
        "--overwrite",
        dest="resume",
        action="store_false",
        help="discard the existing output instead of resuming",
    )
    command.set_defaults(resume=True)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Run the mixed AML-style memory benchmark"
    )
    sub = root.add_subparsers(dest="command", required=True)
    answer_parser = sub.add_parser(
        "answer", help="Add/search memory and generate controlled answers"
    )
    answer_parser.add_argument("--memory-url", required=True)
    answer_parser.add_argument("--memory-api-key", default="")
    answer_parser.add_argument("--output", type=Path, required=True)
    _add_selection_options(answer_parser)
    answer_parser.add_argument("--top-k", type=int, default=10)
    answer_parser.add_argument("--max-tokens", type=int, default=2048)
    answer_parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="episodes running at once. Each one ingests its whole corpus and "
        "only then answers its questions, one at a time, so this is the only "
        "parallelism in the run and the only knob that changes how much a "
        "participant may do concurrently",
    )
    answer_parser.add_argument("--timeout", type=float, default=180.0)
    answer_parser.add_argument(
        "--memory-timeout",
        type=float,
        default=0.0,
        help="participant /add and /search timeout; defaults to --timeout. "
        "Corpus ingestion and LLM-heavy retrieval usually need much more.",
    )
    answer_parser.add_argument("--keep-retrieval", action="store_true")
    answer_parser.set_defaults(func=answer)

    eval_parser = sub.add_parser(
        "evaluate", help="Evaluate saved answers with official/AML judges"
    )
    eval_parser.add_argument("--judge-env", type=Path)
    eval_parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    eval_parser.add_argument("--answers", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--summary", type=Path, required=True)
    _add_selection_options(eval_parser)
    eval_parser.add_argument("--timeout", type=float, default=180.0)
    eval_parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="concurrent judge workers; completed scores are reused on resume",
    )
    eval_parser.add_argument("--fail-fast", action="store_true")
    eval_parser.set_defaults(func=evaluate)

    report_parser = sub.add_parser(
        "report", help="Report iteration/token/latency metrics from saved answers",
    )
    report_parser.add_argument("--answers", type=Path, required=True)
    report_parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="optional second answers file for an Off/On-style delta table",
    )
    report_parser.add_argument("--baseline-label", default="Off")
    report_parser.add_argument("--label", default="On")
    report_parser.add_argument("--output", type=Path, default=None)
    report_parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    report_parser.add_argument(
        "--format",
        choices=FORMAT_CHOICES,
        default=None,
        help="optional; when set, report only the selected fixed/random sample",
    )
    report_parser.add_argument(
        "--benchmark",
        action="append",
        choices=(*BENCHMARKS, REVISIT),
        help="limit to selected benchmark(s); default: all rows in the answers file",
    )
    report_parser.add_argument("--random", action="store_true")
    report_parser.add_argument("--seed", type=int, default=42)
    report_parser.set_defaults(func=report)
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
