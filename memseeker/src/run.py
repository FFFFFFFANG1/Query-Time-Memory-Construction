#!/usr/bin/env python3
"""Batch runner for MemSeeker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any

from .workspace import resolve_workspace_dir
from .agent import AgentConfig, MemSeekerAgent
from .bm25 import count_tokens
from .parse import parse_native_tool_calls, validate_phase_actions
from .het_update import make_store
from .tools import TOOL_RESULT_CHARS
from .modes import KNOWLEDGE, MEMORY, RETRIEVAL_POLICY, benchmark_mode, het_mode
from .turns import turn_position
from .chunking import TURN_CHUNK_CONFIG
from .embedding import normalize_base_urls
from .index_adapter import BenchmarkIndexAdapter
from .io import load_dotenv, load_jsonl
from .llm import backup_from_dotenv

from bench.env import default_env_path, first_nonempty
from bench.metrics import collect_run_metrics, format_run_metrics_table
from bench.io import iter_jsonl, recover_jsonl, write_jsonl_row


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row.get(key) or 0) for row in rows) / max(1, len(rows))


def _safe_name(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "sample")).strip("._")
    return cleaned or "sample"


def _validate_causal_prefix(examples: list[dict[str, Any]], seen: set[str]) -> None:
    missing = set()
    for row in examples:
        key = row.get("_corpus_key") or str(row.get("corpus_id") or row.get("episode_id"))
        if str(row["id"]) not in seen:
            missing.add(key)
        elif key in missing:
            raise ValueError(f"non-prefix revisit checkpoint in corpus {key}")


# The provider can alternate these fixed messages between retries.
_PROVIDER_REFUSALS = frozenset({
    "抱歉，我无法回答这个问题。",
    "抱歉，您的问题我无法识别。",
    "你好，我无法给到相关内容。",
    "你好，这个问题我无法回答，很遗憾不能帮助你。",
    "抱歉，这个问题未找到相关结果。",
    "抱歉，没有找到相关的结果。",
})


def _provider_refusal(row: dict[str, Any]) -> str | None:
    """Recognize a repeated, zero-usage refusal from the configured endpoint."""
    if row.get("finish_reason") != "tool_retry_exhausted":
        return None
    turns = [s for s in row.get("steps", []) if s["type"] == "llm"]
    if len(turns) < 2:
        return None
    last = turns[-1]
    text = str(last.get("content") or "").strip()
    if all(
        s["iteration"] == last["iteration"] and not s.get("tool_calls")
        and s.get("usage", {}).get("total_tokens") == 0
        and str(s.get("content") or "").strip() in _PROVIDER_REFUSALS
        for s in turns[-2:]
    ):
        return text
    return None


def _resume_answer(agent: MemSeekerAgent, row: dict[str, Any]) -> dict[str, Any]:
    """Spend one outer retry on the pending answer, preserving prior usage."""
    started = time.time()
    steps = row["steps"]
    checkpoint = steps[-1].pop("answer_retry")
    messages = checkpoint["messages"]
    iteration = row["budget_used"] + 1
    phase = dict(phase="summary", iteration=iteration)
    try:
        try:
            turn = agent._generate(messages, phase="summary", tool_names=("answer",))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            steps.append(dict(type="api_error", **phase, error=error, answer_retry=checkpoint))
            row.update(finish_reason="api_error", error=error)
            return row
        context = count_tokens("\n\n".join(m["content"] for m in messages), agent.config.tokenizer)
        steps.append(dict(type="llm", **phase, messages=messages,
                          estimated_context_tokens=context, **turn.to_dict()))
        row["n_llm_calls"] += 1
        row["n_turns"] += 1
        row["llm_time_s"] += turn.latency_s
        row["context_tokens_sent"] += context
        row["context_tokens_max"] = max(row["context_tokens_max"], context)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            row[field] += getattr(turn, field)
        actions = parse_native_tool_calls(content=turn.content, tool_calls=turn.tool_calls)
        issue = validate_phase_actions(actions, phase="summary")
        action = actions[0]
        answer = str(action.arguments.get("answer") or "").strip()
        if issue or action.name != "answer" or not answer:
            error = issue or "answer-only phase requires a nonempty answer"
            steps.append(dict(type="error_feedback", **phase, error=error, answer_retry=checkpoint))
            row.update(finish_reason="tool_retry_exhausted", error=error)
            return row
        trigger = checkpoint["trigger"]
        payload = dict(ok=True, answer=answer, forced=bool(trigger))
        if trigger:
            payload["trigger"] = trigger
        steps.append(dict(type="summary_commit", **phase, name="answer",
                          arguments=action.arguments, payload=payload, l2_appended=0))
        row.update(finish_reason="terminate", error=None, prediction=answer,
                   natural_prediction=answer, budget_used=iteration, n_loops=iteration,
                   natural_budget_used=iteration, total_budget_used=iteration)
        return row
    finally:
        row["total_time_s"] += time.time() - started


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run MemSeeker")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=None)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--llm-timeout", type=float, default=300.0)
    parser.add_argument("--enable-backup", action="store_true")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--mode", choices=("auto", KNOWLEDGE, MEMORY), default="auto",
        help="By default select the method per benchmark or custom corpus.",
    )
    selection.add_argument("--het-mode", choices=("static", "temporal"), help=argparse.SUPPRESS)
    parser.add_argument("--max_budget", "--max-iter", type=int, default=15)
    parser.add_argument("--max_known", type=int, default=20)
    parser.add_argument("--max_gap", type=int, default=20)
    parser.add_argument("--max_hypotheses", type=int, default=20)
    parser.add_argument("--max_item_chars", type=int, default=500)
    parser.add_argument("--l1_capacity", type=int, default=10)
    parser.add_argument("--history_request_tokens", type=int, default=100)
    # Accept retired flags from archived benchmark launchers.
    parser.add_argument("--max_search_result_tokens", "--search_max_tokens", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip_adversarial", action="store_true")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--scheduling-profile", type=Path, default=None,
                        help="prior predictions used only to start slow independent episodes first")
    parser.add_argument("--corpus_dir", type=Path, default=None)
    parser.add_argument(
        "--index-registry",
        type=Path,
        default=None,
        help="read-only prebuilt benchmark registry (runtime never rebuilds indexes)",
    )
    parser.add_argument(
        "--workspace",
        "--workspace_dir",
        type=Path,
        default=None,
        help="MemSeeker agent workspace (default: <repo>/cache)",
    )
    parser.add_argument("--bm25_topk", type=int, default=10)
    parser.add_argument(
        "--search-mode",
        "--search_mode",
        choices=["bm25", "embedding", "rrf"],
        default="rrf",
    )
    parser.add_argument(
        "--embedding-base-urls", "--embedding_base_urls", default=None,
    )
    parser.add_argument("--embedding-model", "--embedding_model", default=None)
    parser.add_argument("--embedding-api-key", "--embedding_api_key", default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--embedding-timeout", type=float, default=60.0)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--search_max_turns", type=int, default=20)
    parser.add_argument(
        "--max_parallel_retrievals",
        "--max_parallel_searches",
        dest="max_parallel_retrievals",
        type=int,
        default=4,
    )
    parser.add_argument("--bash-timeout-s", type=float, default=20.0)
    parser.add_argument("--max-script-chars", type=int, default=16_000)
    parser.add_argument("--max-tool-retries", type=int, default=2)
    parser.add_argument(
        "--speculative-retrieval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "pre-run a top-8 query search so iteration 1 starts in " "summary/answer"
        ),
    )
    parser.add_argument(
        "--het-retrieval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "add causally prior Hierarchical Evidence Tree claim peaks to "
            "speculative retrieval and commit each completed trajectory"
        ),
    )
    parser.add_argument(
        "--het-root",
        type=Path,
        default=None,
        help=(
            "persistent HET store (default with --het-retrieval: "
            "<out_dir>/hierarchical-evidence-tree)"
        ),
    )
    parser.add_argument("--het-topk", type=int, default=8)
    parser.add_argument(
        "--chunk-target", type=int, choices=(512, 1024), default=1024,
        help="Knowledge target. Memory turns always use 512.",
    )
    args = parser.parse_args(argv)
    if args.max_budget < 2:
        parser.error("a search and summary require --max-iter >= 2")
    if args.het_mode == "temporal" and not args.het_retrieval:
        parser.error("--het-mode temporal requires --het-retrieval")

    repo = Path(__file__).resolve().parents[2]
    dotenv = load_dotenv(args.env or default_env_path(repo))
    base_url = first_nonempty(
        args.base_url,
        dotenv.get("MEM_LLM_BASE"),
        dotenv.get("LLM_BASE_URL"),
        dotenv.get("API_BASE"),
        os.environ.get("MEM_LLM_BASE"),
        os.environ.get("LLM_BASE_URL"),
        "http://127.0.0.1:10730/v1",
    )
    api_key = first_nonempty(
        args.api_key,
        dotenv.get("MEM_API_KEY"),
        dotenv.get("LLM_API_KEY"),
        dotenv.get("API_KEY"),
        os.environ.get("MEM_API_KEY"),
        os.environ.get("LLM_API_KEY"),
        "EMPTY",
    )
    model = first_nonempty(
        args.model,
        dotenv.get("MEM_AGENT_LLM"),
        dotenv.get("LLM_MODEL"),
        dotenv.get("LLM_MODEL_ENDPOINT"),
        os.environ.get("MEM_AGENT_LLM"),
        os.environ.get("LLM_MODEL"),
        "deepseek-v4-flash",
    )
    backup_model = backup_base = backup_key = None
    if args.enable_backup:
        backup_model, backup_base, backup_key = backup_from_dotenv(dotenv)

    embedding_base_urls = normalize_base_urls(
        first_nonempty(
            args.embedding_base_urls,
            dotenv.get("EMBEDDING_BASE"),
            dotenv.get("EMBEDDING_BASE_URLS"),
            dotenv.get("EMBEDDING_BASE_URL"),
            dotenv.get("API_BASE"),
            os.environ.get("EMBEDDING_BASE"),
            os.environ.get("EMBEDDING_BASE_URLS"),
            os.environ.get("EMBEDDING_BASE_URL"),
            "http://127.0.0.1:18080/v1",
        )
    )
    embedding_model = (
        args.embedding_model
        or dotenv.get("EMBEDDING_MODEL")
        or dotenv.get("EMBEDDING_MODEL_ENDPOINT")
        or os.environ.get("EMBEDDING_MODEL")
        or "bge-m3"
    )
    embedding_api_key = (
        args.embedding_api_key
        or dotenv.get("EMBEDDING_API_KEY")
        or dotenv.get("API_KEY")
        or os.environ.get("EMBEDDING_API_KEY")
        or "EMPTY"
    )
    inferred_registry = args.index_registry
    if inferred_registry is None and (args.input.parent / "registry.sqlite3").is_file():
        inferred_registry = args.input.parent / "registry.sqlite3"
    index_adapter = (
        BenchmarkIndexAdapter(inferred_registry, chunk_target=args.chunk_target)
        if inferred_registry is not None
        else None
    )
    configured_workspace = (
        args.workspace
        or dotenv.get("MEMSEEKER_WORKSPACE")
        or os.environ.get("MEMSEEKER_WORKSPACE")
    )
    if index_adapter is not None and configured_workspace is not None:
        if (
            Path(configured_workspace).expanduser().resolve()
            != index_adapter.workspace_dir
        ):
            raise ValueError(
                "--workspace must equal the directory containing --index-registry"
            )
    workspace_dir = (
        Path(
            index_adapter.workspace_dir
            if index_adapter is not None
            else resolve_workspace_dir(configured_workspace)
        )
        .expanduser()
        .resolve()
    )
    workspace_dir.mkdir(parents=True, exist_ok=True)

    examples = []
    for trajectory_order, item in enumerate(load_jsonl(args.input)):
        example = dict(item)
        example["_trajectory_order"] = trajectory_order
        examples.append(example)
    examples = examples[max(0, int(args.offset)) :]
    if args.skip_adversarial:
        examples = [item for item in examples if item.get("category") != 5]
    if args.limit is not None:
        examples = examples[: max(0, int(args.limit))]

    controlled = any(row.get("controlled_revisit") for row in examples)
    all_examples = list(examples)
    if args.het_mode:
        args.mode = MEMORY if args.het_mode == "temporal" else KNOWLEDGE
    corpus_modes = {}
    for row in all_examples:
        name = row.get("source_benchmark") or row.get("benchmark")
        directory = args.corpus_dir or row.get("corpus_dir")
        key = str(row.get("corpus_id") or row.get("sample_id") or directory or row.get("id"))
        row["_corpus_key"] = key
        mode = args.mode
        if mode == "auto":
            if name:
                mode = benchmark_mode(name)
            elif key in corpus_modes:
                mode = corpus_modes[key]
            elif index_adapter is not None and not directory:
                record = index_adapter.registry.get_by_key(key)
                mode = benchmark_mode(record.benchmark if record else None)
            else:
                source = Path(directory or args.input.parent / "corpora" / key) / "corpus.jsonl"
                first = next(iter_jsonl(source), {}) if source.is_file() else {}
                mode = MEMORY if "messages" in first or turn_position(first.get("id")) else KNOWLEDGE
        if corpus_modes.setdefault(key, mode) != mode:
            raise ValueError(f"conflicting modes for corpus {key}")
        row["_mode"] = mode
    modes = set(corpus_modes.values())
    run_mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    run_het = het_mode(run_mode) if len(modes) == 1 else "mixed"
    if not args.het_retrieval:
        run_het = "static"
    if run_mode == MEMORY:
        args.chunk_target = TURN_CHUNK_CONFIG.target_tokens
    durable = controlled or args.het_retrieval

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if durable:
        import fcntl

        run_lock = (args.out_dir / ".run.lock").open("a")
        try:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another process owns this revisit out_dir") from exc
    log_dir = args.out_dir / "logs"
    memory_root = log_dir / "memory"
    scratch_root = log_dir / "scratch"
    log_dir.mkdir(parents=True, exist_ok=True)
    memory_root.mkdir(parents=True, exist_ok=True)
    scratch_root.mkdir(parents=True, exist_ok=True)
    predictions_path = args.out_dir / "predictions.jsonl"
    trajectories_path = log_dir / "trajectories.jsonl"
    failures_path = log_dir / "failures.jsonl"
    journal_path = log_dir / "commit-journal.jsonl"

    het_root = (
        Path(args.het_root or (args.out_dir / "hierarchical-evidence-tree"))
        .expanduser()
        .resolve()
    )
    if durable:
        manifest_path = args.out_dir / "run-manifest.json"
        manifest = {
            "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "model": model,
            "base_url": base_url,
            "het_retrieval": args.het_retrieval,
            "het_root": str(het_root),
            "search_mode": args.search_mode,
            "embedding_model": embedding_model,
            "max_budget": args.max_budget,
            "reasoning_effort": args.reasoning_effort,
            "mode": run_mode,
            "het_mode": run_het,
            "corpus_modes": corpus_modes,
            "tool_result_chars": TOOL_RESULT_CHARS,
            "speculative_retrieval": args.speculative_retrieval,
            "retrieval_policy": RETRIEVAL_POLICY,
        }
        if args.chunk_target != 1024:
            manifest["chunk_target"] = args.chunk_target
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError(
                    "revisit run configuration/input changed; use a new out_dir"
                )
            if not args.resume and predictions_path.exists():
                raise ValueError(
                    "existing revisit run requires --resume or a new out_dir"
                )
        elif args.het_retrieval and het_root.exists() and any(het_root.iterdir()):
            raise ValueError("new revisit run requires an empty HET root")
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    seen: set[str] = set()
    write_mode = "w"
    if args.resume and (predictions_path.exists() or journal_path.exists()):
        previous, _ = recover_jsonl(predictions_path)
        saved_trajectories, _ = recover_jsonl(trajectories_path)
        journal, _ = recover_jsonl(journal_path)
        # The durable trajectory journal precedes HET commit and predictions.
        # Replay commits and recover rows interrupted between these operations.
        if durable:
            by_id = {str(row["id"]): row for row in previous}
            trajectory_ids = {str(row["id"]) for row in saved_trajectories}
            expected = {str(row["id"]): row for row in all_examples}
            for row in journal:
                ident = str(row["id"])
                if (
                    ident not in expected
                    or row["question"] != expected[ident]["question"]
                ):
                    raise ValueError(
                        "trajectory checkpoint does not match revisit input"
                    )
                if (
                    args.het_retrieval
                    and row.get("finish_reason") == "terminate"
                    and row.get("prediction")
                ):
                    row["het_commit"] = make_store(
                        het_root, str(row["corpus_id"]), het_mode(expected[ident]["_mode"])
                    ).upsert_trajectory(
                        row, trajectory_order=int(row["trajectory_order"])
                    )
                if ident not in trajectory_ids:
                    with trajectories_path.open("a", encoding="utf-8") as stream:
                        write_jsonl_row(stream, row)
                    trajectory_ids.add(ident)
                if ident not in by_id:
                    recovered = {k: v for k, v in row.items() if k != "steps"}
                    with predictions_path.open("a", encoding="utf-8") as stream:
                        write_jsonl_row(stream, recovered)
                    by_id[ident] = recovered
            previous = list(by_id.values())
        seen = {str(row.get("id")) for row in previous if row.get("id") is not None}
        if durable:
            _validate_causal_prefix(all_examples, seen)
        examples = [row for row in examples if str(row.get("id")) not in seen]
        write_mode = "a"
    if not examples:
        if index_adapter is not None:
            index_adapter.close()
        print("nothing to run", flush=True)
        if durable:
            run_lock.close()
        return

    het_root = (
        Path(args.het_root or (args.out_dir / "hierarchical-evidence-tree"))
        .expanduser()
        .resolve()
    )
    config = AgentConfig(
        max_budget=max(1, int(args.max_budget)),
        max_known=max(0, int(args.max_known)),
        max_gap=max(0, int(args.max_gap)),
        max_hypotheses=max(0, int(args.max_hypotheses)),
        max_item_chars=max(1, int(args.max_item_chars)),
        l1_capacity=max(0, min(10, int(args.l1_capacity))),
        history_request_tokens=max(1, int(args.history_request_tokens)),
        reasoning_effort=args.reasoning_effort,
        mode=run_mode if len(modes) == 1 else None,
        max_new_tokens=max(1, int(args.max_new_tokens)),
        temperature=float(args.temperature),
        model=model,
        base_url=base_url,
        api_key=api_key,
        llm_timeout=max(1.0, args.llm_timeout),
        api_gate_dir=os.environ.get("REVISIT_API_GATE") or (str(args.input.parent / "api-gate") if controlled else None),
        backup_model=backup_model,
        backup_base_url=backup_base,
        backup_api_key=backup_key,
        search_max_turns=max(1, int(args.search_max_turns)),
        bm25_topk=max(1, int(args.bm25_topk)),
        search_mode=args.search_mode,
        embedding_base_urls=embedding_base_urls,
        embedding_model=embedding_model,
        embedding_api_key=embedding_api_key,
        embedding_batch_size=max(1, int(args.embedding_batch_size)),
        embedding_timeout=max(1.0, float(args.embedding_timeout)),
        rrf_k=max(1, int(args.rrf_k)),
        max_parallel_retrievals=max(1, min(4, int(args.max_parallel_retrievals))),
        bash_timeout_s=max(0.1, float(args.bash_timeout_s)),
        max_script_chars=max(1, int(args.max_script_chars)),
        max_tool_retries=max(0, int(args.max_tool_retries)),
        speculative_retrieval=bool(args.speculative_retrieval),
        speculative_topk=8,
        chunk_target=args.chunk_target,
        het_retrieval=bool(args.het_retrieval),
        het_topk=max(0, int(args.het_topk)),
        het_root=het_root,
        workspace_dir=workspace_dir,
    )
    chunk_config = config.resolved_chunk_config()
    parallel = max(1, int(args.parallel))
    if config.het_retrieval and not config.speculative_retrieval:
        raise ValueError("--het-retrieval requires --speculative-retrieval")
    print(
        f"agent=memseeker model={model} max_budget={config.max_budget} "
        f"parallel={parallel} tools=write_file/search/bash/answer "
        f"l1={config.l1_capacity} tool_chars={TOOL_RESULT_CHARS} effort={config.reasoning_effort} mode={run_mode} het_mode={run_het} "
        f"tool_parallel={config.resolved_max_parallel_retrievals()} "
        f"search_mode={config.search_mode} embedding_model={config.embedding_model} "
        f"workspace={workspace_dir} "
        f"index_registry={index_adapter.registry_path if index_adapter else 'off'} "
        f"speculative_retrieval={'on' if config.speculative_retrieval else 'off'} "
        f"het_retrieval={'on' if config.het_retrieval else 'off'} "
        f"het_root={het_root if config.het_retrieval else 'off'} "
        f"chunks={chunk_config.target_tokens}/{chunk_config.min_tokens}/"
        f"{chunk_config.max_tokens}/{chunk_config.overlap_tokens} "
        f"backup={'on:' + backup_model if backup_model else 'off'}",
        flush=True,
    )

    thread_local = threading.local()
    write_lock = threading.Lock()
    previous_wall_time = 0.0
    previous_summary = args.out_dir / "summary.json"
    if args.resume and previous_summary.is_file():
        previous_wall_time = float(json.loads(previous_summary.read_text()).get("wall_time_s") or 0.0)
    started = time.time()

    def get_agent(mode: str) -> MemSeekerAgent:
        if not hasattr(thread_local, "agents"):
            thread_local.agents = {}
        if mode not in thread_local.agents:
            thread_local.agents[mode] = MemSeekerAgent(replace(config, mode=mode))
        return thread_local.agents[mode]

    def run_one(example: dict[str, Any]) -> dict[str, Any]:
        corpus_id = example.get("corpus_id") or example.get("sample_id")
        corpus_dir = args.corpus_dir or example.get("corpus_dir")
        require_cached_index = False
        if not corpus_dir and index_adapter is not None:
            record = index_adapter.resolve_example(
                example, embedding_model=embedding_model,
            )
            corpus_dir = record.source_dir
            corpus_id = record.corpus_key
            require_cached_index = True
        if not corpus_dir:
            corpus_dir = Path(args.input).parent / "corpora" / str(corpus_id)
        corpus_id = corpus_id or str(Path(corpus_dir).expanduser().resolve())
        sample_name = _safe_name(
            example.get("id") or example.get("sample_id") or corpus_id
        )
        # Isolate the alternative transport from the shared thread-local agent.
        stream_response = example.get("id") in timed_out
        mode = example["_mode"]
        if stream_response:
            agent = MemSeekerAgent(replace(config, mode=mode))
            agent.llm.stream_response = True
        else:
            agent = get_agent(mode)
        pending_answer = pending_answers.get(example.get("id"))
        if pending_answer is not None:
            pending_answer["stream_response"] = stream_response
            return _resume_answer(agent, pending_answer)
        result = agent.run(
            str(example.get("question") or ""),
            corpus_dir,
            system_prompt=str(example.get("system_prompt") or ""),
            memory_dir=memory_root / sample_name,
            scratch_dir=scratch_root / sample_name,
            require_cached_index=require_cached_index,
            corpus_id=str(corpus_id),
            trajectory_order=int(example.get("_trajectory_order") or 0),
        )
        return {
            "id": example.get("id"),
            "idx": example.get("idx"),
            "benchmark": example.get("benchmark"),
            "episode_id": example.get("episode_id"),
            "question": example.get("question"),
            "system_prompt": example.get("system_prompt") or "",
            "sample_id": example.get("sample_id"),
            "corpus_id": corpus_id,
            "trajectory_order": int(example.get("_trajectory_order") or 0),
            "gold_answers": example.get("golden_answers")
            or example.get("gold_answers")
            or [],
            "category": example.get("category"),
            **(
                {
                    key: example[key]
                    for key in (
                        "controlled_revisit",
                        "query_order",
                        "episode_query_order",
                        "source_benchmark",
                        "source_episode_id",
                        "cell_id",
                    )
                }
                if example.get("controlled_revisit")
                else {}
            ),
            **result.to_dict(),
            "reasoning_effort": config.reasoning_effort,
            "mode": mode,
            "het_mode": het_mode(mode) if args.het_retrieval else "static",
            "stream_response": stream_response,
            "n_loops": result.budget_used,
            "max_loops": result.max_budget,
        }

    timed_out = set()
    refusals = {}
    pending_answers = {}
    if args.resume and args.het_retrieval and failures_path.exists():
        pending = {item["id"] for item in examples}
        for failed in iter_jsonl(failures_path):
            if failed["id"] not in pending:
                continue
            if failed.get("finish_reason") == "api_error" and str(
                failed.get("error")
            ).startswith("APITimeoutError:"):
                timed_out.add(failed["id"])
            if _provider_refusal(failed):
                refusals[failed["id"]] = failed
            elif failed.get("steps") and failed["steps"][-1].get("answer_retry"):
                pending_answers[failed["id"]] = failed

    completed = 0
    with predictions_path.open(
        write_mode, encoding="utf-8"
    ) as predictions, trajectories_path.open(
        write_mode, encoding="utf-8"
    ) as trajectories, failures_path.open(
        write_mode, encoding="utf-8"
    ) as failures, journal_path.open(
        write_mode, encoding="utf-8"
    ) as journal_stream:

        def persist_infrastructure_failure(row: dict[str, Any]) -> None:
            with write_lock:
                failures.write(json.dumps(row, ensure_ascii=False) + "\n")
                failures.flush()
                print(
                    f"[infrastructure-failure] id={row.get('id')} "
                    f"finish={row.get('finish_reason')} error={row.get('error')}",
                    flush=True,
                )

        def persist_row(row: dict[str, Any]) -> None:
            nonlocal completed
            if durable:
                with write_lock:
                    write_jsonl_row(journal_stream, row)
            if config.het_retrieval:
                if row.get("finish_reason") == "terminate" and row.get("prediction"):
                    row["het_commit"] = make_store(
                        het_root, str(row.get("corpus_id") or ""), row["het_mode"],
                    ).upsert_trajectory(
                        row, trajectory_order=int(row.get("trajectory_order") or 0),
                    )
                else:
                    row["het_commit"] = {
                        "skipped": True,
                        "reason": "trajectory did not produce a completed answer",
                    }
            trajectory = dict(row)
            prediction_row = dict(row)
            prediction_row.pop("steps", None)
            with write_lock:
                write_jsonl_row(trajectories, trajectory)
                write_jsonl_row(predictions, prediction_row)
                completed += 1
                rate = completed / max(0.001, time.time() - started)
                print(
                    f"[{completed}/{len(examples)}] {rate:.3f} ex/s "
                    f"last={row.get('id')} finish={row.get('finish_reason')}",
                    flush=True,
                )

        if config.het_retrieval or controlled:
            # HET state is corpus-local. Queries sharing a corpus remain in
            # input order; independent corpora can safely run concurrently.
            sequences: dict[str, list[dict[str, Any]]] = {}
            for example in examples:
                sequences.setdefault(example["_corpus_key"], []).append(example)

            def run_sequence(sequence: list[dict[str, Any]]) -> None:
                for example in sequence:
                    row = refusals.get(example.get("id")) or run_one(example)
                    refusal = _provider_refusal(row)
                    if refusal:
                        # Keep the actual refusal for scoring but never update HET from it.
                        row.update(prediction=refusal, finish_reason="provider_refusal")
                    if row.get("finish_reason") == "api_error" or (
                        args.het_retrieval and not row.get("prediction")
                    ):
                        # Keep outages out of predictions and stop this corpus:
                        # no later claim may cross a missing trajectory.
                        persist_infrastructure_failure(row)
                        break
                    persist_row(row)

            if sequences:
                with ThreadPoolExecutor(
                    max_workers=min(parallel, len(sequences))
                ) as pool:
                    costs = {}
                    scheduling_profile = args.scheduling_profile
                    if controlled and scheduling_profile is None and all_examples[0].get("query_order") != "primary":
                        candidate = args.out_dir.parent.parent / "primary" / args.out_dir.name / "predictions.jsonl"
                        if candidate.is_file():
                            scheduling_profile = candidate
                    if scheduling_profile:
                        for row in load_jsonl(scheduling_profile):
                            key = row.get("_corpus_key") or str(row.get("corpus_id") or row.get("episode_id"))
                            costs[key] = costs.get(key, 0.0) + float(row.get("total_time_s") or 0)
                    def scheduling_cost(sequence):
                        key = str(sequence[0].get("corpus_id") or sequence[0].get("episode_id"))
                        return costs.get(key, float(len(sequence)))
                    ordered_sequences = sorted(sequences.values(), key=scheduling_cost, reverse=True)
                    futures = [
                        pool.submit(run_sequence, sequence)
                        for sequence in ordered_sequences
                    ]
                    for future in as_completed(futures):
                        future.result()
        else:
            with ThreadPoolExecutor(max_workers=parallel) as pool:
                futures = {
                    pool.submit(run_one, example): example for example in examples
                }
                for future in as_completed(futures):
                    row = future.result()
                    if row.get("finish_reason") == "api_error":
                        persist_infrastructure_failure(row)
                    else:
                        persist_row(row)

    rows = load_jsonl(predictions_path)
    if index_adapter is not None:
        index_adapter.close()
    wall_time_s = previous_wall_time + time.time() - started
    run_metrics = collect_run_metrics(rows, wall_time_s=wall_time_s)
    policies = {}
    for row in rows:
        policy = row.get("corpus_chunking") or {}
        if "target_tokens" in policy:
            policies[row.get("benchmark") or row["corpus_id"]] = {
                k: policy[k] for k in ("target_tokens", "min_tokens", "max_tokens", "overlap_tokens", "turns")
                if k in policy
            }
    chunk_summary = next(iter(policies.values()), {})
    if any(other != chunk_summary for other in policies.values()):
        chunk_summary = {"by_benchmark": policies}
    summary = {
        **run_metrics,
        "n_total": len(rows),
        "wall_time_s": wall_time_s,
        "throughput_examples_s": len(rows) / max(0.001, wall_time_s),
        "agent": "memseeker",
        "model": model,
        "max_budget": config.max_budget,
        "tools": ["write_file", "search", "bash", "answer"],
        "memory": "l0_plus_citation_l1_plus_compact_l2",
        "l1_capacity": config.l1_capacity,
        "history_request_tokens": config.history_request_tokens,
        "tool_result_chars": TOOL_RESULT_CHARS,
        "reasoning_effort": config.reasoning_effort,
        "mode": run_mode,
        "het_mode": run_het,
        "tool_parallelism": config.resolved_max_parallel_retrievals(),
        "max_tool_retries": config.max_tool_retries,
        "speculative_retrieval": config.speculative_retrieval,
        "speculative_topk": config.speculative_topk,
        "het_retrieval": config.het_retrieval,
        "het_topk": config.het_topk,
        "het_root": str(het_root) if config.het_retrieval else None,
        "n_het_retrieval_used": sum(
            bool(row.get("het_retrieval_used")) for row in rows
        ),
        "mean_het_claims_returned": _mean(rows, "het_claims_returned"),
        "search_mode": config.search_mode,
        "embedding_model": config.embedding_model,
        "workspace_dir": str(workspace_dir),
        "index_registry": str(index_adapter.registry_path) if index_adapter else None,
        "corpus_chunking": {"enabled": True, **chunk_summary},
        "mean_bashes": _mean(rows, "n_bashes"),
        "mean_searches": _mean(rows, "n_searches"),
        "mean_file_edits": _mean(rows, "n_file_edits"),
        "mean_llm_time_s": _mean(rows, "llm_time_s"),
        "mean_completion_tokens": _mean(rows, "completion_tokens"),
        "mean_context_tokens_sent": _mean(rows, "context_tokens_sent"),
        "mean_speculative_retrieval_time_s": _mean(
            rows, "speculative_retrieval_time_s"
        ),
        "n_speculative_retrieval_used": sum(
            bool(row.get("speculative_retrieval_used")) for row in rows
        ),
        "max_context_tokens_observed": max(
            (int(row.get("context_tokens_max") or 0) for row in rows), default=0,
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(format_run_metrics_table(run_metrics), flush=True)
    if durable:
        run_lock.close()


if __name__ == "__main__":
    main()
