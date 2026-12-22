"""Run the fixed general suite with one shared API concurrency limit."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

from bench.constants import GENERAL_BENCHMARKS
from bench.env import default_env_path
from bench.io import recover_jsonl
from bench.scoring import summarize

from .chunking import TURN_CHUNK_CONFIG
from .index_bench import _question_rows
from .index_registry import IndexRegistry
from .modes import MEMORY, RETRIEVAL_POLICY, benchmark_mode, het_mode
from .workspace import repository_root

REPO = repository_root()
DATA = REPO / "bench" / "data"
ORDER = (
    "hotpotqa-shared",
    "locomo-refined",
    "ama",
    "memora",
    "beam",
    "clbench-life",
    "clbench",
    "longmemeval",
)


def rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path: Path, values: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


def frozen_inputs(target):
    manifest = json.loads((REPO / "bench/rebuild/general-suite-index.json").read_text())
    full = {d["benchmark"]: d["full_question_ids"] for d in manifest["datasets"]}
    if set(full) != set(GENERAL_BENCHMARKS) or set(ORDER) != set(full):
        raise ValueError("unexpected suite membership")
    fixed = DATA / "fixed.json"
    if not fixed.exists():
        subset = {d["benchmark"]: d["subset_question_ids"] for d in manifest["datasets"]}
        with fixed.open("x") as stream:
            json.dump(dict(seed=manifest["selection_seed"], full=full, subset=subset), stream)
    if json.loads(fixed.read_text())["full"] != full:
        raise ValueError("local fixed.json differs from frozen selection")
    questions = []
    for name in GENERAL_BENCHMARKS:
        lookup = {r["idx"]: r for r in _question_rows(DATA, [name])}
        group = [lookup[idx] for idx in full[name]]
        if len(group) != 300 or len({r["id"] for r in group}) != 300:
            raise ValueError(f"expected 300 unique questions: {name}")
        questions.extend(group)
        path = target / "inputs" / f"{name}.jsonl"
        if path.exists() and rows(path) != group:
            raise ValueError(f"changed input: {name}")
        write_rows(path, group)
    write_rows(target / "questions.full.jsonl", questions)
    return questions


def finalize_workspace(target, workspace, questions, benchmarks=ORDER):
    """Publish the frozen questions and a suite-wide catalog after all builds."""
    questions = [q for q in questions if q["benchmark"] in benchmarks]
    with IndexRegistry(workspace / "registry.sqlite3") as registry:
        records = [registry.get_by_key(key) for key in sorted({q["corpus_id"] for q in questions})]
    parts = [json.loads((target / f"index-{name}.json").read_text()) for name in benchmarks]
    if any(
        r is None or r.status != "ready" or r.embedding_model != parts[0]["embedding_model"]
        for r in records
    ):
        raise ValueError("missing or inconsistent dense indexes")
    summary = dict(
        parts[0],
        benchmarks=list(benchmarks),
        mode_by_benchmark={name: benchmark_mode(name) for name in benchmarks},
        chunking_by_benchmark={name: part["chunking"] for name, part in zip(benchmarks, parts)},
        episodes=len(records),
        parent_docs=sum(r.n_parent_docs for r in records),
        chunks=sum(r.n_chunks for r in records),
        reused=sum(part["reused"] for part in parts),
        questions=len(questions),
        status={"ready": len(records)},
    )
    write_rows(workspace / "questions.jsonl", questions)
    tmp = workspace / ".summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(workspace / "summary.json")


def run(target: Path, workspace: Path, *, chunk_target=1024, env_file=None, prepare_only=False):
    target, workspace = target.resolve(), workspace.resolve()
    env_file = (
        env_file or (REPO / ".env" if (REPO / ".env").exists() else default_env_path(REPO))
    ).resolve()
    questions = frozen_inputs(target)
    if prepare_only:
        print(f"Prepared {len(questions)} questions in {target}")
        return
    if not env_file.is_file():
        raise FileNotFoundError(env_file)
    with (target / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        condition = dict(
            workspace=str(workspace), chunk_target=chunk_target, policy=RETRIEVAL_POLICY
        )
        manifest = target / "condition.json"
        if manifest.exists() and json.loads(manifest.read_text()) != condition:
            raise ValueError("configuration changed, use a new output directory")
        manifest.write_text(json.dumps(condition, indent=2) + "\n")
        _run_suite(target, workspace, questions, chunk_target, env_file)


def _run_suite(target, workspace, questions, chunk_target, env_file):
    gate = target / "gate"
    gate.mkdir(exist_ok=True)
    settings = {"max_inflight": 40, "min_interval_s": 0.55}
    config = gate / "config.json"
    if not config.exists():
        config.write_text(json.dumps(settings))
    if json.loads(config.read_text()).get("max_inflight") != 40:
        raise ValueError("unexpected gate settings")
    env = dict(
        os.environ,
        REVISIT_API_GATE=str(gate),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )

    def invoke(tag, module, *args):
        print(time.strftime("%F %T"), tag, flush=True)
        with (target / f"{tag}.log").open("a") as log:
            return subprocess.call(
                [sys.executable, "-m", module, *args],
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    def index_for(name):
        if benchmark_mode(name) == MEMORY:
            return workspace, TURN_CHUNK_CONFIG.target_tokens
        if chunk_target == 512:
            return workspace.with_name(workspace.name + "-512"), 512
        return workspace, 1024

    def answer(name):
        directory, size = index_for(name)
        mode = benchmark_mode(name)
        registry = directory / "registry.sqlite3"
        dest = target / "runs" / name
        source = target / "inputs" / f"{name}.jsonl"
        expected = {row["id"] for row in rows(source)}
        # The per-run lock also allows a coordinator restart while a worker lives.
        dest.mkdir(exist_ok=True, parents=True)
        for attempt in range(9):
            with (dest / ".run.lock").open("a") as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                predictions, _ = recover_jsonl(dest / "predictions.jsonl")
            if len(predictions) == 300:
                if {r["id"] for r in predictions} != expected or any(
                    not r["prediction"]
                    or r["finish_reason"] not in {"terminate", "provider_refusal"}
                    or r["budget_used"] > 30
                    or r["reasoning_effort"] != "low"
                    or r.get("mode") != mode
                    or r["het_mode"] != het_mode(mode)
                    or r["corpus_chunking"]["target_tokens"] != size
                    for r in predictions
                ):
                    raise ValueError(f"invalid predictions: {name}")
                return predictions
            if attempt == 8:
                break
            if attempt:
                time.sleep(min(120, 10 * attempt))
            invoke(
                f"run-{name}",
                "memseeker.src.run",
                "--input",
                source,
                "--out_dir",
                dest,
                "--chunk-target",
                str(size),
                "--index-registry",
                registry,
                "--env",
                env_file,
                "--het-retrieval",
                "--mode",
                mode,
                "--speculative-retrieval",
                "--max-iter",
                "30",
                "--reasoning-effort",
                "low",
                "--parallel",
                "40",
                "--resume",
            )
        raise RuntimeError(f"answer retries exhausted: {name}")

    scores = target / "scores.jsonl"

    def evaluate(answers, name=None):
        tag = f"judge-{name}" if name else "judge"
        summary = target / (f"{tag}.json" if name else "summary.json")
        selection = ("--benchmark", name) if name else ()
        return invoke(
            tag,
            "bench",
            "evaluate",
            "--format",
            "full",
            "--answers",
            answers,
            "--output",
            scores,
            "--summary",
            summary,
            "--judge-env",
            env_file,
            "--reasoning-effort",
            "low",
            "--parallel",
            "40",
            "--resume",
            *selection,
        )

    with ThreadPoolExecutor(max_workers=len(ORDER)) as pool:
        jobs = {}
        for name in ORDER:
            directory, size = index_for(name)
            source = target / "inputs" / f"{name}.jsonl"
            for attempt in range(4):
                rc = invoke(
                    f"index-{name}",
                    "memseeker.src.index_bench",
                    "--workspace",
                    directory,
                    "--env",
                    env_file,
                    "--benchmark",
                    name,
                    "--input",
                    source,
                    "--parallel",
                    "6",
                    "--chunk-target",
                    str(size),
                    "--embedding-batch-size",
                    "64",
                    "--summary-output",
                    target / f"index-{name}.json",
                    "--questions-output",
                    target / f"all-{name}.jsonl",
                )
                if rc == 0:
                    status = json.loads((target / f"index-{name}.json").read_text())
                    if status["episodes"] != len({q["corpus_id"] for q in rows(source)}):
                        raise ValueError(f"incomplete index: {name}")
                    jobs[name] = pool.submit(answer, name)
                    break
                time.sleep(60)
        if set(jobs) != set(ORDER):
            raise RuntimeError(f"index failed for {set(ORDER) - jobs.keys()}")
        for directory in {index_for(n)[0] for n in ORDER}:
            group = [n for n in ORDER if index_for(n)[0] == directory]
            if directory != workspace or chunk_target == 1024:
                finalize_workspace(target, directory, questions, group)
        # Score finished benchmarks while longer corpora continue. Only one
        # evaluator appends at a time and all calls use the same admission gate.
        predictions = {}
        names = {future: name for name, future in jobs.items()}
        for job in as_completed(names):
            name = names[job]
            predictions.update({r["id"]: r for r in job.result()})
            if any(not future.done() for future in names):
                evaluate(target / "runs" / name / "predictions.jsonl", name)

    answers = target / "predictions.jsonl"
    write_rows(answers, [predictions[q["id"]] for q in questions])
    for attempt in range(5):
        rc = evaluate(answers)
        checkpoint, _ = recover_jsonl(scores)
        latest = {(r["benchmark"], r["idx"]): r for r in checkpoint}
        if rc == 0 and len(latest) == 2400 and all(not r.get("error") for r in latest.values()):
            ordered = [latest[q["benchmark"], q["idx"]] for q in questions]
            if any(
                score["prediction"] != predictions[q["id"]]["prediction"]
                for score, q in zip(ordered, questions)
            ):
                raise ValueError("score checkpoint does not match answers")
            write_rows(target / "scores.full.jsonl", ordered)
            print("complete", summarize(ordered)["reported_macro_score"], flush=True)
            return
        time.sleep(60)
    raise RuntimeError("incomplete judge results")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "cache/general-suite")
    parser.add_argument("--workspace", type=Path, default=REPO / "cache/index")
    parser.add_argument("--env", type=Path)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Check and export the fixed questions without API calls",
    )
    parser.add_argument(
        "--chunk-target",
        type=int,
        choices=(512, 1024),
        default=1024,
        help="Knowledge token target. The 512 index uses a separate workspace suffix.",
    )
    args = parser.parse_args(argv)
    run(
        args.out,
        args.workspace,
        chunk_target=args.chunk_target,
        env_file=args.env,
        prepare_only=args.prepare_only,
    )


if __name__ == "__main__":
    main()
