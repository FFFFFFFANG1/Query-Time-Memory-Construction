"""Resumable MemSeeker revisit A/B queue; raw indexes are always read-only."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv/bin/python"
BASE = "https://ark.cn-beijing.volces.com/api/coding/v3"
EMBEDDINGS = "http://127.0.0.1:18080/v1,http://127.0.0.1:18081/v1"


def count(path):
    if not path.exists():
        return 0
    with path.open() as stream:
        return sum(1 for line in stream if line.strip())


def running(directory):
    path = directory / ".run.lock"
    if not path.exists():
        return False
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def execute(command, logfile):
    logfile.parent.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps({"command": list(map(str, command)), "log": str(logfile)}),
        flush=True,
    )
    with logfile.open("a") as stream:
        result = subprocess.run(
            list(map(str, command)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}): {logfile}")


def system(order, mode, parallel):
    directory = ROOT / "experiment/revisit" / order / mode
    stream = ROOT / "cache/revisit" / f"{order}.jsonl"
    directory.mkdir(parents=True, exist_ok=True)
    while running(directory):
        time.sleep(5)
    for attempt in range(3):
        if count(directory / "predictions.jsonl") == 505:
            break
        execute(
            [
                PYTHON,
                "-m",
                "memseeker.src.run",
                "--input",
                stream,
                "--index-registry",
                ROOT / "cache/revisit/index/registry.sqlite3",
                "--out_dir",
                directory,
                "--base_url",
                BASE,
                "--model",
                "deepseek-v4-flash",
                "--het-retrieval" if mode == "het" else "--no-het-retrieval",
                "--parallel",
                str(parallel),
                "--embedding-base-urls",
                EMBEDDINGS,
                "--embedding-model",
                "bge-m3",
                "--embedding-batch-size",
                "8",
                "--resume",
            ],
            directory / "runner.log",
        )
        if count(directory / "predictions.jsonl") != 505:
            time.sleep(10)
    if count(directory / "predictions.jsonl") != 505:
        raise RuntimeError(f"incomplete answers: {directory}")
    execute(
        [
            PYTHON,
            "bench/audit_revisit_run.py",
            "--run",
            directory,
            "--input",
            stream,
            "--require-complete",
        ],
        directory / "audit.log",
    )
    for attempt in range(3):
        execute(
            [
                PYTHON,
                "-m",
                "bench",
                "evaluate",
                "--benchmark",
                "controlled-revisit",
                "--format",
                "full",
                "--query-order",
                order,
                "--answers",
                directory / "predictions.jsonl",
                "--output",
                directory / "scores.jsonl",
                "--summary",
                directory / "scores-summary.json",
                "--parallel",
                str(parallel),
            ],
            directory / "judge.log",
        )
        summary = json.loads((directory / "scores-summary.json").read_text())
        if not summary["errors"]:
            break
    if summary["errors"]:
        raise RuntimeError(f"unresolved judge errors: {directory}")
    return {
        "mode": mode,
        "order": order,
        "questions": 505,
        "source_macro": summary["revisit"]["source_macro_score"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orders",
        nargs="+",
        default=["primary", "robustness_seed_43", "robustness_seed_44"],
    )
    parser.add_argument("--parallel", type=int, default=16)
    args = parser.parse_args()
    status_path = ROOT / "experiment/revisit/queue-state.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status = {"status": "running", "orders": args.orders, "completed": []}

    def save():
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        os.replace(temporary, status_path)

    save()
    try:
        for order in args.orders:
            status["active_order"] = order
            save()
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(system, order, mode, args.parallel)
                    for mode in ["het", "stateless"]
                ]
                results = [future.result() for future in futures]
            output = ROOT / "experiment/revisit" / order / "comparison"
            execute(
                [
                    PYTHON,
                    "bench/report_revisit.py",
                    "--baseline",
                    output.parent / "stateless",
                    "--candidate",
                    output.parent / "het",
                    "--output",
                    output,
                ],
                output.parent / "comparison.log",
            )
            status["completed"].extend(results)
            save()
        status["status"] = "complete"
        save()
    except Exception as exc:
        status["status"] = "failed"
        status["error"] = str(exc)
        save()
        raise


if __name__ == "__main__":
    main()
