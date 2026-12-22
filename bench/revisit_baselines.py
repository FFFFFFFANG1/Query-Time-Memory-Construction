"""Sequential, resumable baseline queue on the frozen primary revisit suite."""
from __future__ import annotations
import argparse
import json
import os
import fcntl
import time
import psutil
from pathlib import Path

from .revisit_experiments import ROOT, PYTHON, execute

SYSTEMS = {
    "dci30": (18804, 10),
    "memr3": (18803, 5),
    "search-r1-dpsk": (18807, 3),
    "mem0": (18801, 10),
    "lightmem": (18808, 10),
    "simplemem": (18802, 10),
    "amem": (18809, 10),
    "grepseek-trained": (18806, 10),
}

EXPECTED_ROWS = 505


def completed_result(name: str) -> dict | None:
    """Return the recorded result only when answers and judging are complete."""
    directory = ROOT / "experiment/revisit/primary" / name
    answers_path = directory / "predictions.jsonl"
    summary_path = directory / "scores-summary.json"
    if not answers_path.exists() or not summary_path.exists():
        return None
    try:
        rows = {
            row["idx"]: row
            for row in map(json.loads, answers_path.open())
        }
        summary = json.loads(summary_path.read_text())
        source_macro = summary["revisit"]["source_macro_score"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if len(rows) != EXPECTED_ROWS or summary.get("n") != EXPECTED_ROWS:
        return None
    if summary.get("errors"):
        return None
    if any(
        row.get("error") or row.get("ingest_extraction_failed")
        for row in rows.values()
    ):
        return None
    return {"system": name, "source_macro": source_macro}


def system_pipeline_running(name: str) -> bool:
    """Detect an independent answer or revisit pipeline for this system."""
    for process in psutil.process_iter(["cmdline"]):
        cmdline = process.info["cmdline"] or []
        if (
            "bench" in cmdline
            and "answer" in cmdline
            and any(
                str(argument).endswith(f"primary/{name}/predictions.jsonl")
                for argument in cmdline
            )
        ):
            return True
        if "bench.revisit_one" in cmdline and "--system" in cmdline:
            index = cmdline.index("--system")
            if index + 1 < len(cmdline) and cmdline[index + 1] == name:
                return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument(
        "--memory-timeout",
        type=int,
        default=14400,
        help="per-request memory adapter timeout in seconds",
    )
    parser.add_argument(
        "--answer-timeout",
        type=int,
        default=180,
        help="per-request shared answer model timeout in seconds",
    )
    parser.add_argument(
        "--wait", action="store_true", help="wait for an existing baseline queue"
    )
    parser.add_argument(
        "--skip-subset",
        action="store_true",
        help="run only the full benchmark; useful when resuming sparse checkpoints",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=ROOT / "experiment/revisit/baseline-queue-state.json",
    )
    args = parser.parse_args()
    state_path = args.state_file
    state_path.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "experiment/revisit").mkdir(parents=True, exist_ok=True)
    if args.wait:
        previous = json.loads(state_path.read_text()) if state_path.exists() else {}
        if previous.get("status") not in {"running", "waiting"}:
            previous.update(status="waiting", systems=args.systems)
            previous.pop("error", None)
            pending = state_path.with_suffix(".pending.tmp")
            pending.write_text(json.dumps(previous, indent=2) + "\n")
            os.replace(pending, state_path)
    lock = (ROOT / "experiment/revisit/.baseline-queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
    state = {
        "status": "running",
        "systems": args.systems,
        "completed": [
            result
            for name in args.systems
            if (result := completed_result(name)) is not None
        ],
    }

    def save():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, state_path)

    save()
    try:
        for name in args.systems:
            if any(result["system"] == name for result in state["completed"]):
                continue
            state["active_system"] = name
            save()
            directory = ROOT / "experiment/revisit/primary" / name
            # An interactive pipeline may already be using this output. Wait
            # for its answer and judge stages before deciding whether to resume.
            while system_pipeline_running(name):
                time.sleep(5)
            result = completed_result(name)
            if result is not None:
                state["completed"].append(result)
                save()
                continue
            port, topk = SYSTEMS[name]
            sizes = ["full"] if args.skip_subset else ["subset", "full"]
            for size in sizes:
                execute(
                    [
                        PYTHON,
                        "-m",
                        "bench",
                        "answer",
                        "--memory-url",
                        f"http://127.0.0.1:{port}",
                        "--benchmark",
                        "controlled-revisit",
                        "--format",
                        size,
                        "--parallel",
                        args.parallel,
                        "--timeout",
                        str(args.answer_timeout),
                        "--memory-timeout",
                        str(args.memory_timeout),
                        "--top-k",
                        topk,
                        "--keep-retrieval",
                        "--output",
                        directory / "predictions.jsonl",
                    ],
                    directory / f"{size}-answer.log",
                )
                rows = {
                    r["idx"]: r
                    for r in map(json.loads, (directory / "predictions.jsonl").open())
                }
                if len(rows) < (30 if size == "subset" else EXPECTED_ROWS):
                    raise RuntimeError(f"incomplete {name} {size}: {len(rows)}")
                if any(
                    r.get("error") or r.get("ingest_extraction_failed")
                    for r in rows.values()
                ):
                    raise RuntimeError(
                        f"unresolved infrastructure/extraction errors: {name}"
                    )
            for _ in range(3):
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
                        "--answers",
                        directory / "predictions.jsonl",
                        "--output",
                        directory / "scores.jsonl",
                        "--summary",
                        directory / "scores-summary.json",
                        "--parallel",
                        args.parallel,
                    ],
                    directory / "judge.log",
                )
                summary = json.loads((directory / "scores-summary.json").read_text())
                if not summary["errors"]:
                    break
            if summary["errors"]:
                raise RuntimeError(f"judge failures: {name}")
            state["completed"].append(
                {
                    "system": name,
                    "source_macro": summary["revisit"]["source_macro_score"],
                }
            )
            save()
        state["status"] = "complete"
        state.pop("active_system", None)
        save()
    except Exception as exc:
        state.update(status="failed", error=str(exc))
        save()
        raise


if __name__ == "__main__":
    main()
