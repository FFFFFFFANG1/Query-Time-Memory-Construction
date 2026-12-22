"""Run one frozen-revisit participant through smoke, full, and cached scoring."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from .revisit_baselines import SYSTEMS
from .revisit_experiments import ROOT, PYTHON, execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--smoke-parallel", type=int, default=4)
    args = parser.parse_args()
    name = args.system
    directory = ROOT / "experiment/revisit/primary" / name
    directory.mkdir(parents=True, exist_ok=True)
    guard = (directory / ".pipeline.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = ROOT / f"experiment/revisit/{name}-live-queue-state.json"
    state = {"status": "running", "system": name}

    def save():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(tmp, state_path)

    save()
    port, topk = SYSTEMS[name]
    try:
        for size in ["subset", "full"]:
            state["stage"] = size
            save()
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
                    args.smoke_parallel if size == "subset" else args.parallel,
                    "--memory-timeout",
                    14400,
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
            if len(rows) < (30 if size == "subset" else 505):
                raise RuntimeError("incomplete answers")
            if any(
                r.get("error") or r.get("ingest_extraction_failed")
                for r in rows.values()
            ):
                raise RuntimeError("unresolved infrastructure or extraction error")
        state["stage"] = "judge"
        save()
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
        else:
            raise RuntimeError("unresolved judge errors")
        state.update(
            status="complete", source_macro=summary["revisit"]["source_macro_score"]
        )
        save()
    except Exception as error:
        state.update(status="failed", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
