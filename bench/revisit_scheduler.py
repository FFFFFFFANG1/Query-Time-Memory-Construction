"""Pause baseline clients during the busy paired MemSeeker phase; drain requests."""
import json
import time
import signal
from pathlib import Path
import psutil
from .revisit_experiments import ROOT, running


def native_slots():
    total = 0
    workers = {}
    for process in psutil.process_iter(["cmdline"]):
        args = process.info["cmdline"] or []
        if "memseeker.src.run" in args and "--out_dir" in args:
            directory = Path(args[args.index("--out_dir") + 1]).resolve()
            workers[directory] = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
    for order in ["primary", "robustness_seed_43", "robustness_seed_44"]:
        source = ROOT / "cache/revisit" / f"{order}.jsonl"
        rows = [json.loads(line) for line in source.open()]
        for mode in ["het", "stateless"]:
            directory = ROOT / "experiment/revisit" / order / mode
            if not running(directory):
                continue
            completed = set()
            output = directory / "predictions.jsonl"
            if output.exists():
                for line in output.open():
                    try:
                        completed.add(json.loads(line)["id"])
                    except json.JSONDecodeError:
                        pass
            pending = {r["corpus_id"] for r in rows if r["id"] not in completed}
            total += min(workers.get(directory.resolve(), 16), len(pending))
    return total


def main():
    paused = {}
    previous = None
    state_path = ROOT / "experiment/revisit/scheduler-state.json"

    def resume():
        for pid, process in list(paused.items()):
            try:
                process.resume()
            except psutil.NoSuchProcess:
                pass
            del paused[pid]

    def stop(*args):
        resume()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        while True:
            slots = native_slots()
            if slots > 16:
                for process in psutil.process_iter(["cmdline"]):
                    args = process.info["cmdline"] or []
                    if (
                        "bench" in args
                        and "answer" in args
                        and any("experiment/revisit/primary/" in a for a in args)
                        and process.pid not in paused
                    ):
                        process.suspend()
                        paused[process.pid] = process
            else:
                resume()
            state = {
                "native_episode_slots": slots,
                "paused_baseline_clients": sorted(paused),
                "policy": "baseline runs when native episode slots <= 16; in-flight server requests drain",
            }
            if state != previous:
                state_path.write_text(json.dumps(state, indent=2) + "\n")
                print(json.dumps(state), flush=True)
                previous = state
            states = list((ROOT / "experiment/revisit").glob("*queue-state.json"))
            if states and all(
                json.loads(p.read_text())["status"] in ["complete", "failed"]
                for p in states
            ):
                break
            time.sleep(5)
    finally:
        resume()


if __name__ == "__main__":
    main()
