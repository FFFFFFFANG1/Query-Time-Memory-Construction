"""Populate independent revisit corpora ahead of querying, retaining native caches."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import threading
from collections import deque

import requests

from .revisit_baselines import SYSTEMS
from .revisit_experiments import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system", required=True, choices=["mem0", "simplemem", "lightmem", "amem"]
    )
    parser.add_argument("--parallel", type=int, default=3)
    args = parser.parse_args()
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    name = args.system
    root = ROOT / "experiment/revisit"
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / f".{name}-prepopulate.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data = json.loads((ROOT / "bench/data/controlled-revisit.json").read_text())
    # Leave the four smoke corpora to the already-running smoke pipeline.
    seen = set()
    pending = []
    for episode in data["episodes"]:
        source = episode["metadata"]["source_benchmark"]
        if source not in seen:
            seen.add(source)
            continue
        pending.append(episode)
    pending.sort(key=lambda e: sum(len(m["text"]) for m in e["memories"]), reverse=True)
    queue = deque(pending)
    guard = threading.Lock()
    stop = threading.Event()
    path = root / f"{name}-prepopulate-queue-state.json"
    state = {
        "system": name,
        "status": "running",
        "total": len(pending),
        "parallel": args.parallel,
        "completed": [],
        "active": [],
        "failures": [],
    }

    def save():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(temporary, path)

    def worker():
        with requests.Session() as session:
            while not stop.is_set():
                with guard:
                    if not queue:
                        return
                    episode = queue.popleft()
                    episode_id = "controlled-revisit:" + episode["episode_id"]
                    state["active"].append(episode_id)
                    save()
                try:
                    # Server-side episode locks serialize this against an overlapping
                    # harness /add or /search. A completed matching store is reloaded.
                    response = session.post(
                        f"http://127.0.0.1:{SYSTEMS[name][0]}/add",
                        json={
                            "episode_id": episode_id,
                            "memories": [
                                {
                                    k: m[k]
                                    for k in ("id", "text", "created_at")
                                    if k in m
                                }
                                for m in episode["memories"]
                            ],
                            "metadata": {"benchmark": "controlled-revisit"},
                        },
                        timeout=14400,
                    )
                    response.raise_for_status()
                    detail = response.json()
                    if not detail.get("ok") or detail.get("extraction_failed"):
                        raise RuntimeError(f"incomplete population: {detail}")
                    with guard:
                        state["completed"].append(detail)
                        print(
                            json.dumps(
                                {
                                    "episode_id": episode_id,
                                    "completed": len(state["completed"]),
                                    "reused": detail.get("population_cache_reused"),
                                }
                            ),
                            flush=True,
                        )
                except Exception as error:
                    stop.set()
                    with guard:
                        state["failures"].append(
                            {"episode_id": episode_id, "error": str(error)}
                        )
                finally:
                    with guard:
                        state["active"].remove(episode_id)
                        save()

    save()
    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        futures = [pool.submit(worker) for _ in range(args.parallel)]
        for future in futures:
            future.result()
    state["status"] = "failed" if state["failures"] else "complete"
    save()
    lock.close()
    if state["failures"]:
        raise RuntimeError(state["failures"])


if __name__ == "__main__":
    main()
