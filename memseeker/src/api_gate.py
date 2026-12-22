"""Optional cross-process admission and cooldown for a shared hosted API account."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time
from urllib.parse import urlparse


def _read(path):
    return json.loads(path.read_text()) if path.exists() else {}


@contextmanager
def _state(root):
    with (root / "state.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        path = root / "state.json"
        value = _read(path)
        yield value
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value) + "\n")
        os.replace(tmp, path)


@contextmanager
def api_request_gate(base_url, directory=None):
    directory = directory or os.environ.get("REVISIT_API_GATE")
    if not directory or urlparse(str(base_url)).hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        yield
        return
    config_root = Path(directory)
    root = (
        config_root
        / hashlib.sha256(str(base_url).rstrip("/").encode()).hexdigest()[:16]
    )
    root.mkdir(parents=True, exist_ok=True)
    slot = None
    while slot is None:
        config = _read(config_root / "config.json")
        limit = max(1, int(config.get("max_inflight", 8)))
        interval = max(0.0, float(config.get("min_interval_s", 0.25)))
        choices = list(range(limit))
        random.shuffle(choices)
        for index in choices:
            candidate = (root / f"slot-{index}.lock").open("a")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
                continue
            slot = candidate
            break
        if slot is None:
            time.sleep(0.05 + random.random() * 0.05)
            continue
        with _state(root) as state:
            now = time.time()
            delay = (
                max(state.get("next_start", 0), state.get("cooldown_until", 0)) - now
            )
            if delay <= 0:
                state["next_start"] = now + interval
                state["admitted_requests"] = state.get("admitted_requests", 0) + 1
        if delay > 0:
            slot.close()
            slot = None
            time.sleep(min(delay, 0.5) + random.random() * 0.05)
    try:
        yield
    except Exception as error:
        if (
            getattr(error, "status_code", None) == 429
            or "ratelimit" in type(error).__name__.lower()
        ):
            headers = getattr(getattr(error, "response", None), "headers", {})
            try:
                cooldown = max(2.0, min(60.0, float(headers.get("retry-after", 10))))
            except (TypeError, ValueError):
                cooldown = 10.0
            with _state(root) as state:
                state["cooldown_until"] = max(
                    state.get("cooldown_until", 0), time.time() + cooldown
                )
                state["cooldown_events"] = state.get("cooldown_events", 0) + 1
        raise
    finally:
        slot.close()
