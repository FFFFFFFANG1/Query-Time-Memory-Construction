import json
import multiprocessing
from pathlib import Path
import tempfile
import time
import unittest
from memseeker.src.api_gate import api_request_gate


def worker(directory, events):
    with api_request_gate("https://example.test/v1", directory):
        events.put((time.monotonic(), 1))
        time.sleep(0.08)
        events.put((time.monotonic(), -1))


class SharedApiGateTests(unittest.TestCase):
    def test_limit_applies_across_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(
                json.dumps({"max_inflight": 2, "min_interval_s": 0})
            )
            ctx = multiprocessing.get_context("fork")
            events = ctx.Queue()
            processes = [
                ctx.Process(target=worker, args=(directory, events)) for _ in range(4)
            ]
            for p in processes:
                p.start()
            for p in processes:
                p.join(5)
                self.assertEqual(p.exitcode, 0)
            running = peak = 0
            for _, delta in sorted(events.get(timeout=1) for _ in range(8)):
                running += delta
                peak = max(peak, running)
            self.assertEqual(peak, 2)
            self.assertEqual(running, 0)
            state = json.loads(next(root.glob("*/state.json")).read_text())
            self.assertEqual(state["admitted_requests"], 4)

    def test_429_publishes_shared_cooldown_and_preserves_exception(self):
        class RateLimitError(Exception):
            status_code = 429

        with tempfile.TemporaryDirectory() as directory:
            start = time.time()
            with self.assertRaises(RateLimitError):
                with api_request_gate("https://example.test/v1", directory):
                    raise RateLimitError("busy")
            state = json.loads(next(Path(directory).glob("*/state.json")).read_text())
            self.assertGreaterEqual(state["cooldown_until"], start + 9)
            self.assertEqual(state["cooldown_events"], 1)
