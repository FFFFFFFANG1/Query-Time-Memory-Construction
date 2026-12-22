import fcntl
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from bench.runner import _serialized_revisit


class CheckpointLockTests(unittest.TestCase):
    def test_judge_waits_before_reading_active_answer_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "predictions.jsonl"
            entered = threading.Event()

            @_serialized_revisit
            def evaluate(args):
                entered.set()

            with (root / ".predictions.jsonl.lock").open("a") as writer:
                fcntl.flock(writer, fcntl.LOCK_EX)
                thread = threading.Thread(
                    target=evaluate,
                    args=(
                        SimpleNamespace(
                            benchmark=["controlled-revisit"],
                            output=root / "scores.jsonl",
                            answers=source,
                        ),
                    ),
                )
                thread.start()
                self.assertFalse(entered.wait(0.1))
                fcntl.flock(writer, fcntl.LOCK_UN)
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertTrue(entered.is_set())
