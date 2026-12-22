import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from bench.adapters.population_cache import record_failure
from bench.adapters.service import UsageMeter


class FailureLedgerTests(unittest.TestCase):
    def test_failed_cost_survives_corpus_rebuild_and_keeps_attempts_separate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            corpus = root / "episode_1"
            corpus.mkdir()
            slot = SimpleNamespace(
                episode_id="episode:1", meter=UsageMeter(n_llm_calls=1, total_tokens=30)
            )
            record_failure(root, slot, ValueError("malformed extraction"), 2)
            shutil.rmtree(corpus)
            corpus.mkdir()
            slot.meter.total_tokens = 40
            record_failure(root, slot, ValueError("second failed attempt"), 3)
            ledger = next((root / "_population_failures").glob("*.jsonl"))
            records = [json.loads(s) for s in ledger.read_text().splitlines()]
            self.assertEqual([r["usage"]["total_tokens"] for r in records], [30, 40])
            self.assertEqual([r["usage"]["n_llm_calls"] for r in records], [1, 1])
            self.assertFalse(list(root.rglob("population-cache.json")))
