from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from bench.adapters import population_cache
from bench.adapters.service import UsageMeter


class PopulationCacheTests(unittest.TestCase):
    def test_format_retry_does_not_hide_exhausted_or_api_failure(self):
        import json

        outputs = iter(['{"memory":', '{"memory": []}'])
        self.assertEqual(
            population_cache.validated_response(lambda: next(outputs), json.loads),
            '{"memory": []}',
        )
        with self.assertRaises(json.JSONDecodeError):
            population_cache.validated_response(lambda: "broken", json.loads)

        def unavailable():
            raise RuntimeError("API unavailable")

        with self.assertRaisesRegex(RuntimeError, "API unavailable"):
            population_cache.validated_response(unavailable, json.loads)

    def test_reuses_cold_cost_but_invalidates_model_and_content(self):
        config = SimpleNamespace(
            llm_model="flash",
            llm_base_url="https://example.test",
            embedding_model="bge-m3",
            embedding_dims=1024,
            max_output_tokens=4096,
        )
        memories = [{"id": "m1", "text": "fact"}]
        digest = population_cache.fingerprint(memories, config, {"adapter": "test-v1"})
        meter = UsageMeter(
            n_llm_calls=3,
            prompt_tokens=20,
            total_tokens=30,
            n_embedding_calls=2,
            n_embedding_texts=4,
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            population_cache.save(root, digest, meter, {"notes": 4}, 12)
            meter.reset()
            reused = population_cache.load(root, digest, meter)
            self.assertTrue(reused["population_cache_reused"])
            self.assertEqual(reused["actual_population_llm_calls"], 0)
            from bench.memory_api import _ingest_detail

            detail = _ingest_detail(reused)
            self.assertEqual(detail["cold_population_latency_s"], 12)
            self.assertTrue(detail["population_cache_reused"])
            self.assertEqual(meter.n_llm_calls, 3)
            self.assertEqual(meter.n_embedding_texts, 4)
            self.assertIsNone(population_cache.load(root, "different", meter))
            config.embedding_model = "different"
            self.assertNotEqual(
                digest,
                population_cache.fingerprint(memories, config, {"adapter": "test-v1"}),
            )
