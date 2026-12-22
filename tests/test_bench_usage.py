from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bench.memory_api import HttpMemorySystem, parse_search_response
from bench.metrics import collect_run_metrics
from bench.usage import LlmUsage, parse_usage


class UsageParseTests(unittest.TestCase):
    def test_parses_nested_usage_aliases(self) -> None:
        usage = parse_usage(
            {
                "ok": True,
                "usage": {
                    "llm_calls": 8,
                    "input_tokens": 1200,
                    "output_tokens": 300,
                },
            }
        )
        self.assertEqual(usage.n_llm_calls, 8)
        self.assertEqual(usage.prompt_tokens, 1200)
        self.assertEqual(usage.completion_tokens, 300)
        self.assertEqual(usage.total_tokens, 1500)

    def test_search_list_has_zero_usage(self) -> None:
        memories, usage, answer, detail = parse_search_response(
            ["hello", {"text": "world"}]
        )
        self.assertEqual([item["text"] for item in memories], ["hello", "world"])
        self.assertEqual(usage.n_llm_calls, 0)
        self.assertEqual(usage.total_tokens, 0)
        self.assertIsNone(answer)
        self.assertEqual(detail, {})

    def test_search_object_keeps_usage_and_memories(self) -> None:
        memories, usage, answer, detail = parse_search_response(
            {
                "memories": [{"text": "a"}, {"text": "b"}],
                "usage": {"n_llm_calls": 1, "prompt_tokens": 40, "total_tokens": 50},
            }
        )
        self.assertEqual(len(memories), 2)
        self.assertEqual(usage.n_llm_calls, 1)
        self.assertEqual(usage.total_tokens, 50)
        self.assertIsNone(answer)
        self.assertEqual(detail, {})

    def test_search_object_keeps_a_participant_answer(self) -> None:
        memories, usage, answer, detail = parse_search_response(
            {
                "memories": [{"text": "evidence"}],
                "answer": "Buddy was adopted in March",
                "usage": {"n_llm_calls": 6, "total_tokens": 900},
            }
        )
        self.assertEqual(memories[0]["text"], "evidence")
        self.assertEqual(answer, "Buddy was adopted in March")
        self.assertEqual(usage.n_llm_calls, 6)
        self.assertEqual(detail, {})


class MemoryApiUsageTests(unittest.TestCase):
    def test_add_reads_usage_from_json_body(self) -> None:
        system = HttpMemorySystem(base_url="http://memory.test")
        response = SimpleNamespace(
            content=b'{"usage": {"n_llm_calls": 4, "prompt_tokens": 800, "total_tokens": 900}}',
            json=lambda: {
                "usage": {"n_llm_calls": 4, "prompt_tokens": 800, "total_tokens": 900}
            },
        )
        response.raise_for_status = lambda: None
        with patch("bench.memory_api.httpx.post", return_value=response):
            usage, detail = system.add(
                episode_id="ep", memories=[{"text": "x"}], metadata={}
            )
        self.assertEqual(usage.n_llm_calls, 4)
        self.assertEqual(usage.total_tokens, 900)
        self.assertEqual(detail, {})

    def test_add_keeps_extraction_failure_flags(self) -> None:
        system = HttpMemorySystem(base_url="http://memory.test")
        body = {
            "usage": {"n_llm_calls": 2, "total_tokens": 10},
            "extraction_failed": True,
            "n_windows_failed": 1,
            "extraction_failures": [{"window": "3", "attempts": 3, "error": "empty"}],
        }
        response = SimpleNamespace(content=b"{}", json=lambda: body)
        response.raise_for_status = lambda: None
        with patch("bench.memory_api.httpx.post", return_value=response):
            usage, detail = system.add(
                episode_id="ep", memories=[{"text": "x"}], metadata={}
            )
        self.assertEqual(usage.n_llm_calls, 2)
        self.assertTrue(detail["extraction_failed"])
        self.assertEqual(detail["n_windows_failed"], 1)

    def test_search_returns_memories_and_usage(self) -> None:
        system = HttpMemorySystem(base_url="http://memory.test")
        response = SimpleNamespace(
            json=lambda: {
                "results": [{"content": "hit"}],
                "usage": {"n_llm_calls": 1, "prompt_tokens": 20, "total_tokens": 25},
            }
        )
        response.raise_for_status = lambda: None
        with patch("bench.memory_api.httpx.post", return_value=response):
            memories, usage, answer, detail = system.search(
                episode_id="ep", query="q", top_k=10
            )
        self.assertEqual(memories[0]["text"], "hit")
        self.assertEqual(usage.prompt_tokens, 20)
        self.assertIsNone(answer)
        self.assertEqual(detail, {})


class StagedMetricsTests(unittest.TestCase):
    def test_ingest_is_amortized_and_answer_tokens_follow_topk(self) -> None:
        ingest = LlmUsage(n_llm_calls=10, prompt_tokens=1000, total_tokens=1200)
        top10 = LlmUsage(n_llm_calls=1, prompt_tokens=200, completion_tokens=20, total_tokens=220)
        top100 = LlmUsage(n_llm_calls=1, prompt_tokens=800, completion_tokens=20, total_tokens=820)
        rows_top10 = [
            {
                "benchmark": "ama",
                "episode_id": "ep-1",
                "idx": "1",
                "prediction": "ok",
                **ingest.as_fields("ingest_episode"),
                **ingest.share(2).as_fields("ingest"),
                **top10.as_fields("answer"),
                "n_retrieved": 10,
            },
            {
                "benchmark": "ama",
                "episode_id": "ep-1",
                "idx": "2",
                "prediction": "ok",
                **ingest.as_fields("ingest_episode"),
                **ingest.share(2).as_fields("ingest"),
                **top10.as_fields("answer"),
                "n_retrieved": 10,
            },
        ]
        rows_top100 = [
            {**rows_top10[0], **top100.as_fields("answer"), "n_retrieved": 100, "idx": "1"},
            {**rows_top10[1], **top100.as_fields("answer"), "n_retrieved": 100, "idx": "2"},
        ]
        cheap = collect_run_metrics(rows_top10)
        expensive = collect_run_metrics(rows_top100)
        self.assertAlmostEqual(cheap["mean_ingest_llm_calls"], 5.0)
        self.assertAlmostEqual(cheap["mean_ingest_total_tokens"], 600.0)
        self.assertAlmostEqual(cheap["total_ingest_llm_calls"], 10.0)
        self.assertAlmostEqual(cheap["total_ingest_tokens"], 1200.0)
        self.assertAlmostEqual(cheap["mean_answer_llm_calls"], 1.0)
        self.assertAlmostEqual(cheap["mean_answer_prompt_tokens"], 200.0)
        self.assertAlmostEqual(expensive["mean_answer_prompt_tokens"], 800.0)
        self.assertAlmostEqual(cheap["mean_llm_calls"], 6.0)
        self.assertAlmostEqual(expensive["mean_llm_calls"], 6.0)
        self.assertAlmostEqual(cheap["mean_prompt_tokens"], 700.0)
        self.assertAlmostEqual(expensive["mean_prompt_tokens"], 1300.0)
        self.assertAlmostEqual(cheap["mean_retrieved"], 10.0)
        self.assertAlmostEqual(expensive["mean_retrieved"], 100.0)
        self.assertGreater(expensive["mean_total_tokens"], cheap["mean_total_tokens"])

    def test_legacy_agent_rows_stay_on_published_totals(self) -> None:
        rows = [
            {
                "benchmark": "beam",
                "prediction": "ok",
                "n_llm_calls": 4,
                "prompt_tokens": 100,
                "total_tokens": 140,
                "total_time_s": 10,
                "budget_used": 2,
            }
        ]
        metrics = collect_run_metrics(rows)
        self.assertAlmostEqual(metrics["mean_llm_calls"], 4.0)
        self.assertAlmostEqual(metrics["mean_prompt_tokens"], 100.0)
        self.assertAlmostEqual(metrics["mean_ingest_llm_calls"], 0.0)
        self.assertAlmostEqual(metrics["mean_answer_prompt_tokens"], 100.0)


if __name__ == "__main__":
    unittest.main()
