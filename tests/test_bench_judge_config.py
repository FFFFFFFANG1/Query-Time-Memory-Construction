from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.env import load_bench_env
from bench.llm import ChatModel
from bench.metrics import (
    collect_run_metrics,
    format_compare_table,
    format_run_metrics_table,
    load_wall_time,
)


class BenchJudgeConfigTests(unittest.TestCase):
    def test_judge_uses_prefixed_bench_env_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "JUDGE_LLM=test-judge\n"
                "JUDGE_LLM_BASE=https://judge.example/v1\n"
                "JUDGE_API_KEY=secret\n",
                encoding="utf-8",
            )
            model = ChatModel.from_judge_env(path)

        self.assertEqual(model.model, "test-judge")
        self.assertEqual(model.base_url, "https://judge.example/v1")
        self.assertEqual(model.api_key, "secret")
        self.assertTrue(model.disable_thinking)
        self.assertTrue(model.clone().disable_thinking)

    def test_agent_uses_mem_agent_bench_env_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(
                "MEM_AGENT_LLM=deepseek-v4-flash\n"
                "MEM_LLM_BASE=https://agent.example/v1\n"
                "MEM_API_KEY=agent-secret\n",
                encoding="utf-8",
            )
            model = ChatModel.from_agent_env(path)

        self.assertEqual(model.model, "deepseek-v4-flash")
        self.assertEqual(model.base_url, "https://agent.example/v1")
        self.assertEqual(model.api_key, "agent-secret")
        self.assertFalse(model.disable_thinking)

    def test_judge_rejects_incomplete_bench_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("JUDGE_LLM=test-judge\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "JUDGE_API_KEY, JUDGE_LLM_BASE"):
                ChatModel.from_judge_env(path)

    def test_example_env_has_canonical_keys(self) -> None:
        example = Path(__file__).resolve().parents[1] / "bench" / ".env.example"
        loaded = load_bench_env(example)
        self.assertEqual(loaded.judge.model, "glm-5.3")
        self.assertEqual(loaded.agent.model, "deepseek-v4-flash")
        self.assertEqual(loaded.embedding.model, "bge-m3")
        self.assertTrue(loaded.embedding.local)


class BenchRunMetricsTests(unittest.TestCase):
    def test_collects_mean_median_and_answered(self) -> None:
        rows = [
            {
                "benchmark": "ama",
                "prediction": "ok",
                "budget_used": 2,
                "n_llm_calls": 4,
                "prompt_tokens": 100,
                "total_tokens": 10,
                "total_time_s": 10.0,
                "finish_reason": "terminate",
            },
            {
                "benchmark": "ama",
                "prediction": "ok",
                "budget_used": 4,
                "n_llm_calls": 6,
                "prompt_tokens": 300,
                "total_tokens": 30,
                "total_time_s": 30.0,
                "finish_reason": "terminate",
            },
            {
                "benchmark": "beam",
                "prediction": "",
                "budget_used": 3,
                "n_llm_calls": 5,
                "prompt_tokens": 200,
                "total_tokens": 20,
                "total_time_s": 20.0,
                "finish_reason": "tool_retry_exhausted",
            },
        ]
        metrics = collect_run_metrics(rows, wall_time_s=100.0)
        self.assertEqual(metrics["n_total"], 3)
        self.assertEqual(metrics["n_answered"], 2)
        self.assertAlmostEqual(metrics["mean_iterations"], 3.0)
        self.assertAlmostEqual(metrics["mean_llm_calls"], 5.0)
        self.assertAlmostEqual(metrics["mean_prompt_tokens"], 200.0)
        self.assertAlmostEqual(metrics["total_llm_calls"], 15.0)
        self.assertAlmostEqual(metrics["total_prompt_tokens"], 600.0)
        self.assertAlmostEqual(metrics["total_tokens"], 60.0)
        self.assertAlmostEqual(metrics["median_total_tokens"], 20.0)
        self.assertAlmostEqual(metrics["median_total_time_s"], 20.0)
        self.assertEqual(metrics["wall_time_s"], 100.0)
        self.assertIn("ama", metrics["by_benchmark"])

    def test_formats_compare_table_like_speculative_ab(self) -> None:
        off = collect_run_metrics(
            [
                {
                    "prediction": "a",
                    "budget_used": 2.192,
                    "n_llm_calls": 5.483,
                    "prompt_tokens": 52285,
                    "total_tokens": 64969,
                    "total_time_s": 41.20,
                    "finish_reason": "terminate",
                }
            ]
            * 116
            + [
                {
                    "prediction": "",
                    "budget_used": 2.192,
                    "n_llm_calls": 5.483,
                    "prompt_tokens": 52285,
                    "total_tokens": 64969,
                    "total_time_s": 41.20,
                    "finish_reason": "tool_retry_exhausted",
                }
            ]
            * 4,
            wall_time_s=1348.0,
        )
        on = collect_run_metrics(
            [
                {
                    "prediction": "a",
                    "budget_used": 2.358,
                    "n_llm_calls": 4.717,
                    "prompt_tokens": 50531,
                    "total_tokens": 65347,
                    "total_time_s": 39.74,
                    "finish_reason": "terminate",
                }
            ]
            * 119
            + [
                {
                    "prediction": "",
                    "budget_used": 2.358,
                    "n_llm_calls": 4.717,
                    "prompt_tokens": 50531,
                    "total_tokens": 65347,
                    "total_time_s": 39.74,
                    "finish_reason": "tool_retry_exhausted",
                }
            ],
            wall_time_s=1859.0,
        )
        table = format_compare_table(off, on)
        self.assertIn("| 平均 iteration | 2.192 | 2.358 | +7.6% |", table)
        self.assertIn("| 平均 LLM calls | 5.483 | 4.717 | -14.0% |", table)
        self.assertIn("| 正常作答 | 116/120 | 119/120 | +3 |", table)
        self.assertIn("整轮墙钟", table)
        single = format_run_metrics_table(on)
        self.assertIn("| 正常作答 | 119/120 |", single)

    def test_loads_wall_time_from_sibling_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            answers = root / "predictions.jsonl"
            answers.write_text("{}\n", encoding="utf-8")
            (root / "summary.json").write_text(
                json.dumps({"wall_time_s": 1859.06}) + "\n", encoding="utf-8"
            )
            self.assertAlmostEqual(load_wall_time(answers), 1859.06)


if __name__ == "__main__":
    unittest.main()
