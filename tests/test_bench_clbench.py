from __future__ import annotations

import json
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from bench.llm import ChatModel
from bench.prepare import prepare_clbench, prepare_clbench_life
from bench.sampling import _category_stratified_sample
from bench.schema import validate_dataset
from bench.scoring import format_score_table, score_one, summarize


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class CLBenchAdapterTests(unittest.TestCase):
    def test_clbench_excludes_only_unsplittable_first_turn_and_keeps_clean_history(self) -> None:
        rows = [
            {
                "messages": [
                    {"role": "system", "content": "Follow the house rules."},
                    {"role": "user", "content": "LONG CONTEXT\n\nInitial task"},
                ],
                "rubrics": ["initial rubric"],
                "metadata": {
                    "task_id": "first",
                    "context_id": "shared",
                    "context_category": "Rule System Application",
                    "sub_category": "Game Mechanics",
                },
            },
            {
                "messages": [
                    {"role": "system", "content": "Follow the house rules."},
                    {"role": "user", "content": "LONG CONTEXT\n\nInitial task"},
                    {"role": "assistant", "content": "Initial answer"},
                    {
                        "role": "user",
                        "content": "What changes when the second rule applies in this scenario?",
                    },
                ],
                "rubrics": ["follow-up rubric"],
                "metadata": {
                    "task_id": "follow-up",
                    "context_id": "shared",
                    "context_category": "Rule System Application",
                    "sub_category": "Game Mechanics",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "cl.jsonl"
            _write_jsonl(source, rows)
            value = prepare_clbench(source)

        self.assertEqual(validate_dataset(value, "clbench")["questions"], 1)
        self.assertEqual(value["adaptation"]["skipped_unsplittable_single_turn"], 1)
        episode = value["episodes"][0]
        item = episode["questions"][0]
        self.assertEqual(episode["episode_id"], "cl:follow-up")
        self.assertEqual(
            item["question"],
            "What changes when the second rule applies in this scenario?",
        )
        self.assertEqual(item["judge"]["reasoning_effort"], "low")
        self.assertEqual(item["metadata"]["system_prompt"], "Follow the house rules.")
        memory_text = "\n".join(memory["text"] for memory in episode["memories"])
        self.assertIn("LONG CONTEXT", memory_text)
        self.assertIn("Initial answer", memory_text)
        self.assertNotIn(item["question"], memory_text)

    def test_life_splits_single_turn_delimiter_and_preserves_multiturn_boundaries(self) -> None:
        rows = [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "record one\nrecord two\n<|TASK|> Summarize the latest record.",
                    }
                ],
                "rubrics": ["latest record"],
                "metadata": {
                    "task_id": "single",
                    "context_category": "Fragmented Information & Revisions",
                    "context_subcategory": "Creation & Revision Histories",
                },
            },
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Alice: meeting at 10",
                        "timestamp": "2026-01-01T09:00:00Z",
                        "source": "chat",
                    },
                    {"role": "assistant", "content": "Noted."},
                    {"role": "user", "content": "Who scheduled the meeting?"},
                ],
                "rubrics": ["Alice"],
                "metadata": {
                    "task_id": "multi",
                    "context_category": "Communication & Social Interactions",
                    "context_subcategory": "Group Conversations & Meeting Transcripts",
                },
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "life.jsonl"
            _write_jsonl(source, rows)
            value = prepare_clbench_life(source)

        self.assertEqual(validate_dataset(value, "clbench-life")["questions"], 2)
        by_id = {episode["episode_id"]: episode for episode in value["episodes"]}
        single = by_id["cl-life:single"]
        self.assertEqual(single["questions"][0]["question"], "Summarize the latest record.")
        self.assertNotIn("<|TASK|>", single["memories"][0]["text"])
        self.assertNotIn("Summarize the latest record.", single["memories"][0]["text"])
        self.assertEqual(single["questions"][0]["judge"]["reasoning_effort"], "high")

        multi = by_id["cl-life:multi"]
        self.assertEqual(len(multi["memories"]), 2)
        self.assertEqual(multi["memories"][0]["created_at"], "2026-01-01T09:00:00Z")
        self.assertEqual(multi["memories"][0]["metadata"]["source"], "chat")
        self.assertEqual(multi["questions"][0]["question"], "Who scheduled the meeting?")

    def test_life_rejects_single_turn_without_task_delimiter(self) -> None:
        row = {
            "messages": [{"role": "user", "content": "context and an inseparable task"}],
            "rubrics": [],
            "metadata": {"task_id": "broken"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "life.jsonl"
            _write_jsonl(source, [row])
            with self.assertRaisesRegex(ValueError, "missing <\\|TASK\\|>"):
                prepare_clbench_life(source)

    def test_life_uses_rightmost_delimiter_when_context_starts_with_one(self) -> None:
        row = {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "<|TASK|>\ncontext record one\ncontext record two\n"
                        "<|TASK|> Answer from the records."
                    ),
                }
            ],
            "rubrics": ["uses the records"],
            "metadata": {
                "task_id": "double-delimiter",
                "context_category": "Fragmented Information & Revisions",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "life.jsonl"
            _write_jsonl(source, [row])
            value = prepare_clbench_life(source)

        episode = value["episodes"][0]
        self.assertEqual(
            episode["questions"][0]["question"], "Answer from the records."
        )
        self.assertIn("context record two", episode["memories"][0]["text"])
        self.assertNotIn("Answer from the records.", episode["memories"][0]["text"])

    def test_category_stratification_balances_full_and_subset_prefix(self) -> None:
        episodes = []
        categories = ["A", "B", "C"]
        for category in categories:
            for index in range(135):
                idx = f"{category}-{index}"
                episodes.append(
                    {
                        "episode_id": idx,
                        "memories": [],
                        "questions": [{"idx": idx, "category": category}],
                    }
                )
        value = {"benchmark": "clbench-life", "episodes": episodes}
        selected = _category_stratified_sample(value, 300, random.Random(42))
        full_counts = Counter(idx.split("-", 1)[0] for idx in selected)
        subset_counts = Counter(idx.split("-", 1)[0] for idx in selected[:20])
        self.assertEqual(full_counts, Counter({"A": 100, "B": 100, "C": 100}))
        self.assertEqual(subset_counts, Counter({"A": 7, "B": 7, "C": 6}))

    def test_cl_family_judge_uses_adapter_reasoning_effort(self) -> None:
        class Judge:
            def __init__(self) -> None:
                self.model = "gpt-5.1"
                self.reasoning_effort = None

            def complete(self, **kwargs):
                self.reasoning_effort = kwargs.get("reasoning_effort")
                return '{"Overall Score": 1}'

        judge = Judge()
        result = score_one(
            benchmark="clbench-life",
            item={
                "question": "task",
                "judge": {
                    "type": "clbench_official",
                    "rubrics": ["must answer"],
                    "reasoning_effort": "high",
                },
            },
            prediction="answer",
            episode_metadata={},
            judge_model=judge,
        )
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["rubric_scores"], [1.0])
        self.assertEqual(result["rubric_micro"], 1.0)
        self.assertEqual(judge.reasoning_effort, "high")

    def test_reasoning_judge_request_omits_unsupported_sampling_controls(self) -> None:
        calls = []

        class Completions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="graded"))]
                )

        model = ChatModel(model="gpt-5.1", api_key="test")
        model._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        self.assertEqual(
            model.complete(prompt="grade", max_tokens=4096, reasoning_effort="high"),
            "graded",
        )
        self.assertEqual(calls[0]["reasoning_effort"], "high")
        self.assertNotIn("temperature", calls[0])
        self.assertNotIn("max_tokens", calls[0])
        self.assertNotIn("extra_body", calls[0])

    def test_judge_disables_thinking_and_keeps_max_tokens(self) -> None:
        calls = []

        class Completions:
            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"label":"CORRECT"}',
                                reasoning_content="should be ignored",
                            )
                        )
                    ]
                )

        model = ChatModel(model="deepseek-v4-pro", api_key="test", disable_thinking=True)
        model._client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
        self.assertEqual(model.complete(prompt="grade", max_tokens=2048), '{"label":"CORRECT"}')
        self.assertEqual(calls[0]["max_tokens"], 2048)
        self.assertEqual(calls[0]["extra_body"], {"thinking": {"type": "disabled"}})

    def test_summary_reports_category_breakdowns(self) -> None:
        value = summarize(
            [
                {"benchmark": "clbench-life", "category": "A", "score": 1},
                {"benchmark": "clbench-life", "category": "A", "score": 0},
                {"benchmark": "clbench-life", "category": "B", "score": 1},
            ]
        )
        categories = value["benchmarks"]["clbench-life"]["categories"]
        self.assertEqual(categories["A"], {"n": 2, "score": 0.5})
        self.assertEqual(categories["B"], {"n": 1, "score": 1.0})

    def test_cl_score_keeps_all_or_nothing_and_records_requirement_micro(self) -> None:
        class Judge:
            model = "glm-5.3"

            def complete(self, **kwargs):
                return json.dumps(
                    {
                        "Grading Rationale": "two of three",
                        "List of Requirement Satisfaction Status": ["yes", "no", "yes"],
                        "Overall Score": 0,
                    }
                )

        result = score_one(
            benchmark="clbench",
            item={
                "question": "task",
                "judge": {
                    "type": "clbench_official",
                    "rubrics": ["a", "b", "c"],
                },
            },
            prediction="answer",
            episode_metadata={},
            judge_model=Judge(),
        )
        self.assertEqual(result["score"], 0.0)
        self.assertFalse(result["correct"])
        self.assertEqual(result["rubric_scores"], [1.0, 0.0, 1.0])
        self.assertEqual(result["n_rubrics"], 3)
        self.assertAlmostEqual(result["rubric_micro"], 2 / 3)

    def test_cl_overall_one_is_forced_zero_if_any_requirement_fails(self) -> None:
        class Judge:
            model = "glm-5.3"

            def complete(self, **kwargs):
                return json.dumps(
                    {
                        "List of Requirement Satisfaction Status": ["yes", "no"],
                        "Overall Score": 1,
                    }
                )

        result = score_one(
            benchmark="clbench",
            item={
                "question": "task",
                "judge": {"type": "clbench_official", "rubrics": ["a", "b"]},
            },
            prediction="answer",
            episode_metadata={},
            judge_model=Judge(),
        )
        self.assertEqual(result["score"], 0.0)
        self.assertAlmostEqual(result["rubric_micro"], 0.5)

    def test_summary_reports_cl_requirement_micro_from_status_list(self) -> None:
        value = summarize(
            [
                {
                    "benchmark": "clbench",
                    "category": "A",
                    "score": 0.0,
                    "judge_type": "clbench_official",
                    "rubric_scores": [1.0, 1.0, 0.0],
                },
                {
                    "benchmark": "clbench",
                    "category": "A",
                    "score": 1.0,
                    "judge_type": "clbench_official",
                    "rubric_scores": [1.0, 1.0],
                },
                {
                    "benchmark": "clbench",
                    "category": "B",
                    "score": 0.0,
                    "judge_type": "clbench_official",
                    "error": "timeout",
                    "judge_raw": [],
                },
            ]
        )
        block = value["benchmarks"]["clbench"]
        self.assertEqual(block["n"], 3)
        self.assertAlmostEqual(block["score"], 1 / 3)
        self.assertEqual(block["n_scored_rubric_tasks"], 2)
        self.assertEqual(block["n_rubrics"], 5)
        self.assertAlmostEqual(block["rubric_micro"], 4 / 5)
        self.assertAlmostEqual(block["rubric_macro"], ((2 / 3) + 1.0) / 2)
        self.assertAlmostEqual(block["reported_score"], 4 / 5)
        self.assertEqual(block["reported_score_source"], "rubric_micro")
        self.assertAlmostEqual(block["categories"]["A"]["rubric_micro"], 4 / 5)
        self.assertNotIn("rubric_micro", block["categories"]["B"])
        self.assertAlmostEqual(value["micro_score"], 1 / 3)

    def test_summary_backfills_requirement_micro_from_judge_raw(self) -> None:
        value = summarize(
            [
                {
                    "benchmark": "clbench-life",
                    "category": "A",
                    "score": 0.0,
                    "judge_type": "clbench_official",
                    "judge_raw": [
                        json.dumps(
                            {
                                "List of Requirement Satisfaction Status": ["yes", "yes", "no"],
                                "Overall Score": 0,
                            }
                        )
                    ],
                }
            ]
        )
        block = value["benchmarks"]["clbench-life"]
        self.assertEqual(block["n_rubrics"], 3)
        self.assertAlmostEqual(block["rubric_micro"], 2 / 3)
        self.assertAlmostEqual(block["reported_score"], 2 / 3)

    def test_reported_score_uses_rubric_micro_for_cl_and_task_score_elsewhere(self) -> None:
        value = summarize(
            [
                {"benchmark": "longmemeval", "category": "x", "score": 1.0},
                {
                    "benchmark": "clbench",
                    "category": "A",
                    "score": 0.0,
                    "judge_type": "clbench_official",
                    "rubric_scores": [1.0, 0.0],
                },
            ]
        )
        self.assertEqual(value["benchmarks"]["longmemeval"]["reported_score"], 1.0)
        self.assertEqual(
            value["benchmarks"]["longmemeval"]["reported_score_source"], "score"
        )
        self.assertAlmostEqual(value["benchmarks"]["clbench"]["reported_score"], 0.5)
        self.assertEqual(
            value["benchmarks"]["clbench"]["reported_score_source"], "rubric_micro"
        )
        self.assertAlmostEqual(value["macro_score"], 0.5)
        self.assertAlmostEqual(value["reported_macro_score"], 0.75)
        table = format_score_table(value)
        self.assertIn("rubric_micro", table)
        self.assertIn("0.500", table)



if __name__ == "__main__":
    unittest.main()
