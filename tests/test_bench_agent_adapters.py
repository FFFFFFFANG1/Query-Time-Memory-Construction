from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

from bench.adapters.dci_server import (
    compact_tool_history,
    maybe_compact,
    read_file,
    tool_result_chars,
    truncate_text,
    write_corpus,
    COMPACT_TOOL_CHARS,
)
from bench.adapters.memr3_server import memories_to_chat_history
from bench.adapters.search_r1_server import restore_search_stop, truncate_observation
from bench.adapters.service import SearchResult, as_search_result
from bench.memory_api import unpack_search_result
from bench.runner import _answer_stage
from bench.usage import LlmUsage


class MemR3HelperTests(unittest.TestCase):
    def test_bench_records_become_memr3_chat_turns(self) -> None:
        history = memories_to_chat_history(
            [
                {
                    "text": "Alice adopted Buddy.",
                    "created_at": "2023-03-15",
                    "metadata": {"speaker": "Nate"},
                }
            ]
        )
        self.assertEqual(
            history,
            [
                {
                    "timestamp": "2023-03-15",
                    "speaker": "Nate",
                    "text": "Alice adopted Buddy.",
                }
            ],
        )


class DciHelperTests(unittest.TestCase):
    def test_truncates_long_tool_output(self) -> None:
        self.assertTrue(truncate_text("x" * 50, 10).endswith("[truncated]"))
        self.assertEqual(truncate_text("short", 10), "short")
        self.assertEqual(truncate_text("keep-all", 0), "keep-all")

    def test_compaction_clears_older_tool_results(self) -> None:
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        for turn in range(4):
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": f"c{turn}", "type": "function"}],
                }
            )
            messages.append(
                {"role": "tool", "tool_call_id": f"c{turn}", "content": f"result-{turn}"}
            )
        compacted = compact_tool_history(messages, keep_last=2)
        tool_contents = [
            message["content"] for message in compacted if message["role"] == "tool"
        ]
        self.assertEqual(
            tool_contents,
            ["[Old tool result cleared]", "[Old tool result cleared]", "result-2", "result-3"],
        )

    def test_compaction_is_skipped_below_the_char_threshold(self) -> None:
        messages = [
            {"role": "tool", "content": "tiny"},
            {"role": "tool", "content": "also tiny"},
        ]
        self.assertLess(tool_result_chars(messages), COMPACT_TOOL_CHARS)
        self.assertIs(maybe_compact(messages), messages)

    def test_write_corpus_and_read_respect_the_sandbox(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            n_files = write_corpus(
                root,
                [{"id": "m1", "text": "hello\nworld", "created_at": "2024-01-01"}],
            )
            self.assertEqual(n_files, 1)
            self.assertTrue((root / "docs" / "00001.txt").is_file())
            body = read_file(root, {"path": "docs/00001.txt"})
            self.assertIn("hello", body)
            self.assertIn("created_at: 2024-01-01", body)
            with self.assertRaises(ValueError):
                read_file(root, {"path": "../outside.txt"})


class SearchContractTests(unittest.TestCase):
    def test_search_r1_restores_server_stripped_search_stop(self) -> None:
        self.assertEqual(
            restore_search_stop("<think>x</think>\n<search>Alice"),
            "<think>x</think>\n<search>Alice</search>",
        )
        self.assertEqual(
            restore_search_stop("<answer>Paris</answer>"),
            "<answer>Paris</answer>",
        )

    def test_search_r1_bounds_each_retrieval_observation(self) -> None:
        self.assertEqual(truncate_observation("short", 10), "short")
        bounded = truncate_observation("x" * 100, 40)
        self.assertLessEqual(len(bounded), 40)
        self.assertTrue(bounded.endswith("[observation truncated]"))
        self.assertEqual(truncate_observation("unchanged", 0), "unchanged")

    def test_unpack_accepts_retrieval_and_agent_tuples(self) -> None:
        memories, usage, answer, detail = unpack_search_result(
            ([{"text": "a"}], LlmUsage())
        )
        self.assertIsNone(answer)
        self.assertEqual(detail, {})
        self.assertEqual(memories[0]["text"], "a")
        memories, usage, answer, detail = unpack_search_result(
            ([{"text": "b"}], LlmUsage(), None, {"budget_used": 4})
        )
        self.assertEqual(detail["budget_used"], 4)
        memories, usage, answer, detail = unpack_search_result(
            ([{"text": "a"}], LlmUsage(n_llm_calls=3), "final")
        )
        self.assertEqual(answer, "final")
        self.assertEqual(usage.n_llm_calls, 3)
        self.assertEqual(detail, {})

    def test_as_search_result_wraps_a_plain_list(self) -> None:
        wrapped = as_search_result([{"text": "hit"}])
        self.assertIsInstance(wrapped, SearchResult)
        self.assertIsNone(wrapped.answer)
        agent = SearchResult(memories=[], answer="done")
        self.assertIs(as_search_result(agent), agent)


class ParticipantAnswerStageTests(unittest.TestCase):
    def test_harness_does_not_reanswer_when_search_returns_an_answer(self) -> None:
        import bench.runner as runner

        class AgentMemory:
            def add(self, **_kwargs):
                return LlmUsage(n_llm_calls=0), {}

            def search(self, **_kwargs):
                return (
                    [{"id": "e0", "text": "Buddy is a cat"}],
                    LlmUsage(n_llm_calls=6, prompt_tokens=100, total_tokens=140),
                    "a cat",
                )

        class ForbiddenClient:
            model = "should-not-run"
            last_usage = None
            last_latency_s = 0.0

            def clone(self) -> "ForbiddenClient":
                return ForbiddenClient()

            def complete(self, **_kwargs) -> str:
                raise AssertionError("harness must not re-answer a participant answer")

        episode = {
            "episode_id": "a",
            "memories": [{"text": "hello", "created_at": "2024-01-01"}],
            "metadata": {},
            "questions": [{"idx": "a-0", "question": "what pet?", "category": ""}],
        }
        rows: list[dict] = []
        original = runner.selected_items
        runner.selected_items = lambda **_kwargs: [
            ("locomo-refined", episode, episode["questions"])
        ]
        original_write = runner.write_jsonl_row
        runner.write_jsonl_row = lambda _output, row: rows.append(row)
        try:
            _answer_stage(
                args=argparse.Namespace(
                    parallel=1,
                    top_k=5,
                    max_tokens=64,
                    keep_retrieval=True,
                    random=False,
                    seed=42,
                    data_root=None,
                ),
                format_name="subset",
                selection={"locomo-refined": ["a-0"]},
                memory_system=AgentMemory(),
                answer_model=ForbiddenClient(),
                rows_by_key={},
                output=object(),
                loaded_episodes=set(),
                episode_usage={},
                episode_ingest={},
            )
        finally:
            runner.selected_items = original
            runner.write_jsonl_row = original_write
        self.assertEqual(rows[0]["prediction"], "a cat")
        self.assertEqual(rows[0]["answer_model"], "participant")
        self.assertEqual(rows[0]["answer_llm_calls"], 0)
        self.assertEqual(rows[0]["search_llm_calls"], 6)


if __name__ == "__main__":
    unittest.main()
