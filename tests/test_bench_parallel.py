from __future__ import annotations

import argparse
import io
import threading
import unittest
from typing import Any

from bench.memory_api import parse_progress_response
from bench.progress import TerminalProgress
from bench.runner import (
    INGEST_STAGE,
    _answer_stage,
    _map_tasks,
    _ModelPerWorker,
    _worker_pool,
)
from bench.usage import LlmUsage


class WorkerPoolTests(unittest.TestCase):
    def test_serial_runs_use_no_pool(self) -> None:
        with _worker_pool(1) as pool:
            self.assertIsNone(pool)

    def test_threads_are_reused_across_calls(self) -> None:
        # The barrier keeps both workers busy at once, so each call really does
        # touch two threads and a fresh pool per call would show up as four.
        barrier = threading.Barrier(2, timeout=5)

        def identify(_task: int) -> int:
            barrier.wait()
            return threading.get_ident()

        with _worker_pool(2) as pool:
            rounds = [set(_map_tasks(identify, [0, 1], pool=pool)) for _ in range(2)]
        self.assertEqual(len(rounds[0]), 2)
        self.assertEqual(rounds[0], rounds[1])

    def test_serial_mapping_preserves_order(self) -> None:
        results = list(_map_tasks(lambda task: task * 2, [1, 2, 3], pool=None))
        self.assertEqual(results, [2, 4, 6])

    def test_pooled_mapping_runs_tasks_concurrently(self) -> None:
        barrier = threading.Barrier(3, timeout=5)
        with _worker_pool(3) as pool:
            # A barrier only clears if all three tasks are in flight together.
            results = list(_map_tasks(lambda _: barrier.wait(), [0, 1, 2], pool=pool))
        self.assertEqual(sorted(results), [0, 1, 2])

    def test_task_failures_propagate(self) -> None:
        def boom(task: int) -> int:
            raise ValueError(task)

        with _worker_pool(2) as pool:
            with self.assertRaises(ValueError):
                list(_map_tasks(boom, [1, 2], pool=pool))


class ModelPerWorkerTests(unittest.TestCase):
    class FakeModel:
        def clone(self) -> "ModelPerWorkerTests.FakeModel":
            return ModelPerWorkerTests.FakeModel()

    def test_each_thread_gets_its_own_client(self) -> None:
        models = _ModelPerWorker(self.FakeModel())
        seen: list[object] = []
        guard = threading.Lock()
        barrier = threading.Barrier(4, timeout=5)

        def grab() -> None:
            barrier.wait()
            client = models.get()
            with guard:
                seen.append(client)

        threads = [threading.Thread(target=grab) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len({id(client) for client in seen}), 4)

    def test_one_thread_reuses_its_client(self) -> None:
        models = _ModelPerWorker(self.FakeModel())
        self.assertIs(models.get(), models.get())


class RecordingMemory:
    """A participant that logs the order of the calls it receives."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.live: set[str] = set()
        self.max_live = 0
        self._guard = threading.Lock()

    def add(
        self, *, episode_id: str, memories: list[dict[str, Any]], metadata: dict[str, Any]
    ) -> tuple[LlmUsage, dict[str, Any]]:
        with self._guard:
            self.events.append(("add", episode_id))
            self.live.add(episode_id)
            self.max_live = max(self.max_live, len(self.live))
        with self._guard:
            self.live.discard(episode_id)
        return LlmUsage(n_llm_calls=1, prompt_tokens=10, total_tokens=10), {}

    def search(
        self, *, episode_id: str, query: str, top_k: int
    ) -> tuple[list[dict[str, Any]], LlmUsage]:
        with self._guard:
            self.events.append(("search", episode_id))
        return [{"id": "m1", "text": "fact"}], LlmUsage()


class StubClient:
    model = "stub"
    last_usage = None
    last_latency_s = 0.0

    def clone(self) -> "StubClient":
        return StubClient()

    def complete(self, *, prompt: str, max_tokens: int) -> str:
        return "answer"


def episode(episode_id: str, n_questions: int) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "memories": [{"text": "hello", "created_at": "2024-01-01"}],
        "metadata": {},
        "questions": [
            {"idx": f"{episode_id}-{index}", "question": f"q{index}", "category": ""}
            for index in range(n_questions)
        ],
    }


class AnswerStageTests(unittest.TestCase):
    """The scheduling contract: episodes overlap, one episode never does."""

    def run_stage(self, episodes: list[dict[str, Any]], *, parallel: int):
        import bench.runner as runner

        selection = {"locomo-refined": [item["idx"] for ep in episodes for item in ep["questions"]]}
        args = argparse.Namespace(
            parallel=parallel,
            top_k=3,
            max_tokens=64,
            keep_retrieval=False,
            random=False,
            seed=42,
            data_root=None,
        )
        memory = RecordingMemory()
        rows: list[dict[str, Any]] = []

        class Sink:
            def write(self, text: str) -> None:
                pass

            def flush(self) -> None:
                pass

        original = runner.selected_items
        runner.selected_items = lambda **_kwargs: [
            ("locomo-refined", item, item["questions"]) for item in episodes
        ]
        original_write = runner.write_jsonl_row
        runner.write_jsonl_row = lambda _output, row: rows.append(row)
        original_prompt = runner.render_answer_prompt
        runner.render_answer_prompt = lambda *_a, **_kw: "prompt"
        try:
            _answer_stage(
                args=args,
                format_name="subset",
                selection=selection,
                memory_system=memory,
                answer_model=StubClient(),
                rows_by_key={},
                output=Sink(),
                loaded_episodes=set(),
                episode_usage={},
                episode_ingest={},
            )
        finally:
            runner.selected_items = original
            runner.write_jsonl_row = original_write
            runner.render_answer_prompt = original_prompt
        return memory, rows

    def test_every_search_of_an_episode_follows_its_add(self) -> None:
        memory, rows = self.run_stage([episode("a", 3), episode("b", 2)], parallel=2)
        for name, episode_id in memory.events:
            if name != "search":
                continue
            index = memory.events.index((name, episode_id))
            before = memory.events[:index]
            self.assertIn(("add", episode_id), before)
        self.assertEqual(len(rows), 5)

    def test_each_episode_is_ingested_once(self) -> None:
        memory, _rows = self.run_stage([episode("a", 3), episode("b", 2)], parallel=2)
        adds = [event for event in memory.events if event[0] == "add"]
        self.assertEqual(sorted(adds), [("add", "locomo-refined:a"), ("add", "locomo-refined:b")])

    def test_a_serial_run_finishes_one_episode_before_starting_the_next(self) -> None:
        memory, _rows = self.run_stage([episode("a", 2), episode("b", 2)], parallel=1)
        self.assertEqual(
            memory.events,
            [
                ("add", "locomo-refined:a"),
                ("search", "locomo-refined:a"),
                ("search", "locomo-refined:a"),
                ("add", "locomo-refined:b"),
                ("search", "locomo-refined:b"),
                ("search", "locomo-refined:b"),
            ],
        )

    def test_ingest_cost_is_amortized_across_the_episode_questions(self) -> None:
        _memory, rows = self.run_stage([episode("a", 4)], parallel=1)
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["ingest_episode_llm_calls"] for row in rows], [1] * 4)
        self.assertAlmostEqual(sum(row["ingest_prompt_tokens"] for row in rows), 10)

    def test_a_search_http_error_skips_that_question_and_continues(self) -> None:
        import httpx

        class FlakyMemory(RecordingMemory):
            def search(self, *, episode_id: str, query: str, top_k: int):
                if query == "q1":
                    request = httpx.Request("POST", "http://127.0.0.1/search")
                    response = httpx.Response(500, request=request)
                    raise httpx.HTTPStatusError(
                        "content_filter", request=request, response=response
                    )
                return super().search(episode_id=episode_id, query=query, top_k=top_k)

        import bench.runner as runner

        memory = FlakyMemory()
        rows: list[dict[str, Any]] = []
        episodes = [episode("a", 3)]
        selection = {"locomo-refined": [item["idx"] for ep in episodes for item in ep["questions"]]}
        args = argparse.Namespace(
            parallel=1,
            top_k=3,
            max_tokens=64,
            keep_retrieval=False,
            random=False,
            seed=42,
            data_root=None,
        )

        class Sink:
            def write(self, text: str) -> None:
                pass

            def flush(self) -> None:
                pass

        original = runner.selected_items
        runner.selected_items = lambda **_kwargs: [
            ("locomo-refined", item, item["questions"]) for item in episodes
        ]
        original_write = runner.write_jsonl_row
        runner.write_jsonl_row = lambda _output, row: rows.append(row)
        original_prompt = runner.render_answer_prompt
        runner.render_answer_prompt = lambda *_a, **_kw: "prompt"
        try:
            _answer_stage(
                args=args,
                format_name="subset",
                selection=selection,
                memory_system=memory,
                answer_model=StubClient(),
                rows_by_key={},
                output=Sink(),
                loaded_episodes=set(),
                episode_usage={},
                episode_ingest={},
            )
        finally:
            runner.selected_items = original
            runner.write_jsonl_row = original_write
            runner.render_answer_prompt = original_prompt
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["finish_reason"], "error")
        self.assertEqual(rows[1]["prediction"], "")
        self.assertEqual(rows[2]["finish_reason"], "terminate")


class ProgressLaneTests(unittest.TestCase):
    def render(self, progress: TerminalProgress) -> str:
        return progress.stream.getvalue()

    def new_progress(self) -> TerminalProgress:
        return TerminalProgress(
            "answer/subset",
            total=4,
            stream=io.StringIO(),
            min_interval=0.0,
            log_interval=0.0,
        )

    def test_a_lane_shows_the_stage_and_its_counter(self) -> None:
        progress = self.new_progress()
        progress.set_lane(
            "locomo-refined:a", label="locomo-refined:a", stage=INGEST_STAGE, done=12, total=37,
            unit="block",
        )
        self.assertIn("locomo-refined:a", self.render(progress))
        self.assertIn("block 12/37", self.render(progress))

    def test_a_stage_without_a_counter_still_names_the_stage(self) -> None:
        progress = self.new_progress()
        progress.set_lane("locomo-refined:a", label="locomo-refined:a", stage="search", unit="q")
        self.assertIn("search", self.render(progress))

    def test_a_stale_ingest_count_cannot_overwrite_a_later_stage(self) -> None:
        progress = self.new_progress()
        progress.set_lane("locomo-refined:a", label="locomo-refined:a", stage="answer", done=2, total=5, unit="q")
        before = self.render(progress)
        progress.count_lane(
            "locomo-refined:a", stage=INGEST_STAGE, done=99, total=99, unit="block"
        )
        self.assertNotIn("block 99/99", self.render(progress)[len(before) :])

    def test_a_dropped_lane_disappears(self) -> None:
        progress = self.new_progress()
        progress.set_lane("locomo-refined:a", label="locomo-refined:a", stage=INGEST_STAGE)
        progress.drop_lane("locomo-refined:a")
        progress.render(force=True)
        self.assertNotIn("locomo-refined:a", self.render(progress).splitlines()[-1])

    def test_counters_appear_beside_the_bar(self) -> None:
        progress = self.new_progress()
        progress.set_counter("episodes", "6/65")
        self.assertIn("episodes=6/65", self.render(progress))


class ProgressResponseTests(unittest.TestCase):
    def test_a_mapping_of_episodes_is_read(self) -> None:
        found = parse_progress_response(
            {"episodes": {"locomo-refined:a": {"stage": "add", "done": 3, "total": 9, "unit": "block"}}}
        )
        self.assertEqual(
            found, {"locomo-refined:a": {"stage": "add", "done": 3, "total": 9, "unit": "block"}}
        )

    def test_a_list_of_episodes_is_read(self) -> None:
        found = parse_progress_response(
            {"episodes": [{"episode_id": "locomo-refined:a", "stage": "add", "done": 1}]}
        )
        self.assertEqual(found, {"locomo-refined:a": {"stage": "add", "done": 1}})

    def test_anything_else_reports_nothing_known(self) -> None:
        for payload in ({}, {"episodes": None}, [], "nope", {"episodes": [1, 2]}):
            self.assertEqual(parse_progress_response(payload), {})


if __name__ == "__main__":
    unittest.main()
