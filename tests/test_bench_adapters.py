from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from bench.adapters.runtime import is_retryable
from bench.adapters.service import (
    ConcurrencyGate,
    EpisodeRegistry,
    StageProgress,
    UsageMeter,
    batch_documents,
    memory_documents,
    memory_text,
    memory_turns,
    safe_name,
    split_text,
    window_count,
)


class FakeUsage:
    def __init__(self, prompt: int, completion: int, total: int | None = None) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total


class UsageMeterTests(unittest.TestCase):
    def test_accumulates_llm_and_embedding_cost(self) -> None:
        meter = UsageMeter()
        meter.record_llm(FakeUsage(100, 20, 120))
        meter.record_llm(FakeUsage(50, 10))
        meter.record_embedding(n_texts=3, tokens=90)
        self.assertEqual(
            meter.llm_usage(),
            {
                "n_llm_calls": 2,
                "prompt_tokens": 150,
                "completion_tokens": 30,
                "total_tokens": 180,
            },
        )
        self.assertEqual(
            meter.embedding_usage(),
            {"n_embedding_calls": 1, "n_embedding_texts": 3, "embedding_tokens": 90},
        )

    def test_counts_call_when_response_has_no_usage(self) -> None:
        meter = UsageMeter()
        meter.record_untracked_llm_call()
        self.assertEqual(meter.llm_usage()["n_llm_calls"], 1)
        self.assertEqual(meter.llm_usage()["total_tokens"], 0)

    def test_reset_clears_between_requests(self) -> None:
        meter = UsageMeter()
        meter.record_llm(FakeUsage(10, 5, 15))
        meter.reset()
        self.assertEqual(meter.llm_usage()["n_llm_calls"], 0)
        self.assertEqual(meter.embedding_usage()["n_embedding_calls"], 0)


class ConcurrencyGateTests(unittest.TestCase):
    def peak_concurrency(self, gate: ConcurrencyGate, *, callers: int) -> int:
        live = 0
        peak = 0
        guard = threading.Lock()
        release = threading.Event()

        def call() -> None:
            nonlocal live, peak
            with gate:
                with guard:
                    live += 1
                    peak = max(peak, live)
                release.wait(timeout=5)
                with guard:
                    live -= 1

        with ThreadPoolExecutor(max_workers=callers) as pool:
            futures = [pool.submit(call) for _ in range(callers)]
            # Let every admitted caller pile up before any of them finishes, so
            # the observed peak is the ceiling rather than a scheduling artifact.
            time.sleep(0.2)
            observed = peak
            release.set()
            for future in futures:
                future.result()
        return observed

    def test_admits_at_most_the_limit(self) -> None:
        self.assertEqual(self.peak_concurrency(ConcurrencyGate(3), callers=8), 3)

    def test_zero_limit_means_no_ceiling(self) -> None:
        self.assertEqual(self.peak_concurrency(ConcurrencyGate(0), callers=6), 6)

    def test_releases_on_error(self) -> None:
        gate = ConcurrencyGate(1)
        with self.assertRaises(ValueError):
            with gate:
                raise ValueError("boom")
        self.assertEqual(self.peak_concurrency(gate, callers=2), 1)


class RetryClassificationTests(unittest.TestCase):
    def error(self, name: str, status: int | None = None) -> BaseException:
        error = type(name, (Exception,), {})()
        if status is not None:
            error.status_code = status
        return error

    def test_throttling_and_server_faults_are_retried(self) -> None:
        for error in (
            self.error("RateLimitError"),
            self.error("APITimeoutError"),
            self.error("Whatever", status=429),
            self.error("Whatever", status=503),
        ):
            self.assertTrue(is_retryable(error), type(error).__name__)

    def test_request_errors_are_not_retried(self) -> None:
        for error in (
            self.error("BadRequestError", status=400),
            self.error("AuthenticationError", status=401),
            self.error("ValueError"),
        ):
            self.assertFalse(is_retryable(error), type(error).__name__)


class MemoryDocumentTests(unittest.TestCase):
    def test_prefixes_created_at_so_every_adapter_sees_the_same_text(self) -> None:
        record = {"text": "Alice adopted a cat.", "created_at": "2024-03-01"}
        self.assertEqual(memory_text(record), "created_at: 2024-03-01\nAlice adopted a cat.")
        self.assertEqual(memory_text({"text": "no date"}), "no date")

    def test_splits_oversized_memories(self) -> None:
        chunks = split_text("\n".join(["line"] * 100), 40)
        self.assertTrue(all(len(chunk) <= 40 for chunk in chunks))
        self.assertEqual("".join(chunks).replace("\n", ""), "line" * 100)

    def test_splits_a_single_unbroken_block(self) -> None:
        chunks = split_text("x" * 250, 100)
        self.assertEqual([len(chunk) for chunk in chunks], [100, 100, 50])

    def test_keeps_short_memories_intact(self) -> None:
        self.assertEqual(split_text("short", 100), ["short"])

    def test_documents_carry_role_and_timestamp(self) -> None:
        documents = memory_documents(
            [
                {
                    "text": "hello",
                    "created_at": "2024-01-01",
                    "metadata": {"role": "assistant"},
                },
                {"text": "world", "created_at": "", "metadata": {}},
            ],
            max_chars=1000,
        )
        self.assertEqual([doc["role"] for doc in documents], ["assistant", "user"])
        self.assertEqual(documents[0]["created_at"], "2024-01-01")

    def test_turns_split_one_record_per_line(self) -> None:
        turns = memory_turns(
            [
                {
                    "text": "Nate: hi\nJoanna: hello\n\nNate: bye",
                    "created_at": "2024-01-01",
                    "metadata": {"role": "user"},
                }
            ],
            max_chars=1000,
        )
        self.assertEqual(
            [turn["content"] for turn in turns],
            ["Nate: hi", "Joanna: hello", "Nate: bye"],
        )
        self.assertTrue(all(turn["created_at"] == "2024-01-01" for turn in turns))

    def test_turns_leave_the_timestamp_out_of_the_text(self) -> None:
        turns = memory_turns(
            [{"text": "one line", "created_at": "2024-01-01"}], max_chars=1000
        )
        self.assertEqual(turns[0]["content"], "one line")

    def test_turns_cap_a_pathologically_long_line(self) -> None:
        turns = memory_turns([{"text": "x" * 250}], max_chars=100)
        self.assertEqual([len(turn["content"]) for turn in turns], [100, 100, 50])

    def test_batches_respect_item_and_char_budgets(self) -> None:
        documents = [{"role": "user", "content": "a" * 30} for _ in range(5)]
        by_items = batch_documents(documents, max_items=2, max_chars=10_000)
        self.assertEqual([len(batch) for batch in by_items], [2, 2, 1])
        by_chars = batch_documents(documents, max_items=100, max_chars=70)
        self.assertEqual([len(batch) for batch in by_chars], [2, 2, 1])

    def test_oversized_single_document_still_gets_its_own_batch(self) -> None:
        documents = [{"role": "user", "content": "a" * 500}]
        self.assertEqual(len(batch_documents(documents, max_items=10, max_chars=100)), 1)

    def test_safe_name_is_filesystem_safe(self) -> None:
        self.assertEqual(safe_name("ep/1 with:chars"), "ep_1_with_chars")
        self.assertEqual(safe_name(""), "episode")


class EpisodeRegistryTests(unittest.TestCase):
    def registry(self, **kwargs):
        built: list[str] = []
        closed: list[str] = []
        registry = EpisodeRegistry(
            lambda episode_id, meter: built.append(episode_id) or episode_id,
            closer=closed.append,
            **kwargs,
        )
        return registry, built, closed

    def open_store(self, registry, episode_id):
        slot = registry.slot(episode_id)
        with slot.lock:
            return registry.store(slot)

    def test_each_episode_gets_its_own_meter(self) -> None:
        registry, _, _ = self.registry()
        first = registry.slot("a")
        self.assertIs(registry.slot("a"), first)
        self.assertIsNot(registry.slot("b").meter, first.meter)
        first.meter.record_llm(FakeUsage(10, 5, 15))
        self.assertEqual(registry.slot("b").meter.llm_usage()["n_llm_calls"], 0)

    def test_evicts_and_closes_least_recently_used(self) -> None:
        registry, built, closed = self.registry(maxsize=2)
        for episode_id in ("a", "b", "a", "c"):
            self.open_store(registry, episode_id)
        self.assertEqual(closed, ["b"])
        self.assertEqual(built, ["a", "b", "c"])

    def test_reuses_open_store(self) -> None:
        registry, built, _ = self.registry()
        self.open_store(registry, "a")
        self.open_store(registry, "a")
        self.assertEqual(built, ["a"])

    def test_never_evicts_an_episode_serving_a_request(self) -> None:
        registry, built, closed = self.registry(maxsize=1)
        busy = registry.slot("busy")
        with busy.lock:
            registry.store(busy)
            self.open_store(registry, "other")
            self.assertEqual(closed, [])
        self.open_store(registry, "third")
        self.assertIn("other", closed)

    def test_drop_forces_a_rebuild(self) -> None:
        registry, built, closed = self.registry()
        slot = registry.slot("a")
        with slot.lock:
            registry.store(slot)
            registry.drop(slot)
            registry.store(slot)
        self.assertEqual(built, ["a", "a"])
        self.assertEqual(closed, ["a"])

    def test_close_releases_everything(self) -> None:
        registry, _, closed = self.registry(maxsize=3)
        self.open_store(registry, "a")
        self.open_store(registry, "b")
        registry.close()
        self.assertEqual(sorted(closed), ["a", "b"])

    def test_concurrent_slots_are_created_once_each(self) -> None:
        registry, _, _ = self.registry(maxsize=8)
        seen: list[object] = []
        barrier = threading.Barrier(4)

        def grab() -> None:
            barrier.wait()
            seen.append(registry.slot("shared"))

        threads = [threading.Thread(target=grab) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len({id(slot) for slot in seen}), 1)

    def test_snapshot_reports_only_episodes_mid_request(self) -> None:
        registry, _, _ = self.registry(maxsize=8)
        busy = registry.slot("busy")
        registry.slot("idle")
        busy.progress.begin("add", total=37, unit="block")
        busy.progress.advance(12)
        self.assertEqual(
            registry.snapshot(),
            {"busy": {"stage": "add", "unit": "block", "done": 12, "total": 37}},
        )
        busy.progress.finish()
        self.assertEqual(registry.snapshot(), {})


class StageProgressTests(unittest.TestCase):
    def test_the_unit_total_can_be_declared_after_the_stage_starts(self) -> None:
        # The backend only knows how many blocks a corpus makes once it has
        # divided it, which is after the request has already begun.
        progress = StageProgress()
        progress.begin("add")
        self.assertEqual(progress.snapshot()["total"], 0)
        progress.expect(9, unit="window")
        progress.advance()
        self.assertEqual(
            progress.snapshot(),
            {"stage": "add", "unit": "window", "done": 1, "total": 9},
        )

    def test_a_new_stage_restarts_the_counter(self) -> None:
        progress = StageProgress()
        progress.begin("add", total=4, unit="block")
        progress.advance(4)
        progress.begin("search")
        self.assertEqual(progress.snapshot(), {"stage": "search", "unit": "", "done": 0, "total": 0})


class WindowCountTests(unittest.TestCase):
    def test_a_short_corpus_is_one_window(self) -> None:
        self.assertEqual(window_count(7, window=40, step=40), 1)

    def test_an_exact_multiple_has_no_trailing_window(self) -> None:
        self.assertEqual(window_count(80, window=40, step=40), 2)

    def test_a_remainder_gets_its_own_window(self) -> None:
        self.assertEqual(window_count(81, window=40, step=40), 3)

    def test_overlap_adds_windows(self) -> None:
        # step < window means each window re-reads the tail of the previous one.
        self.assertEqual(window_count(80, window=40, step=20), 4)

    def test_an_empty_corpus_has_no_windows(self) -> None:
        self.assertEqual(window_count(0, window=40, step=40), 0)


if __name__ == "__main__":
    unittest.main()
