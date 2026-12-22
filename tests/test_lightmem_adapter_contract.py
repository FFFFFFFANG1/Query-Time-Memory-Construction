import concurrent.futures
import unittest
from bench.adapters.lightmem_server import (
    check_extraction_result,
    extraction_source_ids,
    fallback_extraction_result,
    lightmem_ingest_units,
    propagate_worker_failures,
    restore_memory_metadata,
    split_extraction_block,
    source_timestamp,
)


class LightMemContractTests(unittest.TestCase):
    def test_extraction_failure_sentinel_cannot_be_cached_as_empty_memory(self):
        with self.assertRaises(RuntimeError):
            check_extraction_result({"usage": None, "output_prompt": "", "cleaned_result": []})
        with self.assertRaises(ValueError):
            check_extraction_result({"usage": {}, "output_prompt": '{"wrong": []}'})
        check_extraction_result({"usage": {}, "output_prompt": '{"data": []}'})

    def test_extraction_source_ids_must_match_the_input_pairs(self):
        valid = {
            "usage": {},
            "output_prompt": '{"data": [{"source_id": 1, "fact": "ok"}]}',
        }
        check_extraction_result(valid, max_source_id=1)
        with self.assertRaises(ValueError):
            check_extraction_result(valid, max_source_id=0)
        with self.assertRaises(ValueError):
            check_extraction_result(
                {
                    "usage": {},
                    "output_prompt": '{"data": [{"fact": "missing"}]}',
                },
                max_source_id=0,
            )

    def test_malformed_batch_splits_only_between_complete_pairs(self):
        messages = [
            {"role": "user", "content": "u0", "sequence_number": 0},
            {"role": "assistant", "content": "a0", "sequence_number": 1},
            {"role": "user", "content": "u1", "sequence_number": 2},
            {"role": "assistant", "content": "a1", "sequence_number": 3},
            {"role": "user", "content": "u2", "sequence_number": 4},
            {"role": "assistant", "content": "a2", "sequence_number": 5},
        ]
        children = split_extraction_block([messages])
        self.assertEqual([extraction_source_ids(child) for child in children], [[0], [1, 2]])
        self.assertEqual([[m["role"] for m in child[0]] for child in children], [
            ["user", "assistant"],
            ["user", "assistant", "user", "assistant"],
        ])

    def test_multi_topic_block_splits_at_topic_boundaries(self):
        block = [
            [{"role": "user", "content": "topic 0", "sequence_number": 0}],
            [{"role": "user", "content": "topic 1", "sequence_number": 2}],
            [{"role": "user", "content": "topic 2", "sequence_number": 4}],
        ]
        children = split_extraction_block(block)
        self.assertEqual([len(child) for child in children], [1, 2])
        self.assertEqual([extraction_source_ids(child) for child in children], [[0], [1, 2]])

    def test_multi_topic_fallback_preserves_every_source(self):
        block = [
            [{"role": "user", "content": "topic 0", "sequence_number": 0}],
            [{"role": "user", "content": "topic 1", "sequence_number": 2}],
        ]
        result = fallback_extraction_result(block)
        self.assertEqual(
            [fact["source_id"] for fact in result["cleaned_result"]], [0, 1]
        )
        self.assertIn("topic 0", result["cleaned_result"][0]["fact"])
        self.assertIn("topic 1", result["cleaned_result"][1]["fact"])
        check_extraction_result(result, allowed_source_ids={0, 1})

    def test_minimal_fallback_preserves_source_text_and_id(self):
        block = [[
            {
                "role": "user",
                "speaker_name": "Alice",
                "content": "sensitive question",
                "sequence_number": 4,
            },
            {
                "role": "assistant",
                "speaker_name": "Bob",
                "content": "factual answer",
                "sequence_number": 5,
            },
        ]]
        result = fallback_extraction_result(block)
        self.assertTrue(result["bench_fallback"])
        self.assertEqual(result["cleaned_result"][0]["source_id"], 2)
        self.assertIn("Alice: sensitive question", result["cleaned_result"][0]["fact"])
        self.assertIn("Bob: factual answer", result["cleaned_result"][0]["fact"])
        check_extraction_result(result, allowed_source_ids={2})

    def test_fallback_json_preserves_inner_markdown_fences(self):
        block = [[
            {
                "role": "user",
                "content": "Use an action like ```click [96]``` in the answer.",
                "sequence_number": 0,
            }
        ]]
        result = fallback_extraction_result(block)
        self.assertIn("```click [96]```", result["cleaned_result"][0]["fact"])
        check_extraction_result(result, allowed_source_ids={0})

    @staticmethod
    def dialogue_memory(blocks, *, created_at="2023/05/20 (Sat) 07:47"):
        text = "\n".join(blocks)
        refs = []
        cursor = 0
        for index, block in enumerate(blocks):
            if index:
                cursor += 1
            start = cursor
            cursor += len(block)
            refs.append(
                {
                    "source_id": f"turn-{index}",
                    "message_index": index,
                    "char_start": start,
                    "char_end": cursor,
                    "has_answer": False,
                }
            )
        return {
            "id": "session",
            "text": text,
            "created_at": created_at,
            "metadata": {"dialogue": True, "source_refs": refs},
        }

    def test_dialogue_source_refs_restore_roles_speakers_and_pairs(self):
        memory = self.dialogue_memory(
            ["Caroline: hello", "Melanie: hi", "Caroline: next", "Melanie: done"]
        )
        batches = lightmem_ingest_units(
            [memory], source="locomo", max_chars=10
        )
        self.assertEqual(
            [[m["role"] for m in batch] for batch in batches],
            [
                ["user", "assistant"],
                ["user", "assistant"],
                ["user", "assistant"],
                ["user", "assistant"],
            ],
        )
        self.assertEqual(
            [[m["speaker_name"] for m in batch] for batch in batches],
            [["Caroline", "Caroline"], ["Melanie", "Melanie"],
             ["Caroline", "Caroline"], ["Melanie", "Melanie"]],
        )
        self.assertTrue(
            all(
                m["time_stamp"] == "2023-05-20T07:47:00"
                for batch in batches
                for m in batch
            )
        )

    def test_document_sources_keep_the_single_user_message_path(self):
        memory = {
            "id": "doc",
            "text": "Title\nA factual paragraph.",
            "created_at": "",
            "metadata": {
                "source_refs": [
                    {"message_index": 0, "char_start": 6, "char_end": 26}
                ]
            },
        }
        batches = lightmem_ingest_units(
            [memory], source="document", max_chars=100
        )
        self.assertEqual(len(batches), 1)
        self.assertEqual(
            [message["role"] for message in batches[0]], ["user", "assistant"]
        )
        self.assertEqual(batches[0][0]["time_stamp"], "1970-01-01")

    def test_lme_strips_leading_assistant_then_keeps_valid_pairs(self):
        memory = self.dialogue_memory(
            ["assistant: context", "user: question", "assistant: answer"]
        )
        units = lightmem_ingest_units([memory], source="lme", max_chars=100)
        self.assertEqual(len(units), 1)
        self.assertEqual(
            [message["content"] for message in units[0]], ["question", "answer"]
        )

    def test_request_metadata_is_reattached_by_memory_id(self):
        memories = [{"id": "m1", "text": "user: hello", "created_at": "date"}]
        restored = restore_memory_metadata(
            memories,
            {"memory_metadata": {"m1": {"source_refs": [{"char_start": 0}]}}},
        )
        self.assertIn("metadata", restored[0])
        self.assertNotIn("metadata", memories[0])

    def test_source_timestamp_formats(self):
        self.assertEqual(
            source_timestamp("1:56 pm on 8 May, 2023"), "2023-05-08T13:56:00"
        )
        self.assertEqual(
            source_timestamp("2023/05/20 (Sat) 07:47"), "2023-05-20T07:47:00"
        )
        self.assertEqual(source_timestamp(None), "1970-01-01")

    def test_discarded_worker_iterator_does_not_hide_failure(self):
        class Native:
            def update(self):
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    pool.map(lambda value: 1 / value, [0])

        native = Native()
        with self.assertRaises(ZeroDivisionError):
            propagate_worker_failures(native.update)()
