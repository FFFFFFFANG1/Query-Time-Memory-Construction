"""Regression: document-internal dialogue must not invent outer source IDs.

Run against the updated adapter on chuang-g1; the captured live-model replay
is stored in the refresh run's lightmem/repro-guard-result.json.
"""
import unittest

from bench.adapters.lightmem_server import check_extraction_result, source_id_contract


class SourceScopeTests(unittest.TestCase):
    def test_single_document_contract_does_not_create_extra_sources(self):
        text = source_id_contract({0})
        self.assertIn("exactly [0]", text)
        self.assertIn("embedded user:/assistant:", text)
        self.assertIn("Multiple facts may share one source_id", text)
        with self.assertRaises(ValueError):
            check_extraction_result(
                {
                    "usage": {},
                    "output_prompt": '{"data":[{"source_id":0,"fact":"A"},'
                    '{"source_id":1,"fact":"B"}]}',
                },
                max_source_id=0,
            )
        check_extraction_result(
            {
                "usage": {},
                "output_prompt": '{"data":[{"source_id":0,"fact":"A"},'
                '{"source_id":0,"fact":"B"}]}',
            },
            max_source_id=0,
        )

    def test_dialogue_retains_all_allowed_ids(self):
        self.assertIn("exactly [0, 1, 2, 3, 4]", source_id_contract(range(5)))
        check_extraction_result(
            {
                "usage": {},
                "output_prompt": '{"data":[{"source_id":4,"fact":"A"}]}',
            },
            max_source_id=4,
        )

    def test_invalid_empty_source_range_rejected(self):
        with self.assertRaises(ValueError):
            source_id_contract([])
