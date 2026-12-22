from __future__ import annotations

import unittest

from bench.revisit_suite import _assert_episode_questions, _generated_question


class RevisitSuiteTests(unittest.TestCase):
    def test_generated_question_preserves_exact_evidence_coordinates(self) -> None:
        value = _generated_question(
            "lme",
            "001-lme-low-low-high",
            {
                "slot_id": "q001",
                "evidence_atom_ids": ["R1.1:A2"],
                "evidence_node_ids": ["R1.1"],
            },
            {
                "task_id": "001-lme-low-low-high:q001",
                "question": "What degree was earned?",
                "answer": "Business Administration",
                "hard_negative": "Computer Science",
                "reasoning_type": "single-hop factual",
                "semantic_dedup_gate": {"accepted": True},
                "evidence_refs": [
                    {
                        "atom_id": "R1.1:A2",
                        "raw_node_id": "R1.1",
                        "memory_id": "m1",
                        "local_token_start": 64,
                        "local_token_end": 128,
                        "global_token_start": 1064,
                        "global_token_end": 1128,
                        "window_id": 0,
                        "text_sha256": "abc",
                    }
                ],
            },
        )

        self.assertEqual(value["judge"], {"type": "aml_binary"})
        ref = value["metadata"]["evidence_refs"][0]
        self.assertEqual(ref["source_id"], "R1.1:A2")
        self.assertEqual((ref["token_start"], ref["token_end"]), (64, 128))
        self.assertEqual(ref["block_ids_5k"], [0])
        self.assertEqual(ref["provenance"], "generated_pro_verified")

    def test_final_episode_rejects_exact_duplicate_queries(self) -> None:
        episode = {
            "episode_id": "episode",
            "questions": [
                {
                    "idx": "q1",
                    "question": "Who wrote Alpha?",
                    "gold_answers": ["Ada"],
                    "metadata": {"evidence_refs": [{"memory_id": "m1"}]},
                },
                {
                    "idx": "q2",
                    "question": "  who wrote alpha? ",
                    "gold_answers": ["Ada"],
                    "metadata": {"evidence_refs": [{"memory_id": "m1"}]},
                },
            ],
        }

        with self.assertRaisesRegex(ValueError, "exact duplicate"):
            _assert_episode_questions(episode, 2)


if __name__ == "__main__":
    unittest.main()
