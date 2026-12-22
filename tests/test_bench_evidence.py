from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.evidence import audit_dataset
from bench.prepare import (
    prepare_hotpotqa_shared,
    prepare_hotpotqa_source,
    prepare_locomo,
    prepare_longmemeval,
)


class EvidenceRestorationTests(unittest.TestCase):
    def test_locomo_resolves_native_dialogue_ids_to_exact_spans(self) -> None:
        rows = [
            {
                "sample_id": "conv-test",
                "conversation": {
                    "speaker_a": "A",
                    "speaker_b": "B",
                    "session_1_date_time": "2026-01-01",
                    "session_1": [
                        {"speaker": "A", "dia_id": "D1:1", "text": "alpha"},
                        {"speaker": "B", "dia_id": "D1:2", "text": "the answer"},
                    ],
                },
                "qa": [
                    {
                        "qa_id": "q1",
                        "question": "What did B say?",
                        "answer": "the answer",
                        "evidence": ["D1:01; D1:2"],
                        "category": 1,
                    }
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "locomo.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            value = prepare_locomo(source, benchmark="locomo-refined")

        episode = value["episodes"][0]
        refs = episode["questions"][0]["metadata"]["evidence_refs"]
        self.assertEqual(
            episode["questions"][0]["metadata"]["evidence"], ["D1:01; D1:2"]
        )
        self.assertEqual(
            episode["questions"][0]["metadata"]["evidence_source_ids"],
            ["D1:1", "D1:2"],
        )
        ref = next(item for item in refs if item["source_id"] == "D1:2")
        self.assertEqual(ref["memory_id"], "conv-test:session-1")
        memory_text = episode["memories"][0]["text"]
        self.assertEqual(memory_text[ref["char_start"] : ref["char_end"]], "B: the answer")
        audit = audit_dataset(value)
        self.assertEqual(audit["question_coverage"], 1.0)
        self.assertEqual(audit["unresolved_native_ids"], 0)
        self.assertEqual(audit["invalid_spans"], 0)

    def test_longmemeval_restores_answer_sessions_and_answer_turns(self) -> None:
        rows = [
            {
                "question_id": "lme-q1",
                "question_type": "single-session-user",
                "question": "Where did I go?",
                "answer": "Paris",
                "question_date": "2026-01-02",
                "haystack_session_ids": ["session-a", "session-b"],
                "haystack_dates": ["2026-01-01", "2026-01-02"],
                "haystack_sessions": [
                    [{"role": "user", "content": "noise", "has_answer": False}],
                    [
                        {"role": "user", "content": "I went to Paris", "has_answer": True},
                        {"role": "assistant", "content": "Nice", "has_answer": False},
                    ],
                ],
                "answer_session_ids": ["session-b"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lme.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            value = prepare_longmemeval(source)

        episode = value["episodes"][0]
        question = episode["questions"][0]
        self.assertEqual(question["metadata"]["answer_session_ids"], ["session-b"])
        self.assertEqual(
            question["metadata"]["evidence_refs"],
            [
                {
                    "source_id": "session-b:turn-0",
                    "parent_source_id": "session-b",
                    "memory_id": "session-b",
                    "char_start": 0,
                    "char_end": 21,
                    "kind": "supporting",
                    "provenance": "upstream",
                }
            ],
        )
        by_id = {memory["id"]: memory for memory in episode["memories"]}
        self.assertEqual(by_id["session-b"]["metadata"]["answer_turn_indices"], [0])
        audit = audit_dataset(value)
        self.assertEqual(audit["question_coverage"], 1.0)
        self.assertEqual(audit["invalid_memory_refs"], 0)

    def test_longmemeval_marks_abstention_locations_as_negative_context(self) -> None:
        rows = [
            {
                "question_id": "lme-abs_abs",
                "question_type": "single-session-user",
                "question": "What hamster did I mention?",
                "answer": "You did not mention a hamster.",
                "haystack_session_ids": ["related-session"],
                "haystack_sessions": [
                    [{"role": "user", "content": "I have a cat", "has_answer": False}]
                ],
                "answer_session_ids": ["related-session"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "lme.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            value = prepare_longmemeval(source)

        question = value["episodes"][0]["questions"][0]
        self.assertTrue(question["metadata"]["is_abstention"])
        self.assertEqual(question["metadata"]["evidence_refs"][0]["kind"], "negative")

    def test_hotpot_restores_sentence_level_supporting_facts(self) -> None:
        rows = [
            {
                "_id": "hp-1",
                "question": "Where was Ada born?",
                "answer": "London",
                "type": "bridge",
                "level": "easy",
                "supporting_facts": [["Ada", 1]],
                "context": [
                    ["Ada", ["Ada wrote notes.", "Ada was born in London."]],
                    ["Noise", ["This is irrelevant."]],
                ],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "hotpot.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            value = prepare_hotpotqa_source(source)

        episode = value["episodes"][0]
        ref = episode["questions"][0]["metadata"]["evidence_refs"][0]
        self.assertEqual(ref["source_id"], "Ada::sent-1")
        memory = next(item for item in episode["memories"] if item["id"] == ref["memory_id"])
        self.assertEqual(
            memory["text"][ref["char_start"] : ref["char_end"]],
            "Ada was born in London.",
        )
        audit = audit_dataset(value)
        self.assertEqual(audit["question_coverage"], 1.0)

    def test_hotpot_keeps_malformed_upstream_sentence_as_paragraph_ref(self) -> None:
        rows = [
            {
                "_id": "hp-bad",
                "question": "Broken annotation?",
                "answer": "yes",
                "supporting_facts": [["Only", 902]],
                "context": [["Only", ["One sentence."]]],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "hotpot.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            value = prepare_hotpotqa_source(source)

        ref = value["episodes"][0]["questions"][0]["metadata"]["evidence_refs"][0]
        self.assertEqual(ref["source_id"], "Only::sent-902")
        self.assertEqual(ref["granularity"], "paragraph")
        self.assertEqual(ref["provenance"], "upstream_malformed")
        self.assertEqual(audit_dataset(value)["unresolved_native_ids"], 0)

    def test_hotpot_shared_uses_one_corpus_and_remaps_deduplicated_evidence(self) -> None:
        rows = [
            {
                "_id": f"hp-{index}",
                "question": f"Question {index}?",
                "answer": "shared answer",
                "supporting_facts": [["Shared", 0]],
                "context": [
                    ["Shared", ["The shared supporting paragraph."]],
                    [f"Noise {index}", [f"Distractor {index}."]],
                ],
            }
            for index in range(2)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "hotpot.json"
            normalized = root / "hotpotqa-source.json"
            raw.write_text(json.dumps(rows), encoding="utf-8")
            normalized.write_text(
                json.dumps(prepare_hotpotqa_source(raw)), encoding="utf-8"
            )
            value = prepare_hotpotqa_shared(normalized, question_count=2, seed=42)

        self.assertEqual(len(value["episodes"]), 1)
        episode = value["episodes"][0]
        self.assertEqual(len(episode["questions"]), 2)
        self.assertEqual(len(episode["memories"]), 3)
        shared_ids = {
            question["metadata"]["evidence_refs"][0]["memory_id"]
            for question in episode["questions"]
        }
        self.assertEqual(len(shared_ids), 1)
        self.assertTrue(
            all(
                question["judge"]["type"] == "hotpotqa_llm"
                for question in episode["questions"]
            )
        )


if __name__ == "__main__":
    unittest.main()
