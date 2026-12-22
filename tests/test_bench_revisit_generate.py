from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bench.query_dedup import QueryRecord, SemanticQueryDeduplicator
from bench.revisit import build_evidence_atoms, build_raw_nodes, revisit_metrics
from bench.revisit_generate import (
    assignment_tasks,
    duplicate_examples,
    generation_prompt,
    latest_task_rows,
    merge_verified_questions,
    RevisitQuestionGenerator,
    repair_stalled_evidence,
    seed_deduplicator,
    structurally_valid,
)


class _FixedEmbedder:
    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors[text] for text in texts]


class _DedupJudge:
    def __init__(self, labels: dict[tuple[str, str], str]) -> None:
        self.labels = labels
        self.calls = 0

    def complete(self, *, prompt: str, **_: object) -> str:
        self.calls += 1
        for pair, label in self.labels.items():
            if pair[0] in prompt and pair[1] in prompt:
                return json.dumps({"label": label, "reason": "test verdict"})
        raise AssertionError(f"unexpected dedup prompt: {prompt}")


class _GeneratorModel:
    def __init__(self, role: str) -> None:
        self.role = role
        self.last_usage = {}
        self.last_latency_s = 0.0

    def complete(self, *, prompt: str, system: str = "", **_: object) -> str:
        if self.role == "flash":
            return json.dumps(
                {
                    "question": "What object was moved?",
                    "answer": "Baba",
                    "hard_negative": "the flag",
                    "reasoning_type": "single-hop factual",
                    "used_evidence_ids": ["A1"],
                    "answer_support": "Baba was moved.",
                }
            )
        if "validate a generated" in system:
            return json.dumps(
                {
                    "accepted": True,
                    "answer": "Baba",
                    "required_evidence_ids": ["A1"],
                    "reason": "supported",
                    "hard_negative_is_wrong": True,
                }
            )
        return "yes" if "Predicted Answer: Baba" in prompt else "no"


class _AMAQuestionGenerator(RevisitQuestionGenerator):
    def __init__(self) -> None:
        super().__init__(max_attempts=1)
        self.models = (_GeneratorModel("flash"), _GeneratorModel("pro"))

    def _models(self):  # type: ignore[override]
        return self.models


class RevisitGenerateTests(unittest.TestCase):
    def test_evidence_repair_replaces_shared_group_without_changing_metrics(self) -> None:
        episode = {
            "episode_id": "source",
            "memories": [
                {
                    "id": "m1",
                    "text": " ".join(
                        f"Fact {index} names object {index} and place {index}."
                        for index in range(200)
                    ),
                }
            ],
            "questions": [],
        }
        nodes, _ = build_raw_nodes(episode)
        atoms = build_evidence_atoms(nodes)
        old = next(atom for atom in atoms if len(atom.text.split()) >= 20)
        evidence_sets = [[old.atom_id], [old.atom_id]]
        windows = max(atom.window_id for atom in atoms) + 1
        realized = revisit_metrics(
            evidence_sets,
            {atom.atom_id: atom.window_id for atom in atoms},
            num_windows=windows,
            unit_parents={atom.atom_id: atom.raw_node_id for atom in atoms},
        )
        assignment = {
            "benchmark": "lme",
            "source_episode_id": "source",
            "windows_5k": windows,
            "realized": realized,
            "question_slots": [
                {"slot_id": "q001", "evidence_atom_ids": [old.atom_id]},
                {"slot_id": "q002", "evidence_atom_ids": [old.atom_id]},
            ],
            "selected_evidence_atoms": [old.as_dict(include_text=True)],
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "data"
            assignment_dir = root / "assignments"
            data_root.mkdir()
            assignment_dir.mkdir()
            (data_root / "longmemeval.json").write_text(
                json.dumps({"benchmark": "lme", "episodes": [episode]}),
                encoding="utf-8",
            )
            assignment_path = assignment_dir / "001-lme-cell-high.json"
            assignment_path.write_text(json.dumps(assignment), encoding="utf-8")
            generated_path = root / "lme.jsonl"
            generated_path.write_text("", encoding="utf-8")

            changes = repair_stalled_evidence(
                assignment_dir=assignment_dir,
                generated_path=generated_path,
                benchmark="lme",
                data_root=data_root,
                task_ids=["001-lme-cell-high:q002"],
            )
            repaired = json.loads(assignment_path.read_text(encoding="utf-8"))

        self.assertEqual(len(changes), 2)
        repaired_ids = [
            slot["evidence_atom_ids"][0] for slot in repaired["question_slots"]
        ]
        self.assertEqual(len(set(repaired_ids)), 1)
        self.assertNotEqual(repaired_ids[0], old.atom_id)
        self.assertEqual(
            repaired["realized"]["concentration"], realized["concentration"]
        )
        self.assertEqual(
            repaired["realized"]["evidence_overlap"],
            realized["evidence_overlap"],
        )

    def test_ama_native_yes_no_gate_accepts_oracle_and_rejects_negative(self) -> None:
        result = _AMAQuestionGenerator().generate(
            {"benchmark": "ama"},
            {"slot_id": "q001", "evidence_atom_ids": ["A1"]},
            {"A1": {"text": "At Step 4, Baba was moved one tile up."}},
        )

        self.assertEqual(result["status"], "verified")
        gate = result["attempts"][-1]["llm_judge_gate"]
        self.assertEqual(gate["judge_type"], "ama_official")
        self.assertEqual(gate["oracle_label"], "CORRECT")
        self.assertEqual(gate["hard_negative_label"], "WRONG")

    def test_merge_replaces_only_generated_scaffold_question(self) -> None:
        assignment = {
            "question_source": "mixed",
            "source_episode_id": "episode",
            "selected_evidence_atoms": [{"atom_id": "A1", "text": "fact"}],
            "question_slots": [
                {
                    "slot_id": "q002",
                    "question_id": "question-2",
                    "evidence_atom_ids": ["A1"],
                    "generation_required": True,
                }
            ],
        }
        dataset = {
            "episodes": [
                {
                    "episode_id": "episode",
                    "questions": [
                        {
                            "idx": "question-1",
                            "question": "Native?",
                            "gold_answers": ["Native"],
                            "metadata": {"generation_required": False},
                        },
                        {
                            "idx": "question-2",
                            "question": "Placeholder?",
                            "gold_answers": ["Old"],
                            "metadata": {
                                "generation_required": True,
                                "evidence_refs": [{"memory_id": "m1"}],
                            },
                        },
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "001-hotpot-cell-high.json"
            path.write_text(json.dumps(assignment), encoding="utf-8")
            merged = merge_verified_questions(
                dataset,
                [path],
                [
                    {
                        "task_id": "001-hotpot-cell-high:q002",
                        "status": "verified",
                        "question": "Generated?",
                        "answer": "New",
                        "hard_negative": "Wrong",
                        "reasoning_type": "comparison",
                        "evidence_atom_ids": ["A1"],
                    }
                ],
            )

        native, generated = merged["episodes"][0]["questions"]
        self.assertEqual(native["question"], "Native?")
        self.assertEqual(generated["question"], "Generated?")
        self.assertEqual(generated["gold_answers"], ["New"])
        self.assertEqual(generated["metadata"]["evidence_refs"], [{"memory_id": "m1"}])
        self.assertTrue(generated["metadata"]["generated_variant"])
        self.assertEqual(merged["generation"]["total_questions"], 2)

    def test_duplicate_examples_are_restored_from_refill_history(self) -> None:
        examples = duplicate_examples(
            {
                "refill_history": [
                    {
                        "status": "semantic_duplicate",
                        "question": "What is Alpha's author?",
                        "semantic_dedup_gate": {
                            "duplicate_question": "Who wrote Alpha?"
                        },
                    },
                    {
                        "status": "unresolved",
                        "generation_attempts": [
                            {
                                "reason": "superficial paraphrase",
                                "candidate_question": "Name Alpha's writer.",
                            }
                        ],
                    },
                ]
            }
        )

        self.assertEqual(
            examples,
            ["What is Alpha's author?", "Who wrote Alpha?", "Name Alpha's writer."],
        )

    def test_generation_prompt_includes_duplicate_negative_examples(self) -> None:
        prompt = generation_prompt(
            {"benchmark": "hotpot"},
            {
                "slot_id": "q002",
                "evidence_atom_ids": ["A1"],
                "seed_question": "Who wrote Alpha?",
            },
            {"A1": {"text": "Alpha was written by Ada."}},
            avoid_questions=["What is Alpha's author?"],
        )

        self.assertIn("REJECTED NEAR-DUPLICATE QUERIES", prompt)
        self.assertIn("What is Alpha's author?", prompt)
        self.assertIn("narrower or broader qualifiers", prompt)

    def test_embedding_only_retrieves_and_llm_decides_duplicate(self) -> None:
        embedder = _FixedEmbedder(
            {
                "Who wrote Alpha?": [1.0, 0.0],
                "What is Alpha's author?": [0.99, 0.01],
                "Where was Beta published?": [0.0, 1.0],
            }
        )
        judge = _DedupJudge(
            {("Who wrote Alpha?", "What is Alpha's author?"): "DUPLICATE"}
        )
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.8
        )
        gate.seed_episode(
            "episode",
            [QueryRecord("q1", "Who wrote Alpha?", "Ada")],
        )

        distinct = gate.check_and_commit(
            "episode", QueryRecord("q2", "Where was Beta published?", "Paris")
        )
        duplicate = gate.check_and_commit(
            "episode", QueryRecord("q3", "What is Alpha's author?", "Ada")
        )

        self.assertTrue(distinct["accepted"])
        self.assertEqual(distinct["embedding_candidates"], 0)
        self.assertFalse(duplicate["accepted"])
        self.assertEqual(duplicate["duplicate_of"], "q1")
        self.assertEqual(judge.calls, 1)

    def test_similar_questions_can_be_llm_distinct(self) -> None:
        embedder = _FixedEmbedder(
            {
                "Who wrote Alpha?": [1.0, 0.0],
                "Where was Alpha's writer born?": [0.98, 0.02],
            }
        )
        judge = _DedupJudge(
            {("Who wrote Alpha?", "Where was Alpha's writer born?"): "DISTINCT"}
        )
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.8
        )
        gate.seed_episode(
            "episode",
            [QueryRecord("q1", "Who wrote Alpha?", "Ada")],
        )

        result = gate.check_and_commit(
            "episode",
            QueryRecord("q2", "Where was Alpha's writer born?", "London"),
        )

        self.assertTrue(result["accepted"])
        self.assertEqual(result["comparisons"][0]["label"], "DISTINCT")

    def test_seed_audit_detects_preexisting_duplicate(self) -> None:
        embedder = _FixedEmbedder(
            {
                "Who wrote Alpha?": [1.0, 0.0],
                "What is Alpha's author?": [0.99, 0.01],
            }
        )
        judge = _DedupJudge(
            {("Who wrote Alpha?", "What is Alpha's author?"): "DUPLICATE"}
        )
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.75
        )
        gate.seed_episode(
            "episode",
            [
                QueryRecord("q1", "Who wrote Alpha?", "Ada"),
                QueryRecord("q2", "What is Alpha's author?", "Ada"),
            ],
        )

        audit = gate.audit_episode("episode")

        self.assertEqual(len(audit["duplicates"]), 1)
        self.assertEqual(audit["duplicates"][0]["candidate_record_id"], "q2")

    def test_batch_filter_is_joint_and_deterministic(self) -> None:
        embedder = _FixedEmbedder(
            {
                "Unrelated native": [1.0, 0.0],
                "Who wrote Alpha?": [0.0, 1.0],
                "What is Alpha's author?": [0.01, 0.99],
            }
        )
        judge = _DedupJudge(
            {("Who wrote Alpha?", "What is Alpha's author?"): "DUPLICATE"}
        )
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.75
        )
        gate.seed_episode(
            "episode", [QueryRecord("native", "Unrelated native", "N/A")]
        )

        decisions = gate.filter_batch(
            "episode",
            [
                QueryRecord("q3", "What is Alpha's author?", "Ada"),
                QueryRecord("q2", "Who wrote Alpha?", "Ada"),
            ],
        )

        self.assertTrue(decisions["q2"]["accepted"])
        self.assertFalse(decisions["q3"]["accepted"])
        self.assertEqual(decisions["q3"]["duplicate_of"], "q2")

    def test_resume_uses_latest_status_and_requeues_duplicate(self) -> None:
        self.assertEqual(
            latest_task_rows(
                [
                    {"task_id": "q2", "status": "verified"},
                    {"task_id": "q2", "status": "unresolved"},
                ]
            )["q2"]["status"],
            "unresolved",
        )
        assignment = {
            "source_episode_id": "episode",
            "fixed_questions": [
                {
                    "idx": "q1",
                    "question": "Who wrote Alpha?",
                    "gold_answers": ["Ada"],
                }
            ],
        }
        embedder = _FixedEmbedder(
            {
                "Who wrote Alpha?": [1.0, 0.0],
                "What is Alpha's author?": [0.99, 0.01],
            }
        )
        judge = _DedupJudge(
            {("Who wrote Alpha?", "What is Alpha's author?"): "DUPLICATE"}
        )
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.75
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.json"
            path.write_text(json.dumps(assignment), encoding="utf-8")
            invalidated = seed_deduplicator(
                gate,
                [path],
                [
                    {
                        "task_id": "q2",
                        "assignment_file": path.name,
                        "source_episode_id": "episode",
                        "status": "verified",
                        "question": "What is Alpha's author?",
                        "answer": "Ada",
                    }
                ],
            )

        self.assertIn("q2", invalidated)
        self.assertEqual(invalidated["q2"]["duplicate_of"], "native:q1")

    def test_trusted_resume_gate_restores_index_without_rejudging(self) -> None:
        assignment = {"source_episode_id": "episode", "question_slots": []}
        embedder = _FixedEmbedder({"Who wrote Alpha?": [1.0, 0.0]})
        judge = _DedupJudge({})
        gate = SemanticQueryDeduplicator(
            embedder=embedder, judge=judge, threshold=0.75
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.json"
            path.write_text(json.dumps(assignment), encoding="utf-8")
            invalidated = seed_deduplicator(
                gate,
                [path],
                [
                    {
                        "task_id": "q1",
                        "assignment_file": path.name,
                        "status": "verified",
                        "question": "Who wrote Alpha?",
                        "answer": "Ada",
                        "semantic_dedup_gate": {"accepted": True},
                    }
                ],
            )

        self.assertEqual(invalidated, {})
        self.assertEqual(judge.calls, 0)

    def test_structural_validation_enforces_frozen_evidence(self) -> None:
        candidate = {
            "question": "What did the person buy after moving?",
            "answer": "A bicycle",
            "hard_negative": "A car",
            "used_evidence_ids": ["R1.1:A1", "R2.1:A1"],
        }
        self.assertEqual(
            structurally_valid(candidate, ["R1.1:A1", "R2.1:A1"]),
            (True, ""),
        )
        candidate["used_evidence_ids"] = ["R1.1:A1"]
        valid, reason = structurally_valid(
            candidate, ["R1.1:A1", "R2.1:A1"]
        )
        self.assertFalse(valid)
        self.assertIn("fixed assignment", reason)

        candidate["used_evidence_ids"] = ["R1.1:A1", "R2.1:A1"]
        candidate["question"] = "According to the provided text, what was bought?"
        valid, reason = structurally_valid(
            candidate, ["R1.1:A1", "R2.1:A1"]
        )
        self.assertFalse(valid)
        self.assertIn("benchmark-context", reason)

    def test_assignment_tasks_rejects_missing_atom_text(self) -> None:
        value = {
            "question_source": "generated",
            "selected_evidence_atoms": [
                {"atom_id": "R1.1:A1", "text": "known fact"}
            ],
            "question_slots": [
                {
                    "slot_id": "q001",
                    "evidence_atom_ids": ["R1.1:A1", "R2.1:A1"],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing evidence atoms"):
                assignment_tasks([path])

    def test_assignment_tasks_skips_regime_review_by_default(self) -> None:
        value = {
            "question_source": "generated",
            "regime_accepted": False,
            "selected_evidence_atoms": [
                {"atom_id": "R1.1:A1", "text": "known fact"}
            ],
            "question_slots": [
                {"slot_id": "q001", "evidence_atom_ids": ["R1.1:A1"]}
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assignment.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            self.assertEqual(assignment_tasks([path]), [])
            self.assertEqual(len(assignment_tasks([path], include_review=True)), 1)


if __name__ == "__main__":
    unittest.main()
