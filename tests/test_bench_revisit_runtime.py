from __future__ import annotations
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from bench.revisit_runtime import (
    memory_source_metadata,
    ordered_questions,
    selection,
    summarize_revisit,
)
from bench.runner import _format_selections, selected_items


def episode(ident, source, count=3):
    ids = [f"{ident}:{i}" for i in range(count)]
    return {
        "episode_id": ident,
        "memories": [],
        "questions": [{"idx": q, "question": q} for q in ids],
        "metadata": {
            "source_benchmark": source,
            "source_episode_id": source,
            "query_orders": {"primary": ids, "robustness_seed_43": ids[::-1]},
        },
    }


class RevisitRuntimeTests(unittest.TestCase):
    def test_memory_source_metadata_keeps_spans_but_drops_gold_hints(self):
        value = episode("a", "lme")
        value["memories"] = [
            {
                "id": "m1",
                "metadata": {
                    "answer_turn_indices": [1],
                    "source_refs": [
                        {
                            "source_id": "turn-1",
                            "message_index": 1,
                            "char_start": 10,
                            "char_end": 20,
                            "has_answer": True,
                            "provenance": "upstream",
                        }
                    ],
                },
            }
        ]
        self.assertEqual(
            memory_source_metadata(value),
            {
                "m1": {
                    "dialogue": True,
                    "source_refs": [
                        {
                            "source_id": "turn-1",
                            "message_index": 1,
                            "char_start": 10,
                            "char_end": 20,
                        }
                    ],
                }
            },
        )

    def test_resume_rejects_different_query_order(self):
        from bench.runner import _validate_reused_row

        with self.assertRaisesRegex(ValueError, "query order"):
            _validate_reused_row(
                {"question": "same", "query_order": "primary"},
                benchmark="controlled-revisit",
                item={"idx": "q", "question": "same"},
                random_sample=False,
                seed=42,
                query_order="robustness_seed_43",
            )

    def test_selection_keeps_whole_episodes_and_executes_declared_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            es = [episode("a", "lme"), episode("b", "lme"), episode("c", "ama", 4)]
            (root / "controlled-revisit.json").write_text(json.dumps({"episodes": es}))
            args = SimpleNamespace(
                data_root=root,
                benchmark=["controlled-revisit"],
                format="subset",
                random=False,
                query_order="robustness_seed_43",
                episode=None,
            )
            stage, selected = _format_selections(args)[0]
            self.assertEqual(len(selected["controlled-revisit"]), 7)
            actual = list(
                selected_items(
                    data_root=root, selection=selected, query_order=args.query_order
                )
            )
            self.assertEqual([q["idx"] for q in actual[0][2]], ["a:2", "a:1", "a:0"])
            args.format = "all"
            self.assertEqual(len(_format_selections(args)), 1)
            self.assertEqual(len(selection(args)["controlled-revisit"]), 10)
            args.random = True
            with self.assertRaises(ValueError):
                selection(args)

    def test_rejects_incomplete_or_duplicate_order(self):
        e = episode("a", "lme")
        e["metadata"]["query_orders"]["primary"] = ["a:0", "a:0", "a:2"]
        with self.assertRaises(ValueError):
            ordered_questions(e, "primary")

    def test_macro_weights_sources_and_clusters_shared_variants(self):
        rows = [
            dict(
                episode_id=e,
                source_benchmark="lme",
                source_episode_id=s,
                cell_id="low-low",
                score=v,
            )
            for e, s, v in [("a", "shared", 1), ("b", "shared", 1), ("c", "other", 0)]
        ]
        summary = summarize_revisit(rows)
        self.assertEqual(summary["source_clusters"], 2)
        self.assertEqual(summary["source_macro_score"], 0.5)
        self.assertAlmostEqual(summary["episode_macro_score"], 2 / 3)


if __name__ == "__main__":
    unittest.main()


class RevisitResumeTests(unittest.TestCase):
    def test_only_episode_prefixes_are_resumable(self):
        from memseeker.src.run import _validate_causal_prefix

        rows = [{"id": f"{e}{i}", "corpus_id": e} for e in ["a", "b"] for i in range(3)]
        _validate_causal_prefix(rows, {"a0", "a1", "b0"})
        with self.assertRaises(ValueError):
            _validate_causal_prefix(rows, {"a0", "a2"})

    def test_journal_recovers_interrupted_commit_without_model_calls(self):
        from unittest.mock import patch
        from memseeker.src.run import main
        from memseeker.src.claim_graph import ClaimGraphStore

        class FakeAgent:
            def __init__(self, config):
                pass

            def run(self, question, corpus_dir, **kwargs):
                payload = {
                    "prediction": "answer",
                    "finish_reason": "terminate",
                    "memory": {"known": ["[K1] fact (R1.1, R2.1)"], "gaps": []},
                    "steps": [
                        {
                            "type": "summary_commit",
                            "iteration": 1,
                            "payload": {"l0": {"known": ["[K1] fact (R1.1, R2.1)"]}},
                        }
                    ],
                }
                return SimpleNamespace(
                    budget_used=1, max_budget=15, to_dict=lambda: payload
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            out = root / "out"
            row = dict(
                id="q0",
                idx="q0",
                corpus_id="corpus",
                corpus_dir=str(root / "corpus"),
                question="question",
                controlled_revisit=True,
                query_order="primary",
                episode_query_order=0,
                source_benchmark="lme",
                source_episode_id="source",
                cell_id="low-low",
            )
            input_path.write_text(json.dumps(row) + "\n")
            argv = [
                "--input",
                str(input_path),
                "--out_dir",
                str(out),
                "--het-retrieval",
                "--resume",
            ]
            with patch("memseeker.src.run.MemSeekerAgent", FakeAgent):
                main(argv)
            # A crash after journal fsync may leave neither downstream record.
            (out / "predictions.jsonl").write_text('{"partial":')
            (out / "logs/trajectories.jsonl").write_text("")
            with patch(
                "memseeker.src.run.MemSeekerAgent",
                side_effect=AssertionError("must not call model"),
            ):
                main(argv)
            recovered = json.loads((out / "predictions.jsonl").read_text())
            self.assertEqual(recovered["id"], "q0")
            self.assertEqual(
                len(
                    ClaimGraphStore(
                        out / "hierarchical-evidence-tree", "corpus"
                    ).load_claims()
                ),
                1,
            )
            self.assertIn(
                "het_commit", json.loads((out / "logs/trajectories.jsonl").read_text())
            )
