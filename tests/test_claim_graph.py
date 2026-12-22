from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from memseeker.src.claim_graph import (
    GRAPH_FORMAT,
    ClaimGraphStore,
    build_claims_from_trajectory,
    populate_claim_graph,
)
from memseeker.src.het_retrieval import (
    HETRetrievalResult,
    HierarchicalEvidenceTreeMemory,
)
from memseeker.src.speculative import run_speculative_retrieval


class _FixedRanker:
    def __init__(self, lines: list[int]) -> None:
        self.lines = lines

    def search(self, query: str, topk: int = 10) -> list[dict]:
        del query
        return [
            {"line": line, "contents": f"claim {line}", "score": 1.0 / rank}
            for rank, line in enumerate(self.lines[:topk], start=1)
        ]


def _trajectory() -> dict:
    return {
        "id": "task-alice",
        "corpus_id": "demo::alice",
        "benchmark": "demo",
        "question": "When did Alice go?",
        "finish_reason": "terminate",
        "steps": [
            {
                "type": "summary_commit",
                "iteration": 1,
                "payload": {
                    "l0": {
                        "known": [
                            "[K1] Alice went to the cinema (R1.1, R2.1)"
                        ]
                    }
                },
            },
            {
                "type": "summary_commit",
                "iteration": 2,
                "payload": {
                    "l0": {
                        "known": [
                            "[K1] Alice went to the cinema this morning "
                            "(R1.1, R2.1, R4.2)"
                        ]
                    }
                },
            },
        ],
    }


class ClaimGraphTests(unittest.TestCase):
    def test_explicit_id_builds_one_two_level_het_lineage(self) -> None:
        result = build_claims_from_trajectory(_trajectory(), trajectory_order=7)

        self.assertEqual(len(result.claims), 2)
        first, peak = result.claims
        self.assertFalse(first.active)
        self.assertTrue(peak.active)
        self.assertEqual((first.logical_id, peak.logical_id), ("K1", "K1"))
        self.assertEqual((first.level, peak.level), (1, 2))
        self.assertEqual(first.refs, ("R1.1", "R2.1"))
        self.assertEqual(peak.refs, ("R1.1", "R2.1", "R4.2"))
        self.assertEqual(peak.introduced_refs, ("R4.2",))
        self.assertEqual(len(result.claim_edges), 1)
        self.assertEqual(result.claim_edges[0].src, peak.claim_id)
        self.assertEqual(result.claim_edges[0].dst, first.claim_id)
        self.assertEqual(
            [(edge.src, edge.dst) for edge in result.record_edges],
            [
                (first.claim_id, "R1.1"),
                (first.claim_id, "R2.1"),
                (peak.claim_id, "R4.2"),
            ],
        )

    def test_removed_reference_is_kept_in_snapshot_delta_not_inherited(self) -> None:
        trajectory = _trajectory()
        trajectory["steps"].append(
            {
                "type": "summary_commit",
                "iteration": 3,
                "payload": {
                    "l0": {
                        "known": [
                            "[K1] Alice went to the cinema this morning "
                            "(R2.1, R4.2)"
                        ]
                    }
                },
            }
        )

        result = build_claims_from_trajectory(trajectory)
        peak = next(claim for claim in result.claims if claim.active)

        self.assertEqual(peak.refs, ("R2.1", "R4.2"))
        self.assertEqual(peak.introduced_refs, ())
        self.assertEqual(peak.removed_refs, ("R1.1",))
        self.assertEqual(peak.level, 3)

    def test_changed_explicit_id_starts_a_new_lineage(self) -> None:
        trajectory = _trajectory()
        trajectory["steps"][-1]["payload"]["l0"]["known"][0] = (
            "[K2] Alice went to the cinema (R1.1, R2.1)"
        )

        result = build_claims_from_trajectory(trajectory)

        self.assertEqual([claim.logical_id for claim in result.claims], ["K1", "K2"])
        self.assertEqual(len(result.claim_edges), 0)
        self.assertEqual(result.claims[-1].level, 1)

    def test_legacy_singleton_rewrite_does_not_change_retrieval_peak(self) -> None:
        trajectory = _trajectory()
        for step in trajectory["steps"]:
            known = step["payload"]["l0"]["known"][0]
            step["payload"]["l0"]["known"][0] = known.replace("[K1] ", "")

        result = build_claims_from_trajectory(trajectory)

        self.assertEqual(len(result.claim_edges), 1)
        self.assertEqual(result.claims[-1].identity_method, "legacy_citation")
        self.assertEqual(
            [claim.text for claim in result.claims if claim.retrievable],
            ["Alice went to the cinema this morning (R1.1, R2.1, R4.2)"],
        )

    def test_populated_store_indexes_only_grounded_peaks(self) -> None:
        trajectory = _trajectory()
        trajectory["steps"][-1]["payload"]["l0"]["known"].append(
            "[K2] unsupported planning note"
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "trajectories.jsonl"
            source.write_text(json.dumps(trajectory) + "\n", encoding="utf-8")
            root = Path(tmp) / "claims"

            summary = populate_claim_graph(source, root)
            store = ClaimGraphStore(root, "demo::alice")

            self.assertEqual(summary["totals"]["trajectories"], 1)
            self.assertEqual(summary["format"], GRAPH_FORMAT)
            self.assertEqual(summary["design"], "hierarchical_evidence_tree")
            self.assertEqual(len(store.load_claims()), 2)
            self.assertEqual(len(store.load_claims(peaks_only=True)), 1)
            self.assertEqual(
                store.claim_documents()[0]["contents"],
                "Alice went to the cinema this morning (R1.1, R2.1, R4.2)",
            )

    def test_upsert_is_idempotent_and_het_retrieval_is_causal(self) -> None:
        first = _trajectory()
        second = _trajectory()
        second["id"] = "task-alice-later"
        second["question"] = "Which venue was it?"
        second["steps"] = [
            {
                "type": "summary_commit",
                "iteration": 1,
                "payload": {
                    "l0": {
                        "known": ["[K1] The venue was the Odeon (R5.1, R6.1)"]
                    }
                },
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            store = ClaimGraphStore(tmp, "demo::alice")
            store.upsert_trajectory(first, trajectory_order=0)
            store.upsert_trajectory(second, trajectory_order=1)
            store.upsert_trajectory(second, trajectory_order=1)

            self.assertEqual(len(store.load_claims()), 3)
            memory = HierarchicalEvidenceTreeMemory(
                graph_root=tmp,
                corpus_id="demo::alice",
                embedding_base_urls=(),
                claim_bm25=_FixedRanker([1, 2]),
                claim_embedding=_FixedRanker([1, 2]),
            )
            before_second = memory.retrieve(
                "When did Alice go?",
                topk=8,
                before_trajectory_order=1,
            )
            all_prior = memory.retrieve("venue", topk=8)

        self.assertEqual(len(before_second.claim_hits), 1)
        self.assertEqual(before_second.claim_hits[0]["provenance"]["trajectory_order"], 0)
        self.assertEqual(len(all_prior.claim_hits), 2)
        self.assertTrue(all_prior.render().startswith("## Claims\n"))
        self.assertIn("The venue was the Odeon (R5.1, R6.1)", all_prior.render())

    def test_speculative_retrieval_combines_raw_and_het_claim_peaks(self) -> None:
        class RawRuntime:
            def execute_controller_search(self, **_: object) -> dict:
                return {
                    "ok": True,
                    "text_1": "[R1.1] raw evidence",
                    "n_returned": 1,
                    "ref_ids": ["1.1"],
                }

        class HETRuntime:
            def retrieve(self, *_: object, **__: object) -> HETRetrievalResult:
                return HETRetrievalResult(
                    query="question",
                    claim_hits=(
                        {
                            "claim_id": "C:one",
                            "text": "derived fact (R2.1)",
                            "refs_snapshot": ["R2.1"],
                        },
                    ),
                )

        result = run_speculative_retrieval(
            runtime=RawRuntime(),
            question="question",
            het_retriever=HETRuntime(),
            het_topk=8,
        )

        self.assertTrue(result.used)
        self.assertTrue(result.het_used)
        self.assertEqual(result.het["n_returned"], 1)
        self.assertIn("[R1.1] raw evidence", result.rendered_result)
        self.assertEqual(
            result.rendered_result,
            "## Claims\nderived fact (R2.1)\n\n## Raw records\n<raw>\n[R1.1] raw evidence\n</raw>",
        )

    def test_het_failure_degrades_to_raw_speculative_retrieval(self) -> None:
        class RawRuntime:
            def execute_controller_search(self, **_: object) -> dict:
                return {
                    "ok": True,
                    "text_1": "[R1.1] raw evidence",
                    "n_returned": 1,
                }

        class BrokenHET:
            def retrieve(self, *_: object, **__: object) -> object:
                raise RuntimeError("broken index")

        result = run_speculative_retrieval(
            runtime=RawRuntime(),
            question="question",
            het_retriever=BrokenHET(),
        )

        self.assertTrue(result.used)
        self.assertFalse(result.het_used)
        self.assertIn("broken index", result.het_error)
        self.assertIn("[R1.1] raw evidence", result.rendered_result)


if __name__ == "__main__":
    unittest.main()
