from __future__ import annotations

import unittest

from bench.revisit import (
    build_evidence_atoms,
    build_raw_nodes,
    construct_evidence_assignment,
    construct_feasible_generated_assignment,
    map_question_evidence,
    revisit_metrics,
)


class RevisitConstructionTests(unittest.TestCase):
    def test_maps_character_evidence_to_memseeker_raw_node(self) -> None:
        text = "alpha " * 900 + "TARGET FACT" + " omega" * 900
        start = text.index("TARGET FACT")
        episode = {
            "episode_id": "episode-1",
            "memories": [{"id": "memory-1", "text": text}],
            "questions": [],
        }
        question = {
            "idx": "q1",
            "metadata": {
                "evidence_refs": [
                    {
                        "memory_id": "memory-1",
                        "char_start": start,
                        "char_end": start + len("TARGET FACT"),
                        "kind": "supporting",
                    }
                ]
            },
        }
        nodes, _ = build_raw_nodes(episode)
        mapped = map_question_evidence(episode, question, nodes)
        self.assertTrue(mapped)
        by_id = {node.node_id: node for node in nodes}
        self.assertIn("TARGET", "".join(by_id[node_id].text for node_id in mapped))
        self.assertIn("FACT", "".join(by_id[node_id].text for node_id in mapped))

    def test_metrics_separate_spatial_concentration_and_exact_reuse(self) -> None:
        windows = {"a": 0, "b": 0, "c": 1, "d": 1}
        concentrated_unique = revisit_metrics(
            [["a"], ["b"]], windows, num_windows=2
        )
        spread_reused = revisit_metrics(
            [["a", "c"], ["a", "c"]], windows, num_windows=2
        )
        self.assertGreater(concentrated_unique["concentration"], 0.9)
        self.assertEqual(concentrated_unique["evidence_overlap"], 0.0)
        self.assertLess(spread_reused["concentration"], 0.1)
        self.assertEqual(spread_reused["evidence_overlap"], 0.5)

    def test_assignment_approaches_independent_targets(self) -> None:
        episode = {
            "episode_id": "episode-2",
            "memories": [
                {"id": f"m{index}", "text": (f"window {index} evidence " * 900)}
                for index in range(8)
            ],
            "questions": [],
        }
        nodes, total = build_raw_nodes(episode)
        atoms = build_evidence_atoms(nodes)
        windows = max(node.window_id for node in nodes) + 1
        value = construct_evidence_assignment(
            atoms,
            question_count=12,
            num_windows=windows,
            concentration="low",
            overlap="high",
            seed=7,
            trials=500,
        )
        realized = value["realized"]
        self.assertEqual(realized["questions"], 12)
        self.assertGreater(realized["evidence_overlap"], 0.35)
        self.assertLess(realized["concentration"], 0.35)
        self.assertGreater(total, 5_000)

    def test_feasible_assignment_increases_arity_when_required(self) -> None:
        episode = {
            "episode_id": "episode-arity",
            "memories": [
                {"id": f"m{index}", "text": (f"window {index} evidence " * 900)}
                for index in range(8)
            ],
            "questions": [],
        }
        nodes, _ = build_raw_nodes(episode)
        atoms = build_evidence_atoms(nodes)
        windows = max(node.window_id for node in nodes) + 1

        value = construct_feasible_generated_assignment(
            atoms,
            question_count=5,
            num_windows=windows,
            concentration="low",
            overlap="high",
            seed=11,
            trials=1_000,
        )

        self.assertGreaterEqual(value["target"]["evidence_arity"], 2)
        self.assertLessEqual(abs(value["realized"]["concentration"] - 0.1), 0.15)
        self.assertLessEqual(abs(value["realized"]["evidence_overlap"] - 0.55), 0.12)


if __name__ == "__main__":
    unittest.main()
