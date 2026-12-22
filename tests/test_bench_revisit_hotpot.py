from __future__ import annotations

import random
import unittest

from bench.scoring import score_one
from bench.revisit_hotpot import (
    _assign_windows,
    _normalized_concentration,
    _repeat_counts,
)
from bench.scoring import hotpot_answer_metrics, score_one


class RevisitHotpotTests(unittest.TestCase):
    def test_official_hotpot_answer_scoring_needs_no_llm(self) -> None:
        metrics = hotpot_answer_metrics("The Sydney Olympics", "Sydney Olympics")
        self.assertEqual(metrics["exact_match"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        result = score_one(
            benchmark="hotpotqa-shared",
            item={
                "question": "Where?",
                "gold_answers": ["Sydney"],
                "judge": {"type": "hotpotqa_official"},
            },
            prediction="Sydney, Australia",
            episode_metadata={},
            judge_model=None,  # type: ignore[arg-type]
        )
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_repeat_counts_realize_requested_unique_seed_count(self) -> None:
        counts = _repeat_counts(16, 7)
        self.assertEqual(len(counts), 7)
        self.assertEqual(sum(counts), 16)
        self.assertTrue(all(value >= 1 for value in counts))

    def test_window_assignment_covers_low_and_high_concentration(self) -> None:
        counts = _repeat_counts(16, 7)
        assignments, low = _assign_windows(
            counts,
            target=0.10,
            rng=random.Random(42),
            trials=100,
            width=16,
        )
        self.assertLessEqual(abs(low - 0.10), 0.05)
        loads = [0] * 16
        for window, count in zip(assignments, counts):
            loads[window] += count
        self.assertAlmostEqual(low, _normalized_concentration(loads))

        _, high = _assign_windows(
            counts,
            target=0.90,
            rng=random.Random(42),
            trials=100,
            width=4,
        )
        self.assertLessEqual(abs(high - 0.90), 0.10)

    def test_hotpot_llm_judge_keeps_official_diagnostics(self) -> None:
        class Judge:
            def complete(self, **_: object) -> str:
                return '{"label":"CORRECT"}'

        result = score_one(
            benchmark="hotpotqa-shared",
            item={
                "question": "Where was it held?",
                "gold_answers": ["Sydney"],
                "judge": {"type": "hotpotqa_llm"},
            },
            prediction="Sydney, Australia",
            episode_metadata={},
            judge_model=Judge(),  # type: ignore[arg-type]
        )
        self.assertEqual(result["score"], 1.0)
        self.assertAlmostEqual(result["f1"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
