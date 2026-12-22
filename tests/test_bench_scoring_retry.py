from __future__ import annotations

import unittest

from bench.scoring import score_one


class MemoraJudgeRetryTests(unittest.TestCase):
    def test_unparseable_atomic_verdict_is_retried(self) -> None:
        class Judge:
            def __init__(self) -> None:
                self.outputs = iter(
                    [
                        "抱歉，我无法回答这个问题。",
                        '{"answer":"yes","confidence":1.0,"explanation":"match"}',
                    ]
                )
                self.calls = 0

            def complete(self, **kwargs):
                self.calls += 1
                return next(self.outputs)

        judge = Judge()
        result = score_one(
            benchmark="memora",
            item={
                "question": "Recommend a movie",
                "judge": {
                    "type": "memora_official",
                    "evaluation_questions": [
                        {
                            "evaluation_question": "Does it match the preference?",
                            "expected_answer": "yes",
                        }
                    ],
                },
            },
            prediction="A fitting movie",
            episode_metadata={},
            judge_model=judge,
        )

        self.assertEqual(result["score"], 1.0)
        self.assertEqual(judge.calls, 2)
        self.assertEqual(len(result["judge_raw"]), 1)

    def test_unparseable_atomic_verdict_retry_is_bounded(self) -> None:
        class Judge:
            calls = 0

            def complete(self, **kwargs):
                self.calls += 1
                return "抱歉，我无法回答这个问题。"

        judge = Judge()
        with self.assertRaisesRegex(ValueError, "cannot parse yes/no"):
            score_one(
                benchmark="memora",
                item={
                    "question": "Recommend a movie",
                    "judge": {
                        "type": "memora_official",
                        "evaluation_questions": [
                            {
                                "evaluation_question": "Does it match the preference?",
                                "expected_answer": "yes",
                            }
                        ],
                    },
                },
                prediction="A fitting movie",
                episode_metadata={},
                judge_model=judge,
            )

        self.assertEqual(judge.calls, 3)


if __name__ == "__main__":
    unittest.main()
