import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bench.runner import _evaluate_stage, _score_row
from bench.revisit_runtime import REVISIT


class ScoreCacheTests(unittest.TestCase):
    def exercise(self, mutation=None, prediction="answer"):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            item = {"idx": "q", "question": "question", "gold_answers": ["first"]}
            episode = {
                "episode_id": "e",
                "memories": [],
                "questions": [item],
                "metadata": {
                    "query_orders": {"primary": ["q"]},
                    "source_benchmark": "lme",
                    "source_episode_id": "source",
                    "cell_id": "low-low",
                },
            }
            args = SimpleNamespace(
                data_root=root,
                query_order="primary",
                random=False,
                seed=42,
                fail_fast=False,
                parallel=1,
                answers=root / "predictions.jsonl",
                summary=root / "scores-summary.json",
            )
            model = SimpleNamespace(model="judge", base_url="https://first.test/v1")
            with patch(
                "bench.runner.score_one", return_value={"score": 1.0, "correct": True}
            ) as score:
                row = _score_row(
                    args=args,
                    format_name="full",
                    benchmark=REVISIT,
                    episode=episode,
                    item=item,
                    prediction=str(prediction),
                    judge_model=model,
                )
                score.reset_mock()
                if mutation:
                    mutation(item, model)
                (root / f"{REVISIT}.json").write_text(
                    json.dumps({"episodes": [episode]})
                )
                rows = {(REVISIT, "q"): row}
                predictions = {
                    (REVISIT, "q"): {
                        "prediction": prediction,
                        "question": "question",
                        "query_order": "primary",
                    }
                }
                with (root / "scores.jsonl").open("w") as output:
                    _evaluate_stage(
                        args=args,
                        format_name="full",
                        selection={REVISIT: ["q"]},
                        predictions=predictions,
                        judge_model=model,
                        rows_by_key=rows,
                        output=output,
                        cascade=False,
                    )
                return score.call_count

    def test_unchanged_labels_reuse_cached_judgment(self):
        self.assertEqual(self.exercise(), 0)

    def test_changed_gold_rejudges_identical_prediction(self):
        self.assertEqual(
            self.exercise(lambda item, model: item.update(gold_answers=["corrected"])),
            1,
        )

    def test_changed_judge_model_rejudges(self):
        self.assertEqual(
            self.exercise(lambda item, model: setattr(model, "model", "new-judge")), 1
        )

    def test_changed_judge_endpoint_rejudges(self):
        self.assertEqual(
            self.exercise(
                lambda item, model: setattr(model, "base_url", "https://second.test/v1")
            ),
            1,
        )

    def test_native_none_uses_same_grade_input_on_resume(self):
        self.assertEqual(self.exercise(prediction=None), 0)
