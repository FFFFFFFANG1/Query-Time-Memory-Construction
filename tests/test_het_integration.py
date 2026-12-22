from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memseeker.src.agent import AgentResult
from memseeker.src.claim_graph import ClaimGraphStore
from memseeker.src.run import main


class HETRunnerIntegrationTests(unittest.TestCase):
    def test_runner_commits_each_answer_before_next_query(self) -> None:
        class FakeAgent:
            def __init__(self, config: object) -> None:
                self.config = config
                self.calls = 0

            def run(
                self,
                question: str,
                corpus_dir: str | Path,
                **kwargs: object,
            ) -> AgentResult:
                del corpus_dir
                corpus_id = str(kwargs["corpus_id"])
                order = int(kwargs["trajectory_order"])
                peaks = ClaimGraphStore(
                    self.config.resolved_het_root(), corpus_id
                ).load_claims(peaks_only=True)
                self.assert_visible_order(peaks, order)
                self.calls += 1
                known = f"[K1] learned from query {order} (R1.1, R2.1)"
                return AgentResult(
                    question=question,
                    prediction=f"answer {order}",
                    finish_reason="terminate",
                    memory={"known": [known], "gaps": []},
                    l1={"capacity": 10, "refs": [], "records": []},
                    l2=[],
                    budget_used=1,
                    n_bashes=0,
                    n_searches=1,
                    n_file_edits=1,
                    n_turns=1,
                    n_llm_calls=1,
                    llm_time_s=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    context_tokens_max=0,
                    context_tokens_sent=0,
                    het_retrieval_enabled=True,
                    steps=[
                        {
                            "type": "summary_commit",
                            "iteration": 1,
                            "payload": {"l0": {"known": [known]}},
                        }
                    ],
                )

            @staticmethod
            def assert_visible_order(peaks: list[object], order: int) -> None:
                observed = sorted(claim.trajectory_order for claim in peaks)
                expected = list(range(order))
                if observed != expected:
                    raise AssertionError(
                        f"query {order} observed committed orders {observed}, "
                        f"expected {expected}"
                    )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_path = root / "questions.jsonl"
            corpus_dir = root / "corpus"
            corpus_dir.mkdir()
            rows = [
                {
                    "id": f"q{index}",
                    "corpus_id": "demo::shared",
                    "corpus_dir": str(corpus_dir),
                    "question": f"question {index}",
                }
                for index in range(2)
            ]
            input_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            out_dir = root / "output"
            het_root = root / "het"
            with patch("memseeker.src.run.MemSeekerAgent", FakeAgent):
                main(
                    [
                        "--input",
                        str(input_path),
                        "--out_dir",
                        str(out_dir),
                        "--het-retrieval",
                        "--het-root",
                        str(het_root),
                        "--parallel",
                        "1",
                    ]
                )

            peaks = ClaimGraphStore(
                het_root, "demo::shared"
            ).load_claims(peaks_only=True)
            trajectories = [
                json.loads(line)
                for line in (out_dir / "logs" / "trajectories.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(len(peaks), 2)
        self.assertEqual([row["trajectory_order"] for row in trajectories], [0, 1])
        self.assertTrue(all("het_commit" in row for row in trajectories))


if __name__ == "__main__":
    unittest.main()
