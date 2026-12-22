import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import revisit_prepopulate as runner


class PrepopulationTest(unittest.TestCase):
    def test_skips_smoke_sanitizes_memories_and_persists_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "experiment/revisit").mkdir(parents=True)
            (root / "bench/data").mkdir(parents=True)
            episodes = [
                {
                    "episode_id": str(i),
                    "metadata": {"source_benchmark": str(i % 4)},
                    "memories": [
                        {
                            "id": "m",
                            "text": "source",
                            "created_at": "2000-01-01",
                            "gold": "must not pass",
                        }
                    ],
                }
                for i in range(8)
            ]
            (root / "bench/data/controlled-revisit.json").write_text(
                json.dumps({"episodes": episodes})
            )
            bodies = []
            guard = threading.Lock()

            class Response:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {"ok": True, "population_cache_reused": False}

            class Session:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    pass

                def post(self, url, *, json, timeout):
                    with guard:
                        bodies.append(json)
                    return Response()

            with patch.object(runner, "ROOT", root), patch.object(
                runner.requests, "Session", Session
            ), patch(
                "sys.argv", ["prepopulate", "--system", "amem", "--parallel", "2"]
            ):
                runner.main()
            self.assertEqual(
                {b["episode_id"] for b in bodies},
                {f"controlled-revisit:{i}" for i in range(4, 8)},
            )
            for body in bodies:
                self.assertEqual(body["metadata"], {"benchmark": "controlled-revisit"})
                self.assertNotIn("gold", body["memories"][0])
            state = json.loads(
                (root / "experiment/revisit/amem-prepopulate-queue-state.json").read_text()
            )
            self.assertEqual(state["status"], "complete")
            self.assertEqual(len(state["completed"]), 4)
            self.assertEqual(state["active"], [])
