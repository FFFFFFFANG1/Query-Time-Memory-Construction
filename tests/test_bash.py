from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from memseeker.src.tools import ToolRuntime


class _EmptyBM25:
    def search(self, query: str, topk: int = 10) -> list[dict]:
        del query, topk
        return []


class BashToolTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bwrap"), "bwrap is required")
    def test_bash_is_read_only_and_returns_numbered_evidence_and_derived_values(self) -> None:
        docs = [
            {"id": "1", "contents": "first"},
            {"id": "2", "contents": "second value"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            scratch = root / "scratch"
            corpus.mkdir()
            (corpus / "corpus.txt").write_text(
                "[R1] first\n[R2] second value\n", encoding="utf-8"
            )
            runtime = ToolRuntime(
                corpus_dir=corpus,
                scratch_dir=scratch,
                docs=docs,
                bm25=_EmptyBM25(),
            )
            payload = runtime.execute_bash_batch(
                [{"script": "rg -n 'second' corpus.txt; printf 'COUNT=1\\n'"}]
            )[0]
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["text_1"], "[R2] second value")
            self.assertEqual(payload["text_2"], "COUNT=1")
            self.assertEqual(payload["ref_ids"], ["2"])

            rejected = runtime.execute_bash_batch(
                [{"script": "printf bad > corpus.txt"}]
            )[0]
            self.assertFalse(rejected["ok"])
            self.assertEqual(
                (corpus / "corpus.txt").read_text(encoding="utf-8"),
                "[R1] first\n[R2] second value\n",
            )


if __name__ == "__main__":
    unittest.main()
