from __future__ import annotations

import unittest

from memseeker.src.prompt_block import (
    SEARCH_PHASE_STATE,
    SUMMARY_PHASE_STATE,
    build_phase_system_prompt,
)


class ControllerPromptTests(unittest.TestCase):
    def test_action_rules_live_under_each_phase_state(self) -> None:
        self.assertIn("parallel tool calls", SEARCH_PHASE_STATE)
        self.assertIn("`bash` already starts in `/memory`", SEARCH_PHASE_STATE)
        self.assertIn("never run `cd /memory`", SEARCH_PHASE_STATE)
        self.assertIn("Use `write_file` to replace the complete file", SUMMARY_PHASE_STATE)
        self.assertNotIn("apply_patch", SUMMARY_PHASE_STATE)
        self.assertIn("Keep each item short and concise.", SUMMARY_PHASE_STATE)
        self.assertNotIn("`summarize`", SUMMARY_PHASE_STATE)
        self.assertNotIn("exhausted", SUMMARY_PHASE_STATE + SEARCH_PHASE_STATE)
        self.assertIn("L2", SEARCH_PHASE_STATE)
        self.assertIn("at least one `(Rn.n)` citation", SUMMARY_PHASE_STATE)
        self.assertNotIn("at least one `[Rn]` citation", SUMMARY_PHASE_STATE)
        self.assertIn("citation ranges", SUMMARY_PHASE_STATE)
        self.assertIn("unexamined-reference inventories", SUMMARY_PHASE_STATE)
        self.assertIn("use contiguous numbering", SUMMARY_PHASE_STATE)
        self.assertIn("{max_item_chars} characters", SUMMARY_PHASE_STATE)
        search = build_phase_system_prompt(phase="search", iteration=3)
        summary = build_phase_system_prompt(phase="summary", iteration=3)
        self.assertIn("phase: search", search)
        self.assertIn("phase: summary", summary)
        self.assertNotIn("Previous step", search)
        self.assertNotIn("Previous step", summary)

    def test_corpus_protocol_forbids_layout_probing(self) -> None:
        search = build_phase_system_prompt(phase="search", iteration=1)
        self.assertIn("citation-label", search)
        self.assertIn("do not provide question evidence", search)

    def test_claim_peaks_are_described_as_prior_derived_evidence(self) -> None:
        search = build_phase_system_prompt(phase="search", iteration=1)
        self.assertIn("Claims", search)
        self.assertIn("<raw>...</raw>", search)
        self.assertIn("causally prior query", search)
        self.assertIn("derived, provenance-grounded evidence", search)
        self.assertIn("preserve its raw-record citations", search)


if __name__ == "__main__":
    unittest.main()
