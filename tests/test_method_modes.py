"""Exercise method selection, claim persistence and rendering without API calls."""
import json
from types import SimpleNamespace

import pytest

from memseeker.src.agent import AgentConfig, GeneratedTurn, MemSeekerAgent
from memseeker.src.corpus import prepare_parents
from memseeker.src.het_retrieval import HierarchicalEvidenceTreeMemory
from memseeker.src.het_update import make_store, mention_dates
from memseeker.src.memory import L0Memory
from memseeker.src.modes import KNOWLEDGE, MEMORY, benchmark_mode, het_mode
from memseeker.src.run import main


def test_method_policies():
    for name in ("clbench", "clbench-life", "hotpotqa-shared", "musique"):
        assert benchmark_mode(name) == KNOWLEDGE
    for name in ("ama", "locomo-refined", "longmemeval", "memora", "beam"):
        assert benchmark_mode(name) == MEMORY
    docs = [{"id": "step-a", "contents": "a"}, {"id": "step-b", "contents": "b"}]
    assert prepare_parents(docs, KNOWLEDGE) == docs
    steps = prepare_parents(docs, MEMORY)
    assert [d["id"] for d in steps] == ["s1:m1", "s1:m2"]
    assert steps[1]["metadata"]["source_record"] == "step-b"
    assert AgentConfig(mode=MEMORY).resolved_chunk_config().max_tokens == 716
    assert AgentConfig(mode=KNOWLEDGE).resolved_chunk_config().target_tokens == 1024
    assert AgentConfig(mode=KNOWLEDGE, chunk_target=512).resolved_chunk_config().target_tokens == 512
    with pytest.raises(ValueError):
        L0Memory(het_mode="static").parse("# Known\n1. bad (R1.1, R2.1) (C4-revise)\n# Gaps")


def test_mention_days_are_parent_local():
    docs = prepare_parents([{
        "id": "chat", "created_at": "1:07 pm on 25 February, 2022",
        "messages": [
            {"content": "a"}, {"content": "b", "created_at": "2023/04/28 (Fri) 18:06"},
            {"content": "c", "created_at": "2025-01-02T00:30:00+09:00"},
            {"content": "d", "created_at": "unknown"},
        ],
    }], MEMORY)
    assert mention_dates(["1.2", "R1.1", "2", "3.2", "4", "0", "9"], docs) == {
        "R1": "2022-02-25", "R2": "2023-04-28", "R3": "2025-01-02"
    }


def test_date_recomputed_on_revision_and_absent_if_undated(tmp_path):
    store = make_store(tmp_path, "demo", "temporal")

    def commit(n, known, dates, hits=()):
        row = dict(
            id=str(n), corpus_id="demo", finish_reason="terminate", prediction="done",
            steps=[
                dict(type="retrieval", het={"claim_hits": hits}),
                dict(type="summary_commit", payload=dict(l0={"known": [known]}, mention_dates=dates)),
            ],
        )
        store.upsert_trajectory(row, trajectory_order=n)
        (claim,) = store.load_claims(peaks_only=True)
        return claim, [dict(claim_id=claim.claim_id, citation_id=store.citation_labels()[claim.claim_id])]

    old, hits = commit(0, "fact (R1.2, R2.1)", {"R1": "2024-01-03", "R2": "2024-01-03"})
    assert old.claim_date == "2024-01-03"
    new, hits = commit(1, "new (R2.1, R3.2, C1-revise)", {"R2": "2024-01-03", "R3": "2023-12-04"}, hits)
    assert new.claim_date == "2023-12-04 → 2024-01-03"
    assert store.load_claims(peaks_only=True, before_trajectory_order=1) == [old]
    last, _ = commit(2, "latest (R4.1, R5.1, C2-revise)", {}, hits)
    assert "claim_date" not in last.to_dict()


def test_mixed_run_prompts_dates_claims_and_replay(tmp_path, monkeypatch):
    source = tmp_path / "questions.jsonl"
    out = tmp_path / "out"
    env = tmp_path / "empty.env"
    env.touch()
    prompts = {}
    questions = []
    for name in ("longmemeval", "hotpotqa-shared"):
        folder = tmp_path / name
        folder.mkdir()
        docs = [dict(id=str(i), contents=f"lighthouse {i}", created_at=f"2025-02-0{i}") for i in (1, 2)]
        (folder / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        questions.append(dict(id=name, corpus_id=name, benchmark=name, corpus_dir=str(folder), question="lighthouse"))
    source.write_text("".join(json.dumps(q) + "\n" for q in questions))

    def generate(self, messages, *, phase, tool_names):
        calls = prompts.setdefault(self.config.mode, [])
        calls.append((phase, messages[0]["content"]))
        user = messages[-1]["content"]
        if len(calls) == 1:
            assert "# Initial retrieval results\n\n## Raw records\n<raw>" in user
            assert "## Claims" not in user and "summary_iteration:" not in user
            assert "## call " not in user and "returned_items:" not in user
        elif phase == "summary":
            assert "# Initial retrieval results" not in user
            assert "## call 1: search" in user and "gap_id" not in user
        if len(calls) == 1:
            body = "# Known\n1. useful (R1.1, R2.1)\n2. one (R1.1)\n# Gaps\n1. more"
            name, args = "write_file", dict(path="l0.txt", content=body)
        elif phase == "search":
            name, args = "search", dict(query="lighthouse")
        else:
            name, args = "answer", dict(answer="done")
        call = dict(id="demo", type="function", function=dict(name=name, arguments=json.dumps(args)))
        return GeneratedTurn(content="", reasoning="", tool_calls=[call], prompt_tokens=1,
                             completion_tokens=1, latency_s=0)

    monkeypatch.setattr(MemSeekerAgent, "_generate", generate)
    flags = ["--input", str(source), "--out_dir", str(out), "--env", str(env), "--het-retrieval",
             "--workspace", str(tmp_path / "workspace"), "--search-mode", "bm25", "--resume"]
    main(flags)
    # Recover both stores from the same journal with no generation.
    (out / "predictions.jsonl").write_text("")
    (out / "logs/trajectories.jsonl").write_text("")
    main(flags)
    predictions = [json.loads(s) for s in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 2
    for row in predictions:
        mode = benchmark_mode(row["benchmark"])
        memory = mode == MEMORY
        assert row["mode"] == mode and row["het_mode"] == het_mode(mode)
        assert row["corpus_chunking"]["target_tokens"] == (512 if memory else 1024)
        assert len(prompts[mode]) == 3
        for phase, content in prompts[mode]:
            assert ("C4-revise" in content) == (memory and phase == "summary")
        ranker = SimpleNamespace(search=lambda q, topk: [{"line": 1}])
        retriever = HierarchicalEvidenceTreeMemory(
            graph_root=out / "hierarchical-evidence-tree", corpus_id=row["corpus_id"],
            embedding_base_urls=(), mode=row["het_mode"], claim_bm25=ranker, claim_embedding=ranker,
        )
        (claim,) = retriever.store.load_claims()
        assert ("claim_date" in claim.to_dict()) == memory
        assert claim.text == "useful (R1.1, R2.1)"
        result = retriever.retrieve("lighthouse")
        (hit,) = result.claim_hits
        assert ("claim_date" in hit) == memory
        header = "[C1] [2025-02-01 → 2025-02-02]\n" if memory else ""
        assert result.render() == f"## Claims\n{header}{claim.text}"


def test_flat_corpus_switching_modes_at_same_chunk_size(tmp_path):
    from memseeker.src.chunking import TURN_CHUNK_CONFIG
    from memseeker.src.corpus import load_corpus_docs
    from memseeker.src.indexing import ensure_child_index

    corpus = tmp_path / "stream"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text('{"id":"doc","contents":"A long trip."}\n')
    for mode, expected in ((KNOWLEDGE, "doc"), (MEMORY, "s1:m1"), (KNOWLEDGE, "doc")):
        result = ensure_child_index(
            corpus_dir=corpus, parent_docs=load_corpus_docs(corpus, mode=mode),
            chunk_config=TURN_CHUNK_CONFIG, workspace_dir=tmp_path / "workspace",
        )
        assert result.chunks[0]["parent_id"] == expected


def test_beam_batch_dates_survive_normalization_and_legacy_repair(tmp_path):
    from bench.prepare import prepare_beam
    from memseeker.src.index_bench import _parent_doc
    from memseeker.src.turns import restore_message_offsets

    source = tmp_path / "beam" / "beam.json"
    source.parent.mkdir()
    chat = [
        [
            dict(role="user", content="a\nmultiline", time_anchor="March-15-2024"),
            dict(role="assistant", content="b", time_anchor=None),
            dict(role="user", content="c"),
        ],
        [dict(role="user", content="d", time_anchor="April-05-2024")],
        [dict(role="user", content="e")],
    ]
    source.write_text(json.dumps([dict(conversation_id="x", chat=chat)]))
    episodes = prepare_beam(source)["episodes"]
    memories = episodes[0]["memories"]
    assert memories[0]["metadata"]["time_anchor"] == "March-15-2024"
    assert [m["created_at"] for m in memories] == ["2024-03-15", "2024-04-05", ""]
    # Older normalized data can already have correct offsets but lack dates.
    for m in memories:
        m["metadata"].pop("time_anchor")
        m["created_at"] = ""
    restore_message_offsets("beam", episodes, tmp_path)
    docs = prepare_parents([_parent_doc(m) for m in memories], MEMORY, require_turns=True)
    assert [d["created_at"] for d in docs] == ["2024-03-15"] * 3 + ["2024-04-05", ""]
    assert docs[0]["contents"] == "created_at: 2024-03-15\nuser: a\nmultiline"
    assert docs[1]["contents"] == "created_at: 2024-03-15\nassistant: b"
    assert docs[4]["contents"] == "user: e"
    assert mention_dates(["2.1", "4.1", "5.1"], docs) == {"R2": "2024-03-15", "R4": "2024-04-05"}
    restore_message_offsets("beam", episodes, tmp_path / "no-raw-data-needed")


def test_compact_claim_blocks_keep_original_citations():
    from memseeker.src.het_retrieval import HETRetrievalResult

    hits = (
        dict(citation_id="C12", claim_date="2024-03-12 → 2024-05-18",
             text="Alice moved from Boston to Seattle. (R12, R37)"),
        dict(citation_id="C15", text="Other claim (R3.1, R4.2)"),
    )
    result = HETRetrievalResult(query="Alice", mode="temporal", claim_hits=hits)
    assert result.render().splitlines() == [
        "## Claims",
        "[C12] [2024-03-12 → 2024-05-18]",
        "Alice moved from Boston to Seattle. (R12, R37)",
        "[C15]",
        "Other claim (R3.1, R4.2)",
    ]
