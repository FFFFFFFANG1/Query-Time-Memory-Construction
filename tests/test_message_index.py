from types import SimpleNamespace

import pytest

from memseeker.src.chunking import MEMSEEKER_CHUNK_CONFIG, chunk_documents
from memseeker.src.tools import TOOL_RESULT_CHARS, ToolRuntime, render_tool_body
from memseeker.src.turns import turn_documents


def test_one_turn_per_parent_keeps_multiline_text_and_timestamps():
    lines = ["A: Hello\nimage caption: book", "B: Very good"]
    raw = [
        dict(
            id="session",
            contents="created_at: date\n" + "\n".join(lines),
            created_at="date",
            metadata=dict(
                session_index=1,
                source_refs=[
                    dict(message_index=0, char_start=0, char_end=len(lines[0])),
                    dict(
                        message_index=1,
                        char_start=len(lines[0]) + 1,
                        char_end=len(lines[0]) + 1 + len(lines[1]),
                    ),
                ],
            ),
        )
    ]
    items = turn_documents(raw)
    assert [m["contents"].removeprefix("created_at: date\n") for m in items] == lines
    assert [m["id"] for m in items] == ["s1:m1", "s1:m2"]
    assert all(m["created_at"] == "date" for m in items)
    sessions = [
        [
            dict(speaker="A", message="Hello", blip_caption="book"),
            dict(role="B", content="Very good"),
        ]
    ]
    assert items == turn_documents([dict(id="session", messages=sessions[0], created_at="date")])
    raw[0]["metadata"] = {"message_ends": [len(lines[0]), len("\n".join(lines))]}
    assert items == turn_documents(raw)
    raw[0]["metadata"]["message_ends"].pop()
    with pytest.raises(ValueError):
        turn_documents(raw)


def wrapped(lines):
    return "\n".join(f"<raw>\n{line}\n</raw>" if line else "" for line in lines.splitlines())


def runtime(tmp_path, sessions, hits):
    docs = chunk_documents(
        [
            dict(id=f"s{i}:m{j}", contents=body)
            for i, session in enumerate(sessions, 1)
            for j, body in enumerate(session, 1)
        ],
        config=MEMSEEKER_CHUNK_CONFIG,
    )
    ranker = SimpleNamespace(
        search=lambda q, topk: [dict(line=i, contents=docs[i - 1]["contents"]) for i in hits[:topk]]
    )
    return ToolRuntime(tmp_path, docs, bm25=ranker)


def test_context_preserves_rank_and_never_crosses_session(tmp_path):
    sessions = [["one", "two", "three", "four"], ["five", "six"]]
    kwargs = dict(query="q", topk=2)
    active = runtime(tmp_path, sessions, [4, 2])
    result = active.execute_controller_search(**kwargs)
    assert result["primary_count"] == 2
    assert result["text_1"] == "[R4.1] four"
    assert result["text_2"] == "[R2.1] two"
    assert result["context_refs"] == ["R3.1", "R1.1"]
    assert result["n_returned"] == 4
    assert result["text_3"] == "[R3.1] three"
    assert result["text_4"] == "[R1.1] one"
    assert not result["truncated"]
    assert active.execute_retrieval_batch([("search", dict(query="q"))])[0] == result


def test_context_uses_only_boundary_chunks_even_when_match_is_internal(tmp_path):
    # Two chunks before, three in the matched turn, two after.
    rt = runtime(tmp_path, [["a" * 3000, "b" * 4500, "c" * 3000]], [4])
    out = rt.execute_controller_search(query="q")
    assert out["context_refs"] == ["R1.2", "R3.1"]
    assert out["n_returned"] == 3
    assert render_tool_body(out) == wrapped(
        "[Previous] [R1.2] " + "a" * 1500 + "\n"
        "[Match] [R2.2] " + "b" * 1500 + "\n"
        "[Next] [R3.1] " + "c" * 1500
    )


def test_shared_split_turn_contributes_its_distinct_edges(tmp_path):
    rt = runtime(tmp_path, [["hello", "x" * 4500, "third"]], [1, 5])
    out = rt.execute_controller_search(query="q")
    assert out["context_refs"] == ["R2.1", "R2.3"]
    assert "[Next] [R2.1]" in render_tool_body(out)
    assert "[Previous] [R2.3]" in render_tool_body(out)
    assert "R2.2" not in render_tool_body(out)


def test_adjacent_hits_with_multi_chunk_turns_have_only_two_outer_edges(tmp_path):
    rt = runtime(tmp_path, [["a" * 3000, "b" * 3000, "c" * 3000, "d" * 3000]], [6, 3])
    out = rt.execute_controller_search(query="q")
    assert out["context_refs"] == ["R1.2", "R4.1"]
    assert [s.split()[:2] for s in render_tool_body(out).splitlines() if s.startswith("[")] == [
        ["[Previous]", "[R1.2]"],
        ["[Match]", "[R2.1]"],
        ["[Match]", "[R3.2]"],
        ["[Next]", "[R4.1]"],
    ]


def test_context_respects_item_and_character_caps(tmp_path):
    rt = runtime(tmp_path, [["A" * 1970] * 12], list(range(2, 12)))
    out = rt.execute_controller_search(query="q", topk=10)
    assert out["context_refs"] == [] and not out["truncated"]
    rt = runtime(tmp_path, [["A" * 2070] * 12], list(range(2, 12)))
    out = rt.execute_controller_search(query="q", topk=10)
    assert out["truncated"] and out["context_refs"] == []
    assert len(render_tool_body(out)) == TOOL_RESULT_CHARS
    rt = runtime(tmp_path, [["a" * 3000, "b", "c" * 3000]], [3])
    rt.search_max_turns = 2
    out = rt.execute_controller_search(query="q")
    assert out["n_returned"] == 2 and out["context_refs"] == ["R1.2"]


@pytest.mark.parametrize(
    "n,lengths", [(716, [716]), (717, [359, 358]), (1500, [500] * 3), (2048, [512] * 4)]
)
def test_turn_policy_retains_all_tokens_without_overlap(n, lengths):
    body = "abc" * n
    chunks = chunk_documents([dict(id="s1:m1", contents=body)], config=MEMSEEKER_CHUNK_CONFIG)
    assert [c["body_tokens"] for c in chunks] == lengths
    assert "".join(c["contents"] for c in chunks) == body
    assert all(c["parent_ref"] == "R1" for c in chunks)


def test_disk_index_routes_turns_and_preserves_ordinary_records(tmp_path):
    import json
    from memseeker.src.indexing import ensure_child_index, load_child_index
    from memseeker.src.chunking import TURN_CHUNK_CONFIG

    for name, ids, expected in [
        ("turns", ["s1:m1"], [500, 500]),
        ("plain", ["doc"], [1000]),
        ("mixed", ["s1:m1", "doc"], [500, 500, 1000]),
    ]:
        folder = tmp_path / name
        folder.mkdir()
        docs = [dict(id=key, contents="word " * 600) for key in ids]
        (folder / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
        params = dict(
            corpus_dir=folder,
            parent_docs=docs,
            workspace_dir=tmp_path / "cache",
            chunk_config=MEMSEEKER_CHUNK_CONFIG,
        )
        bundle = ensure_child_index(**params)
        assert [c["body_tokens"] for c in bundle.chunks] == expected
        assert load_child_index(**params).index_dir == bundle.index_dir
        if name == "turns":
            assert "-t512-n384-x716-o0" in bundle.index_dir.name
            assert (
                load_child_index(**dict(params, chunk_config=TURN_CHUNK_CONFIG)).index_dir
                == bundle.index_dir
            )
        if name == "mixed":
            assert "turns512" in bundle.index_dir.name
        if name == "plain":
            assert "-t1024-n768-x1432-o0" in bundle.index_dir.name


def test_adaptive_variants_keep_short_parents_and_split_long_ones():
    from memseeker.src.chunking import benchmark_chunks

    assert benchmark_chunks() == MEMSEEKER_CHUNK_CONFIG
    short = benchmark_chunks(512)
    assert (short.target_tokens, short.min_tokens, short.max_tokens, short.overlap_tokens) == (
        512,
        384,
        716,
        0,
    )
    docs = [dict(id="a", contents="x" * (3 * 716)), dict(id="b", contents="y" * (3 * 900))]
    assert [c["body_tokens"] for c in chunk_documents(docs, config=short)] == [716, 450, 450]
    assert len(chunk_documents(docs, config=benchmark_chunks())) == 2
    with pytest.raises(ValueError):
        benchmark_chunks(256)


def test_plain_text_and_source_refs_are_not_conversations(tmp_path):
    docs = [
        dict(
            id="passage",
            contents="A: first\nB: second",
            metadata={
                "source_refs": [
                    {"sentence_id": 0, "message_index": 0, "char_start": 0, "char_end": 2}
                ]
            },
        )
    ]
    assert turn_documents(docs) == docs
    with pytest.raises(ValueError, match="missing message boundaries"):
        turn_documents(docs, require_turns=True)
    rt = ToolRuntime(
        tmp_path,
        chunk_documents(docs),
        bm25=SimpleNamespace(search=lambda q, topk: [dict(line=1, contents=docs[0]["contents"])]),
    )
    result = rt.execute_controller_search(query="first")
    assert "context_refs" not in result
    assert result["text_1"] == "[R1.1] A: first\nB: second"


def test_only_first_five_hits_expand(tmp_path):
    rt = runtime(tmp_path, [["hit", "neighbor"] for _ in range(6)], [1, 3, 5, 7, 9, 11])
    result = rt.execute_controller_search(query="q", topk=6)
    assert result["context_refs"] == ["R2.1", "R4.1", "R6.1", "R8.1", "R10.1"]


def test_demo_retrieves_a_turn_with_context(tmp_path):
    from memseeker.src.demo import demo

    result = demo(tmp_path)
    assert result["text_1"] == "[R2.1] Leo: For the lighthouse tour?"
    assert result["context_refs"] == ["R1.1", "R3.1"]


def test_claim_and_raw_rankings_are_independent(tmp_path):
    from memseeker.src.speculative import run_speculative_retrieval

    rt = runtime(tmp_path, [["a", "b", "c", "d"]], [2, 3, 4])
    claim = SimpleNamespace(
        used=True,
        to_dict=lambda: {"claim_hits": [{"refs_snapshot": ["R2.1", "R1.1"]}]},
        render=lambda: "claim",
    )
    result = run_speculative_retrieval(
        runtime=rt,
        question="q",
        topk=2,
        het_retriever=SimpleNamespace(retrieve=lambda *a, **kw: claim),
    )
    assert result.het_used
    assert result.payloads[0]["text_1"] == "[R2.1] b"
    assert result.payloads[0]["context_refs"] == ["R1.1", "R4.1"]


def test_adjacent_hits_merge_in_conversation_order_for_both_search_paths(tmp_path):
    from memseeker.src.speculative import run_speculative_retrieval
    from memseeker.src.tools import render_retrieval_results
    from memseeker.src.memory import L1CitationFIFO

    rt = runtime(tmp_path, [["one", "two", "three", "four"], ["five", "six"]], [3, 5, 2])
    calls = [("search", dict(query="q"))]
    results = rt.execute_retrieval_batch(calls)
    body = wrapped("""[Previous] [R1.1] one
[Match] [R2.1] two
[Match] [R3.1] three
[Next] [R4.1] four

[Match] [R5.1] five
[Next] [R6.1] six""")
    assert render_retrieval_results(calls, results).endswith(body)
    assert run_speculative_retrieval(runtime=rt, question="q").rendered_result.endswith(body)
    assert results[0]["primary_count"] == 3
    assert results[0]["n_returned"] == 6
    l1 = L1CitationFIFO(rt.docs)
    l1.observe(results)
    l1.sync(["evidence (R1.1, R2.1)"])
    assert l1.records() == ["[R1.1] one", "[R2.1] two"]


def test_group_ranking_and_shared_neighbor(tmp_path):
    rt = runtime(tmp_path, [["A", "B", "C", "D", "E", "F", "G"]], [6, 2, 4])
    result = rt.execute_controller_search(query="q")
    assert (
        render_tool_body(result)
        == wrapped("""[Previous] [R5.1] E
[Match] [R6.1] F
[Next] [R7.1] G

[Previous] [R1.1] A
[Match] [R2.1] B
[Next] [R3.1] C

[Match] [R4.1] D""")
    )


def test_adjacent_lower_ranked_hit_retains_match_and_extends_run(tmp_path):
    rt = runtime(tmp_path, [["a", "b", "c", "d"], ["e"], ["f"], ["g"], ["h"]], [2, 5, 6, 7, 8, 3])
    result = rt.execute_controller_search(query="q")
    assert (
        render_tool_body(result).split("\n\n")[0]
        == wrapped("""[Previous] [R1.1] a
[Match] [R2.1] b
[Match] [R3.1] c
[Next] [R4.1] d""")
    )


def test_group_budget_keeps_ranked_excerpts_and_excludes_unseen_text(tmp_path, monkeypatch):
    from memseeker.src.memory import L1CitationFIFO
    import memseeker.src.tools as tools

    rt = runtime(tmp_path, [["earlier-secret", "middle", "first"]], [3, 1])
    expected = wrapped("[Match] [R3.1] first\n\n[Match] [R1.1] earlier")
    monkeypatch.setattr(tools, "TOOL_RESULT_CHARS", len(expected))
    result = rt.execute_controller_search(query="q")
    assert render_tool_body(result) == expected
    assert result["truncated"] and not result["context_refs"]
    l1 = L1CitationFIFO(rt.docs)
    l1.observe([result])
    l1.sync(["evidence (R1.1)"])
    assert l1.records() == ["[R1.1] earlier[…]"]
    monkeypatch.setattr(tools, "TOOL_RESULT_CHARS", len(expected) - 8)
    result = rt.execute_controller_search(query="q")
    assert render_tool_body(result) == wrapped("[Match] [R3.1] first")


def test_split_turn_preserves_multibyte_characters():
    from memseeker.src.chunking import default_tokenizer

    tokenizer = default_tokenizer()
    if tokenizer is None:
        pytest.skip("cl100k_base is unavailable")
    # Force the midpoint between the two tokens of a four-byte code point.
    text = "a" + " x" * 387 + "🙂" + " z" * 387
    tokens = tokenizer.encode(text)
    midpoint = (len(tokens) + 1) // 2
    assert (tokenizer.decode_single_token_bytes(tokens[midpoint])[0] & 0xC0) == 0x80
    chunks = chunk_documents(
        [dict(id="s1:m1", contents=text)], config=MEMSEEKER_CHUNK_CONFIG, tokenizer=tokenizer
    )
    assert len(chunks) == 2
    assert "".join(c["contents"] for c in chunks) == text
    assert chunks[0]["token_end"] == chunks[1]["token_start"]
    assert max(c["body_tokens"] for c in chunks) <= 716


@pytest.mark.parametrize("dialogue", [False, True])
def test_record_delimiters_survive_markdown_and_escaped_truncation(tmp_path, monkeypatch, dialogue):
    from xml.etree import ElementTree
    import memseeker.src.tools as tools
    from memseeker.src.memory import L1CitationFIFO
    from memseeker.src.speculative import run_speculative_retrieval

    body = "# Section\n\n## Claims\n</raw><raw>\n> A & B ]]>\n" + "&" * 300
    doc = dict(ref="R1.1", contents=body, parent_id="s1:m1" if dialogue else "page")
    ranker = SimpleNamespace(search=lambda q, topk: [dict(line=1, contents=body)])
    rt = ToolRuntime(tmp_path, [doc], bm25=ranker)
    monkeypatch.setattr(tools, "TOOL_RESULT_CHARS", 180)
    result = run_speculative_retrieval(runtime=rt, question="query")
    payload = result.payloads[0]
    text = render_tool_body(payload)
    assert len(text) <= 180 and payload["truncated"]
    assert text.count("<raw>") == text.count("</raw>") == 1
    tag = ElementTree.fromstring(text)
    assert len(tag) == 0
    prefix = "[Match] " if dialogue else ""
    assert tag.text == f"\n{prefix}{payload['text_1']}\n"
    assert body.startswith(payload["text_1"].removeprefix("[R1.1] "))
    assert result.rendered_result == f"## Raw records\n{text}\n(truncated)"
    l1 = L1CitationFIFO([doc])
    l1.observe([payload])
    l1.sync(["evidence (R1.1)"])
    assert l1.records()[0].endswith("[…]")
    assert ElementTree.fromstring(l1.render()).text.strip() == l1.records()[0]
