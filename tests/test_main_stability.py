"""Regression tests for the general-suite search and memory contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from memseeker.src.claim_graph import build_claims_from_trajectory
from memseeker.src.het_update import make_store, validate_known
from memseeker.src.memory import L0Memory, L1CitationFIFO
from memseeker.src.prompt_block import build_phase_system_prompt
from memseeker.src.tools import ToolRuntime, render_retrieval_results


def test_independent_character_limits_and_visible_l1(tmp_path):
    doc = {"ref": "R1.1", "contents": "中" * 22000 + "secret"}
    search = SimpleNamespace(search=lambda *a, **kw: [dict(doc, line=1)])
    runtime = ToolRuntime(tmp_path, [doc], bm25=search)
    calls = [
        ("search", dict(query="x")),
        ("bash", dict(script="cat corpus.txt")),
    ] * 2
    stdout = "[R1.1] " + doc["contents"]
    with (
        patch.object(ToolRuntime, "_bash_command", return_value=([], {})),
        patch(
            "subprocess.run", return_value=SimpleNamespace(stdout=stdout, stderr="", returncode=0)
        ),
    ):
        payloads = runtime.execute_retrieval_batch(calls)
    visible = stdout[:20000 - len("<raw>\n\n</raw>")]
    for item in payloads:
        assert item["truncated"] and item["text_1"] == visible
    assert render_retrieval_results(calls, payloads).count(f"<raw>\n{visible}\n</raw>") == 4
    l1 = L1CitationFIFO([doc])
    l1.observe(payloads)
    l1.sync(["fact (R1.1)"])
    assert l1.records() == [visible + "[…]"]
    assert l1.render() == f"<raw>\n{visible}[…]\n</raw>"


def test_partial_spans_do_not_reveal_unseen_sources():
    l1 = L1CitationFIFO([{"contents": "prefix alpha hidden beta suffix"}, {"contents": "private"}])
    known = ["fact (R1, R2)"]
    l1.observe(
        [
            {"ok": True, "text_1": "[R1] beta", "text_2": "[R1] alpha"},
            {"ok": False, "text_1": "[R2] private"},
        ]
    )
    l1.sync(known)
    assert l1.records() == ["[R1] […]alpha[…]beta[…]"]
    l1.observe([{"ok": True, "text_1": "[R1] alpha hidden beta suffix"}])
    l1.sync(known)
    assert l1.records() == ["[R1] […]alpha hidden beta suffix"]
    l1.sync([])
    assert not l1.records()


def trajectory(ident, known, hits=()):
    return dict(
        id=ident,
        corpus_id="demo",
        finish_reason="terminate",
        prediction="ok",
        steps=[
            dict(type="retrieval", het={"claim_hits": hits}),
            dict(type="summary_commit", iteration=2, payload={"l0": {"known": known}}),
        ],
    )


def test_filter_distinct_parents_after_validation():
    t = trajectory(
        "q",
        [
            "[K1] same (R1.1, R1.2, R1.1)",
            "[K2] invalid (R1.1, R3.1)",
            "[K3] valid (R1.2, R2.1)",
            "[K4] R2 mentioned in prose (R1.1)",
        ],
    )
    result = build_claims_from_trajectory(t, valid_refs=["R1.1", "R1.2", "R2.1"])
    assert [c.logical_id for c in result.claims] == ["K3"]
    assert len(result.record_edges) == 2
    assert not result.claim_edges


def test_only_successful_multi_record_revision_retires_prior_peak(tmp_path):
    store = make_store(tmp_path, "demo", "temporal")
    store.upsert_trajectory(trajectory("0", ["[K1] old (R1.1, R2.1)"]), trajectory_order=0)
    (old,) = store.load_claims(peaks_only=True)
    label = store.citation_labels()[old.claim_id]
    hits = [dict(claim_id=old.claim_id, citation_id=label)]
    for i, text in enumerate(["reuse (C1)", "draft (R3.1, C1-revise)"], 1):
        counts = store.upsert_trajectory(trajectory(str(i), [text], hits), trajectory_order=i)
        assert counts["claims"] == counts["disabled_peaks"] == 0
    assert store.load_claims(peaks_only=True) == [old]
    t = trajectory("3", ["[K1] current (R3.1, R4.1, C1-revise)"], hits)
    counts = store.upsert_trajectory(t, trajectory_order=3)
    assert counts == store.upsert_trajectory(t, trajectory_order=3)
    assert counts["disabled_peaks"] == 1
    assert store.load_claims(peaks_only=True, before_trajectory_order=3) == [old]
    (current,) = store.load_claims(peaks_only=True)
    assert current.text == "current (R3.1, R4.1)"
    assert current.version == 2
    assert store.load_claim_edges()[0].dst == old.claim_id
    assert store.citation_labels()[current.claim_id] == "C2"


def test_temporal_only_in_summary():
    for phase in ("search", "summary"):
        rendered = build_phase_system_prompt(phase=phase, iteration=1, het_mode="temporal")
        assert ("C4-revise" in rendered) == (phase == "summary")
    with pytest.raises(ValueError):
        validate_known(["fact (R1.1, C4-revise)"], {"C1": "old"})
    for invalid in ["(C1-revise)", "(R1.1, C1-derive)", "(R1.1, C1-extend)"]:
        with pytest.raises(ValueError):
            L0Memory(het_mode="temporal").parse(f"# Known\n1. fact {invalid}\n# Gaps")


def test_ark_incremental_embeddings_preserve_order_and_hit_disk(tmp_path):
    import numpy as np

    from memseeker.src.embedding import LocalEmbeddingSearch

    client = SimpleNamespace(
        post=lambda *a, **kw: {"data": {"embedding": [float(kw["body"]["input"][0]["text"]), 1.0]}}
    )

    def retriever(texts):
        engine = LocalEmbeddingSearch(
            [dict(id=str(i), contents=t) for i, t in enumerate(texts)],
            corpus_dir=tmp_path,
            model="test",
            base_urls=["https://ark.cn-beijing.volces.com/api/v3"],
        )
        engine._clients = [client]
        return engine

    with patch.object(client, "post", wraps=client.post) as post:
        first = retriever(["1", "2", "1"])._ensure_index()
        assert post.call_count == 2
        second = retriever(["2", "3", "1"])._ensure_index()
        assert post.call_count == 3
        np.testing.assert_array_equal(first[[1, 0]], second[[0, 2]])
        np.testing.assert_array_equal(retriever(["2", "3", "1"])._ensure_index(), second)
        assert post.call_count == 3
        reader = retriever(["2", "3", "1"])
        reader.require_cached = True
        mapped = reader._ensure_index()
        assert isinstance(mapped, np.memmap) and not mapped.flags.writeable
        np.testing.assert_array_equal(mapped, second)
        assert post.call_count == 3
        mixed = retriever(["2", "", "3"])
        np.testing.assert_array_equal(mixed._ensure_index()[1], np.zeros(2))
        assert post.call_count == 3
        assert {hit["line"] for hit in mixed.search("1", topk=3)} == {1, 3}


def test_thirty_iterations_include_every_summary(tmp_path):
    import json

    from memseeker.src.agent import AgentConfig, MemSeekerAgent

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    docs = [dict(id=str(i), contents=f"evidence {i}") for i in range(1, 16)]
    (corpus / "corpus.jsonl").write_text("".join(json.dumps(d) + "\n" for d in docs))
    agent = MemSeekerAgent(
        AgentConfig(
            max_budget=30,
            workspace_dir=tmp_path / "workspace",
            search_mode="bm25",
            reasoning_effort="low",
            max_tool_retries=0,
            speculative_retrieval=False,
        )
    )
    state = {"n": 0}

    def respond(**kw):
        state["n"] += 1
        n = state["n"]
        assert kw["reasoning_effort"] == "low"
        if n % 2:
            name = "search"
            args = {"query": chr(96 + n // 2 + 1) * 8}
        elif n == 30:
            assert [t["function"]["name"] for t in kw["tools"]] == ["answer"]
            name, args = "answer", {"answer": "done"}
        else:
            name = "write_file"
            known = "\n".join(f"{i}. [K{i}] evidence (R{i}.1)" for i in range(1, n // 2 + 1))
            args = dict(path="l0.txt", content=f"# Known\n{known}\n# Gaps\n1. next")
        call = {
            "type": "function",
            "id": str(n),
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[call]))]
        )

    def retrieve(runtime, calls):
        i = (state["n"] + 1) // 2
        return [dict(ok=True, text_1=f"[R{i}.1] evidence {i}", ref_ids=[f"{i}.1"], n_returned=1)]

    with (
        patch.object(agent.llm, "chat_completions_create", side_effect=respond),
        patch.object(ToolRuntime, "execute_retrieval_batch", retrieve),
    ):
        result = agent.run("q", corpus)
    assert result.prediction == "done"
    assert result.budget_used == result.n_llm_calls == 30
    assert result.n_searches == 15
    assert [
        s["iteration"] for s in result.steps if s["type"] in {"retrieval", "summary_commit"}
    ] == list(range(1, 31))


@pytest.mark.parametrize("budget", [1, 2, 3, 4, 7, 10, 11, 12, 30])
def test_rejected_write_preserves_memory_and_counts_once_per_batch(tmp_path, budget):
    import json

    from memseeker.src.agent import AgentConfig, GeneratedTurn, MemSeekerAgent

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "corpus.jsonl").write_text('{"id":"1","contents":"one"}\n')
    agent = MemSeekerAgent(
        AgentConfig(max_budget=budget, workspace_dir=tmp_path / "workspace", search_mode="bm25")
    )

    def respond(messages, *, phase, tool_names):
        if phase == "search":
            assert "summary write failed" in messages[-1]["content"]
            name, args = "search", {"query": "one"}
        elif tool_names == ("answer",):
            name, args = "answer", {"answer": "one"}
        else:
            name = "write_file"
            args = {"path": "l0.txt", "content": "# Known\n1. unknown (R123.1)\n# Gaps"}
        return GeneratedTurn("", None, [dict(function=dict(name=name, arguments=json.dumps(args)))])

    with patch.object(agent, "_generate", side_effect=respond):
        result = agent.run("one", corpus)
    assert result.prediction == "one"
    used = min(budget, 11)
    assert result.budget_used == used
    assert len(result.l2) == used // 2
    assert result.memory["known"] == []
    assert result.l1["refs"] == []
    assert result.n_file_edits == 0
    assert result.steps[-1]["payload"]["trigger"] == (
        "final_iteration" if budget <= 11 else "unchanged_l0"
    )
    skips = [s for s in result.steps if s.get("name") == "summary_skipped"]
    assert len(skips) == (used - 1) // 2
    assert sum(s["type"] == "error_feedback" for s in result.steps) == 3 * len(skips)
    assert all(s["payload"]["ok"] is False for s in skips)


def test_refusal_requires_repeated_provider_response_without_usage():
    from memseeker.src.run import _provider_refusal

    message = "抱歉，我无法回答这个问题。"
    turn = dict(type="llm", content=message, iteration=3, tool_calls=[], usage=dict(total_tokens=0))
    row = dict(finish_reason="tool_retry_exhausted", steps=[turn, dict(turn)])
    assert _provider_refusal(row) == message
    row["steps"][-1]["content"] = "你好，我无法给到相关内容。"
    assert _provider_refusal(row) == row["steps"][-1]["content"]
    for invalid in (dict(content="not found"), dict(iteration=2), dict(tool_calls=[{}])):
        assert _provider_refusal(dict(row, steps=[dict(turn, **invalid), row["steps"][-1]])) is None
    row["steps"][-1]["usage"] = dict(total_tokens=200)
    assert _provider_refusal(row) is None


def test_timeout_resume_assembles_complete_native_tools():
    import json

    import httpx
    from openai import OpenAI

    from memseeker.src.llm import FailoverChat

    def handle(request):
        body = json.loads(request.content)
        assert body["stream"] and body["stream_options"]["include_usage"]
        assert body["reasoning_effort"] == "low" and body["max_tokens"] == 4096
        chunks = []
        for function, finish in [
            ({"name": "answer", "arguments": '{"answer":'}, None),
            ({"arguments": '"done"}'}, None),
            (None, "tool_calls"),
        ]:
            delta = {}
            if function:
                call = {"index": 0, "function": function}
                if "name" in function:
                    delta["role"] = "assistant"
                    call.update(id="t1", type="function")
                delta["tool_calls"] = [call]
            chunks.append({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        chunks.append(
            {
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            }
        )
        lines = [
            "data: "
            + json.dumps(
                dict(id="test", created=0, model="a", object="chat.completion.chunk", **chunk)
            )
            for chunk in chunks
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="\n\n".join(lines + ["data: [DONE]", ""]),
        )

    agent = FailoverChat(model="a", api_key="unused", base_url="https://example.invalid/v1")
    with OpenAI(
        api_key="unused", http_client=httpx.Client(transport=httpx.MockTransport(handle))
    ) as mock_client:
        agent.client = mock_client
        agent.stream_response = True
        result = agent.chat_completions_create(
            messages=[],
            max_tokens=4096,
            reasoning_effort="low",
            tools=[
                {
                    "type": "function",
                    "function": {"name": "answer", "parameters": {"type": "object"}},
                }
            ],
            tool_choice="required",
        )
        assert result.usage.total_tokens == 13
        tool = result.choices[0].message.tool_calls[0]
        assert tool.function.name == "answer"
        assert json.loads(tool.function.arguments) == {"answer": "done"}
