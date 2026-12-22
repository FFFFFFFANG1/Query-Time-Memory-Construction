"""Exercise controller stopping and answer repair without hosted requests."""
import json
from unittest.mock import patch

import pytest

from memseeker.src.agent import AgentConfig, GeneratedTurn, MemSeekerAgent
from memseeker.src.run import main
from memseeker.src.tools import ToolRuntime


def turn(name, args):
    arguments = args if isinstance(args, str) else json.dumps(args)
    return GeneratedTurn("", None, [dict(function=dict(name=name, arguments=arguments))],
                         latency_s=0.1, prompt_tokens=3, completion_tokens=2, total_tokens=5)


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    (folder / "corpus.jsonl").write_text('{"id":"1","contents":"lighthouse"}\n')
    return folder


def agent(tmp_path):
    return MemSeekerAgent(AgentConfig(max_budget=30, workspace_dir=tmp_path / "workspace",
                                      search_mode="bm25"))


@pytest.mark.parametrize("edit", ["known", "gap"])
def test_stall_counts_batches_and_resets_on_either_section(tmp_path, corpus, edit):
    model = agent(tmp_path)
    rounds = 0

    def respond(messages, *, phase, tool_names):
        nonlocal rounds
        if phase == "search":
            request = turn("search", dict(query="light"))
            request.tool_calls.extend(turn("search", dict(query="tower")).tool_calls)
            return request
        if tool_names == ("answer",):
            assert rounds == 10
            assert "## call 2: search" in messages[-1]["content"]
            return turn("answer", {"answer": "done"})
        rounds += 1
        known = "1. lighthouse (R1.1)" if edit == "known" and rounds >= 5 else ""
        gap = "1. date" if edit == "gap" and rounds >= 5 else ""
        return turn("write_file", dict(path="l0.txt", content=f"# Known\n{known}\n# Gaps\n{gap}"))

    with patch.object(model, "_generate", side_effect=respond):
        result = model.run("q", corpus)
    assert result.prediction == "done"
    assert result.budget_used == 21
    assert result.n_searches == len(result.l2) == 19
    assert result.steps[-1]["payload"]["trigger"] == "unchanged_l0"
    assert result.steps[-1]["l2_appended"] == 0
    assert result.memory["gaps"] == (["date"] if edit == "gap" else ["Evidence needed to answer: q"])
    assert [s["payload"]["unchanged_l0_rounds"] for s in result.steps
            if s["type"] == "summary_commit" and s["name"] == "write_file"] == [
        1, 2, 3, 4, 0, 1, 2, 3, 4, 5,
    ]


@pytest.mark.parametrize("bad", ['{"answer":"unfinished', '{"answer":"  "}', '{}'])
def test_broken_answer_never_reopens_edit_or_search(tmp_path, corpus, bad):
    model = agent(tmp_path)
    calls = []

    def respond(messages, *, phase, tool_names):
        assert phase == "summary"
        calls.append(tool_names)
        if len(calls) == 1:
            return turn("answer", bad)
        assert "allowed_tools: write_file" not in messages[-1]["content"]
        if len(calls) == 2:
            return turn("write_file", dict(path="l0.txt", content="# Known\n# Gaps"))
        return turn("answer", {"answer": "repaired"})

    with patch.object(model, "_generate", side_effect=respond):
        result = model.run("q", corpus)
    assert calls == [("write_file", "answer"), ("answer",), ("answer",)]
    assert result.n_searches == 1 and result.n_file_edits == 0
    assert result.budget_used == 2 and result.total_tokens == 15
    assert result.prediction == "repaired"
    assert not result.steps[-1]["payload"]["forced"]


def test_general_suite_resume_only_repairs_the_failed_answer(tmp_path, corpus, monkeypatch):
    source, env, out = tmp_path / "q.jsonl", tmp_path / "empty.env", tmp_path / "run"
    env.touch()
    source.write_text(json.dumps(dict(id="q", corpus_id="c", benchmark="hotpotqa-shared",
                                      corpus_dir=str(corpus), question="lighthouse")) + "\n")
    flags = ["--input", str(source), "--out_dir", str(out), "--env", str(env), "--resume",
             "--het-retrieval", "--workspace", str(tmp_path / "workspace"), "--search-mode", "bm25"]
    calls = []

    def generate(self, messages, *, phase, tool_names):
        calls.append(tool_names)
        assert phase == "summary"
        assert "lighthouse" in messages[-1]["content"]
        if len(calls) < 5:
            return turn("answer", '{"answer":"cut')
        return turn("answer", {"answer": "repaired"})

    monkeypatch.setattr(MemSeekerAgent, "_generate", generate)
    main(flags)
    assert not (out / "predictions.jsonl").read_text().strip()
    with patch.object(ToolRuntime, "execute_controller_search", side_effect=AssertionError):
        main(flags)
        main(flags)
        main(flags)
    assert calls == [("write_file", "answer")] + [("answer",)] * 4
    r = json.loads((out / "logs/trajectories.jsonl").read_text())
    assert r["prediction"] == "repaired" and r["finish_reason"] == "terminate"
    assert r["n_searches"] == 1 and r["budget_used"] == 2
    assert r["n_llm_calls"] == 5 and r["total_tokens"] == 25
    assert sum(s["type"] == "retrieval" for s in r["steps"]) == 1
    assert len(r["l2"]) == 1
    assert not any("answer_retry" in s for s in r["steps"])
