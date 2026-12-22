"""Exercise the demo and both general-suite layouts with no hosted requests."""

import json
from types import SimpleNamespace

import pytest

from memseeker.src import demo
from memseeker.src import general_suite as suite
from memseeker.src.agent import GeneratedTurn, MemSeekerAgent


@pytest.mark.parametrize("target", [1024, 512])
def test_suite_routes_all_frozen_questions(tmp_path, monkeypatch, target):
    out = tmp_path / "run"
    workspace = tmp_path / "index"
    env = tmp_path / ".env"
    env.touch()
    launched = set()

    def inputs(directory):
        questions = []
        for name in suite.ORDER:
            group = [
                dict(id=f"{name}:{i}", idx=str(i), benchmark=name, corpus_id=name)
                for i in range(300)
            ]
            suite.write_rows(directory / "inputs" / f"{name}.jsonl", group)
            questions.extend(group)
        return questions

    def invoke(cmd, **kwargs):
        def flag(k):
            return cmd[cmd.index(k) + 1]

        assert json.loads((out / "gate/config.json").read_text())["max_inflight"] == 40
        if "evaluate" in cmd:
            assert flag("--judge-env") == env and flag("--reasoning-effort") == "low"
            if "--benchmark" not in cmd:
                suite.write_rows(
                    flag("--output"), [dict(q, score=1.0) for q in suite.rows(flag("--answers"))]
                )
            return 0
        path = flag("--input")
        name = path.stem
        memory = name in {"locomo-refined", "beam", "ama", "longmemeval", "memora"}
        size = 512 if memory else target
        expected = workspace if memory or target == 1024 else tmp_path / "index-512"
        assert flag("--env") == env and int(flag("--chunk-target")) == size
        if "memseeker.src.index_bench" in cmd:
            assert flag("--workspace") == expected
            flag("--summary-output").write_text(json.dumps(dict(episodes=1)))
        else:
            assert flag("--index-registry").parent == expected
            assert flag("--mode") == ("memory-mode" if memory else "knowledge-mode")
            assert "--het-retrieval" in cmd and "--speculative-retrieval" in cmd
            assert flag("--max-iter") == "30" and flag("--parallel") == "40"
            assert flag("--reasoning-effort") == "low"
            launched.add(name)
            suite.write_rows(
                flag("--out_dir") / "predictions.jsonl",
                [
                    dict(
                        q,
                        prediction="ok",
                        finish_reason="terminate",
                        budget_used=2,
                        reasoning_effort="low",
                        mode=flag("--mode"),
                        het_mode="temporal" if memory else "static",
                        corpus_chunking=dict(target_tokens=size),
                    )
                    for q in suite.rows(path)
                ],
            )
        return 0

    monkeypatch.setattr(suite, "frozen_inputs", inputs)
    monkeypatch.setattr(suite, "finalize_workspace", lambda *args: None)
    monkeypatch.setattr(suite.subprocess, "call", invoke)
    monkeypatch.setattr(suite.time, "sleep", lambda _: pytest.fail("unexpected retry"))
    suite.run(out, workspace, chunk_target=target, env_file=env)
    assert launched == set(suite.ORDER)
    assert len(suite.rows(out / "scores.full.jsonl")) == 2400


def test_demo_answer_path(tmp_path, monkeypatch, capsys):
    def generate(self, *args, **kwargs):
        tool = SimpleNamespace(
            id="demo",
            type="function",
            function=SimpleNamespace(
                name="answer", arguments=json.dumps({"answer": "Bring a raincoat."})
            ),
        )
        return GeneratedTurn(
            content="",
            reasoning="",
            tool_calls=[tool],
            prompt_tokens=1,
            completion_tokens=1,
            latency_s=0.0,
        )

    env = tmp_path / ".env"
    env.touch()
    monkeypatch.setattr(MemSeekerAgent, "_generate", generate)
    monkeypatch.setattr(demo, "default_workspace_dir", lambda: tmp_path)
    monkeypatch.setenv("MEMSEEKER_WORKSPACE", str(tmp_path))
    monkeypatch.setattr("sys.argv", ["demo", "--answer", "--env", str(env)])
    demo.main()
    assert "Bring a raincoat." in capsys.readouterr().out
