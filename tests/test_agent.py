from __future__ import annotations

import json
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from memseeker.src.agent import AgentConfig, MemSeekerAgent
from memseeker.src.chunking import AdaptiveChunkConfig, chunk_documents
from memseeker.src.history import build_search_messages, build_summary_messages
from memseeker.src.memory import (
    L0Memory,
    L1CitationFIFO,
    L2History,
    execute_l0_file_tool,
    citations_in_known,
)
from memseeker.src.parse import parse_native_tool_calls, validate_phase_actions
from memseeker.src.prompt_block import build_phase_system_prompt
from memseeker.src.indexing import child_index_dir, ensure_child_index
from memseeker.src.embedding import LocalEmbeddingSearch
from memseeker.src.index_registry import IndexRegistry
from memseeker.src.tools import (
    ToolRuntime,
    build_tool_schemas,
    render_retrieval_results,
    schemas_for_phase,
    write_retrieval_corpus_view,
)
from memseeker.src.workspace import corpus_workspace_dir, default_workspace_dir


class _FixtureBM25:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs

    def search(self, query: str, topk: int = 10) -> list[dict]:
        del query
        return [
            {
                "line": index,
                "contents": doc["contents"],
                "score": 1.0 / index,
            }
            for index, doc in enumerate(self.docs[:topk], start=1)
        ]


def _tool_call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"call_{name}",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


def _response(name: str, arguments: dict, *, reasoning: str = "private") -> SimpleNamespace:
    message = SimpleNamespace(
        content="",
        reasoning_content=reasoning,
        tool_calls=[_tool_call(name, arguments)],
    )
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


class MemoryTests(unittest.TestCase):
    def test_registry_invalidates_changed_source_and_tracks_ready_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            with IndexRegistry(root / "registry.sqlite3") as registry:
                first = registry.materialized(
                    benchmark="bench",
                    episode_id="episode",
                    corpus_key="bench::episode",
                    source_dir=source,
                    source_sha256="old",
                    n_parent_docs=2,
                )
                self.assertEqual(first.status, "materialized")
                registry.indexed(
                    "bench", "episode", index_dir=root / "index", n_chunks=3
                )
                registry.ready(
                    "bench", "episode", embedding_model="bge-m3",
                    embedding_dimension=1024,
                )
                ready = registry.get_by_key("bench::episode")
                self.assertIsNotNone(ready)
                self.assertEqual(ready.status, "ready")
                changed = registry.materialized(
                    benchmark="bench",
                    episode_id="episode",
                    corpus_key="bench::episode",
                    source_dir=source,
                    source_sha256="new",
                    n_parent_docs=2,
                )
                self.assertEqual(changed.status, "materialized")
                self.assertEqual(changed.n_chunks, 0)

    def test_embedding_read_only_mode_never_builds_missing_corpus_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            retriever = LocalEmbeddingSearch(
                [{"id": "R1.1", "contents": "evidence"}],
                corpus_dir=Path(tmp),
                base_urls=("http://127.0.0.1:1/v1",),
                require_cached=True,
            )
            with self.assertRaises(FileNotFoundError):
                retriever.ensure_index()

    def test_controller_search_uses_explicit_topk(self) -> None:
        docs = [
            {"id": str(index), "ref": f"R{index}.1", "contents": f"item {index}"}
            for index in range(1, 13)
        ]
        runtime = ToolRuntime(
            corpus_dir=Path("."),
            docs=docs,
            bm25=_FixtureBM25(docs),
            bm25_topk=3,
            search_mode="bm25",
        )
        payload = runtime.execute_controller_search(
            query="question",
            topk=10,
        )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["n_returned"], 10)

    def test_summary_prompt_numbers_all_l0_sections_uniformly(self) -> None:
        prompt = build_phase_system_prompt(phase="summary", iteration=1)
        self.assertIn(
            "# Gaps\n1. short missing information need",
            prompt,
        )
        self.assertIn("remove resolved gaps", prompt)
        self.assertNotIn("gap_id", prompt)
        self.assertNotIn("active", prompt)
        self.assertIn(
            "Known and gap items use contiguous",
            prompt,
        )

    def test_prompt_declares_literal_single_line_corpus_abi(self) -> None:
        prompt = build_phase_system_prompt(phase="search", iteration=1)
        self.assertNotIn("gap_id", prompt)
        self.assertNotIn("Parallel calls pursue", prompt)
        self.assertIn("# Immutable corpus format", prompt)
        self.assertIn("[R<parent>.<chunk>] <single-line text>", prompt)
        self.assertIn("citation is literal", prompt)
        self.assertNotIn("corpus.jsonl", prompt)

    def test_defaults_to_1024_adaptive_corpus_chunks(self) -> None:
        config = AgentConfig()
        self.assertEqual(config.search_mode, "rrf")
        self.assertTrue(config.speculative_retrieval)
        chunk_config = config.resolved_chunk_config()
        self.assertEqual(
            (
                chunk_config.target_tokens,
                chunk_config.min_tokens,
                chunk_config.max_tokens,
                chunk_config.overlap_tokens,
            ),
            (1024, 768, 1432, 0),
        )
        self.assertEqual(config.resolved_workspace_dir(), default_workspace_dir())

    def test_workspace_isolates_corpora_and_child_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "workspace"
            first = root / "one" / "same-name"
            second = root / "two" / "same-name"
            first_cache = corpus_workspace_dir(workspace, first)
            second_cache = corpus_workspace_dir(workspace, second)

        self.assertNotEqual(first_cache, second_cache)
        self.assertEqual(first_cache.parent, workspace.resolve() / "corpora")
        config = AdaptiveChunkConfig(1024, 768, 1432, 64)
        self.assertEqual(
            child_index_dir(first, config, workspace_dir=workspace).parent,
            first_cache / "indexes",
        )

    @unittest.skipUnless(
        importlib.util.find_spec("bm25s") and importlib.util.find_spec("Stemmer"),
        "BM25 runtime dependencies are not installed",
    )
    def test_child_corpus_and_bm25_are_reused_from_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            docs = [
                {
                    "id": "record-1",
                    "contents": "alpha beta gamma delta epsilon " * 20,
                }
            ]
            (source / "corpus.jsonl").write_text(
                json.dumps(docs[0]) + "\n",
                encoding="utf-8",
            )
            config = AdaptiveChunkConfig(
                target_tokens=12,
                min_tokens=8,
                max_tokens=16,
                overlap_tokens=2,
            )
            workspace = root / "workspace"
            first = ensure_child_index(
                corpus_dir=source,
                parent_docs=docs,
                chunk_config=config,
                tokenizer=None,
                workspace_dir=workspace,
            )
            second = ensure_child_index(
                corpus_dir=source,
                parent_docs=docs,
                chunk_config=config,
                tokenizer=None,
                workspace_dir=workspace,
            )

            self.assertTrue(first.rebuilt)
            self.assertFalse(second.rebuilt)
            self.assertEqual(first.index_dir, second.index_dir)
            self.assertTrue((first.index_dir / "chunks.jsonl").is_file())
            self.assertTrue((first.corpus_dir / "corpus.txt").is_file())
            self.assertFalse((first.corpus_dir / "corpus.jsonl").exists())
            self.assertTrue((first.index_dir / "bm25" / "params.index.json").is_file())
            self.assertTrue((first.index_dir.parents[1] / "source.json").is_file())
            self.assertFalse((source / "bm25_chunks").exists())

    def test_l0_supports_write_file_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "l0.txt"
            l0 = L0Memory()
            path.write_text(l0.render(), encoding="utf-8")
            execute_l0_file_tool(
                l0,
                path,
                name="write_file",
                arguments={
                    "path": "l0.txt",
                    "content": (
                        "# Known\n1. launch is Monday [R1]\n\n"
                        "# Gaps\n1. final launch day\n"
                    ),
                },
            )
            before = execute_l0_file_tool(
                l0,
                path,
                name="write_file",
                arguments={
                    "path": "l0.txt",
                    "content": (
                        "# Known\n1. launch moved to Tuesday [R2]\n\n"
                        "# Gaps\n1. confirm launch time\n"
                    )
                },
            )
            self.assertEqual(before["known"], ["launch is Monday [R1]"])
            self.assertEqual(l0.known, ["launch moved to Tuesday [R2]"])
            self.assertEqual(l0.gaps, ["confirm launch time"])
            self.assertEqual(path.read_text(encoding="utf-8"), l0.render())

    def test_l0_rejects_invalid_format_and_accepts_noop_signal(self) -> None:
        l0 = L0Memory()
        with self.assertRaises(ValueError):
            l0.replace_from_text("[known]\n[gap]\n")
        with self.assertRaises(ValueError):
            l0.replace_from_text(
                "# Known\n1. uncited fact\n\n# Gaps\n"
            )
        with self.assertRaises(ValueError):
            l0.replace_from_text(
                "# Known\n2. skipped numbering (R1)\n\n# Gaps\n"
            )
        with self.assertRaisesRegex(ValueError, "contiguous numbering"):
            l0.replace_from_text(
                "# Known\n\n# Gaps\n2. skipped gap number\n"
            )
        self.assertIsNone(l0.replace_from_text(l0.render()))

    def test_l0_and_l1_recognize_both_citation_styles_anywhere(self) -> None:
        l0 = L0Memory()
        l0.replace_from_text(
            "# Known\n"
            "1. (R2, r1) grouped citations before the fact\n"
            "2. citation [r3, R2] inside the fact, not at its end\n"
            "3. mixed (r1) and [R3] citations continue here\n"
            "4. child chunk citation (R2.1) is supported\n"
            "\n# Gaps\n"
        )
        self.assertEqual(citations_in_known(l0.known), ["2", "1", "3", "2.1"])

        l1 = L1CitationFIFO(
            docs=[
                *[{"contents": f"record {index}"} for index in range(1, 4)],
                {"ref": "R2.1", "contents": "child record"},
            ]
        )
        l1.observe([{"ok": True, "text_1": f"[R{i}] record {i}"} for i in range(1, 4)]
                   + [{"ok": True, "text_1": "[R2.1] child record"}])
        l1.sync(l0.known)
        self.assertEqual(l1.refs, ["[R2]", "[R1]", "[R3]", "[R2.1]"])

        with self.assertRaises(ValueError):
            L0Memory().replace_from_text(
                "# Known\n1. mismatched citation (R1]\n\n# Gaps\n"
            )

    def test_l1_is_known_citation_fifo_with_capacity_ten(self) -> None:
        docs = [{"contents": f"record {index}"} for index in range(1, 13)]
        l1 = L1CitationFIFO(docs=docs)
        l1.observe([{"ok": True, "text_1": f"[R{i}] record {i}"} for i in range(1, 13)])
        l1.sync([f"fact {index} [R{index}]" for index in range(1, 12)])
        self.assertEqual(l1.refs, [f"[R{index}]" for index in range(2, 12)])
        l1.sync(
            [
                *[f"fact {index} [R{index}]" for index in range(2, 12) if index != 3],
                "new fact [R12]",
            ]
        )
        self.assertEqual(l1.refs[-1], "[R12]")
        self.assertNotIn("[R3]", l1.refs)
        self.assertEqual(len(l1.records()), 10)

    def test_gap_has_no_tool_history_or_terminal_status(self) -> None:
        l0 = L0Memory()
        l0.seed_root_gap("q")
        self.assertEqual(l0.to_dict()["gaps"], ["Evidence needed to answer: q"])
        l0.replace_from_text("# Known\n# Gaps\n1. date\n2. location\n")
        self.assertEqual(l0.gaps, ["date", "location"])
        self.assertIsNone(l0.replace_from_text(l0.render()))
        l0.replace_from_text("# Known\n1. May (R1.1)\n# Gaps\n1. location\n")
        self.assertEqual(l0.gaps, ["location"])
        self.assertNotIn("Failed attempts", l0.render())
        with self.assertRaises(ValueError):
            l0.replace_from_text(l0.render() + "   Failed attempts:\n")

    def test_l2_tracks_outcomes_for_each_parallel_call(self) -> None:
        l2 = L2History()
        l2.append_iteration(
            iteration=3,
            calls=[("search", {"query": str(i)}) for i in range(4)],
            payloads=[
                dict(ok=True, n_returned=0),
                dict(ok=True, n_returned=1, ref_ids=["1.1"], truncated=True),
                dict(ok=True, n_returned=2, ref_ids=["2.1"]),
                dict(ok=False, error="not copied into memory"),
            ],
            promoted_refs={"1.1"},
        )
        self.assertEqual(len(l2.items), 4)
        self.assertTrue(l2.items[1].truncated)
        self.assertEqual([item.feedback for item in l2.items], [
            "no matching items returned", "returned evidence was promoted into known",
            "returned evidence was not promoted into known", "tool execution failed",
        ])
        self.assertNotIn("not copied", l2.render())

    def test_l0_file_edit_rejects_citations_missing_from_l1_catalog(self) -> None:
        l0 = L0Memory()
        l1 = L1CitationFIFO(
            docs=[{"ref": "R1.1", "contents": "child evidence"}]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "l0.txt"
            path.write_text(l0.render(), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"not resolvable.*\[R1\]"):
                execute_l0_file_tool(
                    l0,
                    path,
                    name="write_file",
                    arguments={
                        "path": "l0.txt",
                        "content": (
                            "# Known\n1. parent citation is ambiguous (R1)\n\n"
                            "# Gaps\n"
                        ),
                    },
                    citation_catalog=l1.catalog_refs,
                )
            self.assertEqual(l0.known, [])
            self.assertEqual(path.read_text(encoding="utf-8"), l0.render())

            execute_l0_file_tool(
                l0,
                path,
                name="write_file",
                arguments={
                    "path": "l0.txt",
                    "content": (
                        "# Known\n1. child citation resolves (R1.1)\n\n"
                        "# Gaps\n"
                    ),
                },
                citation_catalog=l1.catalog_refs,
            )
            self.assertEqual(l1.catalog_refs, {"1.1"})

    def test_l2_has_only_compact_metadata(self) -> None:
        l2 = L2History(request_max_tokens=5)
        l2.append_iteration(
            iteration=2,
            calls=[("search", {"query": "a" * 100})],
            payloads=[
                {
                    "ok": True,
                    "n_returned": 2,
                    "ref_ids": [1, 2],
                    "text_1": "raw secret one",
                    "text_2": "raw secret two",
                }
            ],
            promoted_refs={"2"},
        )
        rendered = l2.render()
        self.assertIn("[iter 2] [search]", rendered)
        self.assertIn("status=success returned=2 promoted=[R2]", rendered)
        self.assertIn("[truncated]", rendered)
        self.assertNotIn("raw secret", rendered)
        self.assertNotIn("reasoning", json.dumps(l2.to_dict()))


class PromptAndToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            {"contents": "kept evidence"},
            {"contents": "discard-me raw result"},
        ]
        self.l0 = L0Memory()
        self.l1 = L1CitationFIFO(self.docs)
        self.l2 = L2History()

    def test_tool_schemas_are_file_edit_based_and_phase_filtered(self) -> None:
        schemas = build_tool_schemas()
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas],
            ["search", "bash", "write_file", "answer"],
        )
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas_for_phase(schemas, "search")],
            ["search", "bash"],
        )
        self.assertEqual(
            [schema["function"]["name"] for schema in schemas_for_phase(schemas, "summary")],
            ["write_file", "answer"],
        )
        self.assertEqual(
            schemas[2]["function"]["parameters"]["properties"]["path"]["enum"],
            ["l0.txt"],
        )
        self.assertEqual(
            schemas[0]["function"]["parameters"]["required"],
            ["query"],
        )
        self.assertEqual(
            schemas[1]["function"]["parameters"]["required"],
            ["script"],
        )

    def test_search_context_has_l2_but_no_result_block(self) -> None:
        messages = build_search_messages(
            question="q",
            system_prompt="Return exactly three dated items.",
            l0=self.l0,
            l1=self.l1,
            l2=self.l2,
            iteration=1,
            max_iterations=15,
            max_parallel_retrievals=4,
        )
        user = messages[1]["content"]
        self.assertIn("Return exactly three dated items.", messages[0]["content"])
        self.assertNotIn("Return exactly three dated items.", user)
        self.assertIn("# L2: compact retrieval history", user)
        self.assertNotIn("# Current retrieval result", user)

    def test_summary_context_has_result_but_no_l2_block(self) -> None:
        messages = build_summary_messages(
            question="q",
            l0=self.l0,
            l1=self.l1,
            retrieval_result="unique ephemeral result",
            iteration=1,
            max_iterations=15,
            max_parallel_retrievals=4,
        )
        user = messages[1]["content"]
        self.assertIn("# Current retrieval result", user)
        self.assertIn("unique ephemeral result", user)
        self.assertNotIn("# L2: compact retrieval history", user)

    def test_parallel_results_do_not_share_a_token_cap(self) -> None:
        calls = [
            ("search", {"query": "x"}),
            ("bash", {"script": "rg x"}),
        ]
        payloads = [
            {"ok": True, "n_returned": 1, "text_1": "a" * 20_000},
            {"ok": True, "n_returned": 1, "text_1": "b" * 20_000},
        ]
        rendered = render_retrieval_results(calls, payloads)
        self.assertIn("a" * 20_000, rendered)
        self.assertIn("b" * 20_000, rendered)

    def test_chunk_refs_are_preserved_across_search_l1_and_bash_view(self) -> None:
        docs = [
            {"ref": "R5.1", "contents": "first child evidence"},
            {"ref": "R5.2", "contents": "second child evidence"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            write_retrieval_corpus_view(corpus, docs)
            runtime = ToolRuntime(
                corpus_dir=corpus,
                docs=docs,
                bm25=_FixtureBM25(docs),
            )
            payload = runtime.execute_retrieval_batch(
                [("search", {"query": "child"})]
            )[0]

            self.assertEqual(
                (corpus / "corpus.txt").read_text(encoding="utf-8"),
                "[R5.1] first child evidence\n[R5.2] second child evidence\n",
            )
            self.assertFalse((corpus / "corpus.jsonl").exists())

        self.assertEqual(payload["ref_ids"], ["5.1", "5.2"])
        self.assertTrue(payload["text_1"].startswith("[R5.1]"))
        l1 = L1CitationFIFO(docs=docs)
        l1.observe([payload])
        l1.sync(["supported by child (R5.2)"])
        self.assertEqual(l1.refs, ["[R5.2]"])
        self.assertIn("second child evidence", l1.render())

    def test_bash_does_not_duplicate_literal_corpus_ref(self) -> None:
        docs = [{"ref": "R5.1", "contents": "child evidence"}]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            write_retrieval_corpus_view(corpus, docs)
            runtime = ToolRuntime(
                corpus_dir=corpus,
                docs=docs,
                bm25=_FixtureBM25(docs),
            )
            completed = SimpleNamespace(
                returncode=0,
                stdout="1:[R5.1] child evidence\n",
                stderr="",
            )
            with patch("memseeker.src.tools.subprocess.run", return_value=completed):
                payload = runtime._bash(
                    {"script": "rg -n child corpus.txt"}
                )

        self.assertEqual(payload["text_1"], "[R5.1] child evidence")

    def test_bash_replaces_invalid_utf8_in_corpus_output(self) -> None:
        docs = [{"ref": "R1.1", "contents": "evidence"}]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp)
            write_retrieval_corpus_view(corpus, docs)
            runtime = ToolRuntime(
                corpus_dir=corpus,
                docs=docs,
                bm25=_FixtureBM25(docs),
            )
            completed = SimpleNamespace(
                returncode=0,
                stdout="1: damaged \ufffd evidence\n",
                stderr="",
            )
            with patch("memseeker.src.tools.subprocess.run", return_value=completed) as run:
                payload = runtime._bash(
                    {"script": "rg evidence corpus.txt"}
                )

        self.assertTrue(payload["ok"])
        self.assertIn("\ufffd", payload["text_1"])
        self.assertEqual(run.call_args.kwargs["encoding"], "utf-8")
        self.assertEqual(run.call_args.kwargs["errors"], "replace")

    def test_rrf_uses_persistent_embedding_cache_for_child_docs(self) -> None:
        docs = [
            {"ref": "R5.1", "contents": "lexical evidence"},
            {"ref": "R5.2", "contents": "semantic evidence"},
        ]

        class FixtureEmbedding:
            def search(self, query: str, topk: int = 10) -> list[dict]:
                del query, topk
                return [
                    {"line": 2, "contents": docs[1]["contents"], "score": 0.9},
                    {"line": 1, "contents": docs[0]["contents"], "score": 0.8},
                ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime_view = root / "runtime"
            cache_dir = root / "persistent-child-index"
            write_retrieval_corpus_view(runtime_view, docs)
            with patch(
                "memseeker.src.tools.get_shared_embedding_search",
                return_value=FixtureEmbedding(),
            ) as get_embedding:
                runtime = ToolRuntime(
                    corpus_dir=runtime_view,
                    docs=docs,
                    bm25=_FixtureBM25(docs),
                    search_mode="rrf",
                    embedding_cache_dir=cache_dir,
                    embedding_base_urls=("http://127.0.0.1:18080/v1",),
                )
                payload = runtime.execute_retrieval_batch(
                    [("search", {"query": "evidence"})]
                )[0]

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["source"], "rrf")
        self.assertEqual(set(payload["ref_ids"]), {"5.1", "5.2"})
        self.assertEqual(get_embedding.call_args.args[0], cache_dir.resolve())

    def test_parser_enforces_phase_composition(self) -> None:
        actions = parse_native_tool_calls(
            content="",
            tool_calls=[
                _tool_call("search", {"query": "one"}),
                _tool_call("bash", {"script": "rg one corpus.txt"}),
            ],
        )
        self.assertIsNone(
            validate_phase_actions(actions, phase="search", max_parallel_retrievals=2)
        )
        self.assertIsNotNone(validate_phase_actions(actions, phase="summary"))


class AgentLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch(
            "memseeker.src.agent.ensure_child_index",
            side_effect=self._fixture_child_index,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _fixture_child_index(**kwargs) -> SimpleNamespace:
        chunks = chunk_documents(
            kwargs["parent_docs"],
            config=kwargs["chunk_config"],
            tokenizer=kwargs.get("tokenizer"),
        )
        index_dir = Path(kwargs["workspace_dir"]) / "fixture-child-index"
        corpus_dir = index_dir / "corpus"
        write_retrieval_corpus_view(corpus_dir, chunks)
        return SimpleNamespace(
            chunks=chunks,
            bm25=None,
            index_dir=index_dir,
            corpus_dir=corpus_dir,
            rebuilt=False,
        )

    def _corpus(self, root: Path) -> Path:
        corpus = root / "corpus"
        corpus.mkdir()
        docs = [
            {"id": "1", "contents": "kept evidence"},
            {"id": "2", "contents": "discard-me raw result"},
        ]
        (corpus / "corpus.jsonl").write_text(
            "".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8"
        )
        (corpus / "corpus.txt").write_text(
            "\n".join(doc["contents"] for doc in docs) + "\n", encoding="utf-8"
        )
        return corpus

    def test_loop_alternates_phases_and_does_not_propagate_raw_result(self) -> None:
        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                index = len(self.requests)
                if index == 1:
                    return _response("search", {"query": "launch evidence"})
                if index == 2:
                    return _response(
                        "write_file",
                        {
                            "path": "l0.txt",
                            "content": (
                                "# Known\n1. answer premise [R1.1]\n\n"
                                "# Gaps\n1. confirm final state\n"
                            ),
                        },
                    )
                if index == 3:
                    return _response("search", {"query": "final state"})
                return _response("answer", {"answer": "done"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=6,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25(
                    [
                        {"contents": "kept evidence"},
                        {"contents": "discard-me raw result"},
                    ]
                ),
            ):
                result = agent.run(
                    "What happened?",
                    corpus,
                    memory_dir=root / "memory",
                )
            self.assertEqual(
                {path.name for path in (root / "memory").iterdir()},
                {"l0.txt", "l1.json", "l2.json"},
            )

        self.assertEqual(result.prediction, "done")
        self.assertEqual(result.finish_reason, "terminate")
        self.assertEqual(result.budget_used, 4)
        self.assertEqual(result.n_llm_calls, 4)
        self.assertNotIn("tools", result.to_dict())
        tool_surfaces = [
            [tool["function"]["name"] for tool in request["tools"]]
            for request in llm.requests
        ]
        self.assertEqual(
            tool_surfaces,
            [
                ["search", "bash"],
                ["write_file", "answer"],
                ["search", "bash"],
                ["write_file", "answer"],
            ],
        )
        self.assertEqual(
            [request["tool_choice"] for request in llm.requests],
            ["required", "required", "required", "required"],
        )
        first_summary_user = llm.requests[1]["messages"][1]["content"]
        second_search_user = llm.requests[2]["messages"][1]["content"]
        self.assertIn("discard-me raw result", first_summary_user)
        self.assertNotIn("discard-me raw result", second_search_user)
        self.assertNotIn("private", second_search_user)
        self.assertNotIn("# L2: compact retrieval history", first_summary_user)
        self.assertIn("promoted=[R1.1]", second_search_user)
        self.assertNotIn("kept evidence\ndiscard-me", json.dumps(result.l2))

    def test_speculative_retrieval_starts_with_summary_and_keeps_iteration_accounting(self) -> None:
        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                return _response("answer", {"answer": "done from first result"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=2,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25(
                    [
                        {"contents": "kept evidence"},
                        {"contents": "discard-me raw result"},
                    ]
                ),
            ):
                result = agent.run("What happened?", corpus)

        self.assertEqual(result.prediction, "done from first result")
        self.assertEqual(result.budget_used, 2)
        self.assertEqual(result.n_searches, 1)
        self.assertEqual(result.n_llm_calls, 1)
        self.assertTrue(result.speculative_retrieval_enabled)
        self.assertTrue(result.speculative_retrieval_used)
        self.assertEqual(len(llm.requests), 1)
        self.assertEqual(
            [tool["function"]["name"] for tool in llm.requests[0]["tools"]],
            ["answer"],
        )
        first_user = llm.requests[0]["messages"][1]["content"]
        self.assertIn("discard-me raw result", first_user)
        retrieval = next(step for step in result.steps if step["type"] == "retrieval")
        self.assertTrue(retrieval["speculative"])
        self.assertEqual(result.l2[0]["request"], "What happened?")

    def test_tool_failure_gets_free_retry_with_ephemeral_feedback(self) -> None:
        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                if len(kwargs["tools"]) == 1:
                    return _response("answer", {"answer": "done"})
                if len(self.requests) == 1:
                    return _response("search", {"query": ""})
                if len(self.requests) == 2:
                    return _response("search", {"query": "concrete entity"})
                return _response(
                    "write_file",
                    {
                        "path": "l0.txt",
                        "content": (
                            "# Known\n\n"
                            "# Gaps\n1. use a concrete entity query\n"
                        ),
                    },
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=3,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25([]),
            ):
                result = agent.run("q", corpus)
        self.assertEqual(len(llm.requests), 4)
        self.assertEqual(result.finish_reason, "terminate")
        self.assertEqual(result.budget_used, 3)
        self.assertEqual([i["tool_return"]["status"] for i in result.l2],
                         ["failed", "success"])
        retry_user = llm.requests[1]["messages"][1]["content"]
        self.assertIn("# Error feedback (ephemeral retry only)", retry_user)
        self.assertIn("search query must not be empty", retry_user)
        self.assertNotIn("Error feedback", json.dumps(result.l2))

    def test_summary_wrong_phase_call_retries_then_commits_file(self) -> None:
        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                if len(kwargs["tools"]) == 1:
                    return _response("answer", {"answer": "done"})
                if len(self.requests) == 1:
                    return _response("search", {"query": "evidence"})
                if len(self.requests) == 2:
                    return _response("search", {"query": "wrong phase"})
                return _response(
                    "write_file",
                    {
                        "path": "l0.txt",
                        "content": (
                            "# Known\n1. supported fact [R1.1]\n\n"
                            "# Gaps\n1. next premise\n"
                        ),
                    },
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=3,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25([{"contents": "kept evidence"}]),
            ):
                result = agent.run("q", corpus)
        self.assertEqual(result.finish_reason, "terminate")
        self.assertEqual(result.budget_used, 3)
        self.assertEqual(result.n_file_edits, 1)
        self.assertIn(
            "summary phase accepts only write_file/answer",
            llm.requests[2]["messages"][1]["content"],
        )
        self.assertEqual([item["tool_name"] for item in result.l2], ["search"])

    def test_summary_format_errors_get_two_retries_without_forcing_answer(self) -> None:
        invalid_content = (
            "# Known\n- supported fact (R1.1)\n\n"
            "# Gaps\n- next premise\n"
        )
        valid_content = (
            "# Known\n1. supported fact (R1.1)\n\n"
            "# Gaps\n1. next premise\n"
        )

        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                if len(kwargs["tools"]) == 1:
                    return _response("answer", {"answer": "done"})
                if len(self.requests) == 1:
                    return _response("search", {"query": "evidence"})
                if len(self.requests) in {2, 3}:
                    return _response(
                        "write_file",
                        {"path": "l0.txt", "content": invalid_content},
                    )
                return _response(
                    "write_file",
                    {"path": "l0.txt", "content": valid_content},
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=3,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25([{"contents": "kept evidence"}]),
            ):
                result = agent.run("q", corpus)

        self.assertEqual(result.finish_reason, "terminate")
        self.assertEqual(result.budget_used, 3)
        self.assertEqual(result.n_file_edits, 1)
        self.assertEqual(len(llm.requests), 5)
        self.assertEqual(
            [tool["function"]["name"] for tool in llm.requests[-2]["tools"]],
            ["write_file", "answer"],
        )
        self.assertEqual(llm.requests[-2]["tool_choice"], "required")
        for request in llm.requests[2:4]:
            feedback = request["messages"][1]["content"]
            self.assertIn("# Error feedback (ephemeral retry only)", feedback)
            self.assertIn("must use contiguous numbering", feedback)
            self.assertIn("attempted_calls:", feedback)
        errors = [
            step for step in result.steps if step.get("type") == "error_feedback"
        ]
        self.assertEqual(len(errors), 2)
        self.assertEqual(result.memory["known"], ["supported fact (R1.1)"])

    def test_unresolvable_summary_citation_gets_error_retry(self) -> None:
        invalid_content = (
            "# Known\n1. ambiguous parent citation (R1)\n\n"
            "# Gaps\n1. next premise\n"
        )
        valid_content = (
            "# Known\n1. resolvable child citation (R1.1)\n\n"
            "# Gaps\n1. next premise\n"
        )

        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                if len(kwargs["tools"]) == 1:
                    return _response("answer", {"answer": "done"})
                if len(self.requests) == 1:
                    return _response("search", {"query": "evidence"})
                if len(self.requests) == 2:
                    return _response(
                        "write_file", {"path": "l0.txt", "content": invalid_content}
                    )
                return _response(
                    "write_file", {"path": "l0.txt", "content": valid_content}
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            docs = [
                {"id": "1", "ref": "R1.1", "contents": "kept evidence"},
                {"id": "2", "ref": "R2.1", "contents": "discard-me raw result"},
            ]
            (corpus / "corpus.jsonl").write_text(
                "".join(json.dumps(doc) + "\n" for doc in docs),
                encoding="utf-8",
            )
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=3,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25([{"contents": "kept evidence"}]),
            ):
                result = agent.run("q", corpus)

        self.assertEqual(len(llm.requests), 4)
        self.assertEqual(result.n_file_edits, 1)
        self.assertEqual(result.memory["known"], ["resolvable child citation (R1.1)"])
        self.assertEqual(result.l1["refs"], ["[R1.1]"])
        feedback = llm.requests[2]["messages"][1]["content"]
        self.assertIn("# Error feedback (ephemeral retry only)", feedback)
        self.assertIn("not resolvable in the active corpus catalog", feedback)
        errors = [
            step for step in result.steps if step.get("type") == "error_feedback"
        ]
        self.assertEqual(len(errors), 1)

    def test_repeats_noops_empty_gaps_and_stagnation_allow_more_search(self) -> None:
        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self):
                self.requests = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                n = len(self.requests)
                if n % 2:
                    return _response("search", {"query": "evidence"})
                if n == 10:
                    return _response("answer", {"answer": "done"})
                content = "# Known\n\n# Gaps\n"
                if n != 6:
                    content += "1. Evidence needed to answer: q\n"
                return _response("write_file", {"path": "l0.txt", "content": content})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            agent = MemSeekerAgent(AgentConfig(
                max_budget=12, speculative_retrieval=False, api_key="x",
                base_url="http://127.0.0.1:1", workspace_dir=root / "workspace",
                search_mode="bm25",
            ))
            agent.llm = ScriptedLLM()
            with patch("memseeker.src.tools.get_shared_bm25", return_value=_FixtureBM25([])):
                result = agent.run("q", self._corpus(root))
        self.assertEqual(result.prediction, "done")
        self.assertEqual(result.budget_used, 10)
        self.assertEqual(len(result.l2), 5)
        self.assertTrue(all("gap_id" not in row for row in result.l2))
        self.assertFalse(result.steps[-1]["payload"]["forced"])
        self.assertFalse(any(s["type"] == "error_feedback" for s in result.steps))
        self.assertIn("no matching items returned", agent.llm.requests[8]["messages"][1]["content"])

    def test_real_l0_edit_resets_noop_round_counter(self) -> None:
        empty_l0 = (
            "# Known\n\n# Gaps\n"
            "1. Evidence needed to answer: q\n"
        )
        changed_l0 = (
            "# Known\n1. supported fact (R1.1)\n\n"
            "# Gaps\n1. next premise\n"
        )

        class ScriptedLLM:
            using_backup = False
            model = "scripted"

            def __init__(self) -> None:
                self.requests: list[dict] = []

            def chat_completions_create(self, **kwargs):
                self.requests.append(kwargs)
                index = len(self.requests)
                if index == 7:
                    return _response("answer", {"answer": "done"})
                if index in {1, 3, 5}:
                    queries = {
                        1: "alpha launch facts",
                        3: "unrelated sleep timeline",
                        5: "third cooking preference",
                    }
                    return _response(
                        "search", {"query": queries[index]}
                    )
                if index == 2:
                    content = empty_l0
                else:
                    content = changed_l0
                return _response(
                    "write_file",
                    {"path": "l0.txt", "content": content},
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = self._corpus(root)
            agent = MemSeekerAgent(
                AgentConfig(
                    max_budget=7,
                    speculative_retrieval=False,
                    api_key="x",
                    base_url="http://127.0.0.1:1",
                    workspace_dir=root / "workspace",
                    search_mode="bm25",
                )
            )
            llm = ScriptedLLM()
            agent.llm = llm
            with patch(
                "memseeker.src.tools.get_shared_bm25",
                return_value=_FixtureBM25([{"contents": "kept evidence"}]),
            ):
                result = agent.run("q", corpus)

        self.assertEqual(result.finish_reason, "terminate")
        self.assertEqual(result.budget_used, 7)
        self.assertEqual(result.n_file_edits, 1)
        noops = [step for step in result.steps if step.get("type") == "summary_noop"]
        self.assertEqual(
            [step["consecutive_noop_rounds"] for step in noops],
            [1, 1],
        )
        self.assertFalse(
            any(step.get("type") == "error_feedback" for step in result.steps)
        )


if __name__ == "__main__":
    unittest.main()
