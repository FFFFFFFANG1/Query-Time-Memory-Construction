#!/usr/bin/env python3
"""Build all normalized benchmark retrieval caches once, with resume support."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from bench.env import default_env_path, first_nonempty, load_env_file
from bench.io import load_dataset
from bench.progress import TerminalProgress
from bench.schema import validate_dataset

from .chunking import TURN_CHUNK_CONFIG, benchmark_chunks, default_tokenizer
from .embedding import LocalEmbeddingSearch, normalize_base_urls
from .index_adapter import BenchmarkIndexAdapter
from .corpus import prepare_parents
from .modes import MEMORY_BENCHMARKS, benchmark_mode
from .turns import DIALOGUE, restore_message_offsets
from .workspace import default_workspace_dir
from .index_registry import IndexRegistry
from .indexing import ensure_child_index


BENCHMARK_FILES = (
    "ama",
    "beam",
    "clbench",
    "clbench-life",
    "locomo-refined",
    "longmemeval",
    "memora",
    "hotpotqa-shared",
)


def corpus_key(benchmark: str, episode_id: str) -> str:
    return f"{benchmark}::{episode_id}"


def _slug(value: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "episode"
    suffix = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{clean[:80]}-{suffix}"


def _parent_doc(memory: dict[str, Any]) -> dict[str, Any]:
    text = str(memory.get("text") or "")
    created_at = str(memory.get("created_at") or "").strip()
    contents = f"created_at: {created_at}\n{text}" if created_at else text
    return {
        "id": str(memory.get("id") or ""),
        "contents": contents,
        "created_at": created_at,
        "metadata": memory.get("metadata") or {},
    }


def _serialize_docs(docs: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        for doc in docs
    )


def _write_if_changed(path: Path, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    if path.is_file():
        current = hashlib.sha256(path.read_bytes()).hexdigest()
        if current == digest:
            return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return digest


class BenchmarkIndexBuilder:
    def __init__(
        self,
        *,
        workspace: Path,
        registry: IndexRegistry,
        embedding_base_urls: tuple[str, ...],
        embedding_model: str,
        embedding_api_key: str,
        embedding_batch_size: int,
        embedding_timeout: float,
        force: bool = False,
        bm25_only: bool = False,
        chunk_target: int = 1024,
    ) -> None:
        self.workspace = workspace.resolve()
        self.registry = registry
        self.embedding_base_urls = embedding_base_urls
        self.embedding_model = embedding_model
        self.embedding_api_key = embedding_api_key
        self.embedding_batch_size = embedding_batch_size
        self.embedding_timeout = embedding_timeout
        self.force = force
        self.bm25_only = bm25_only
        self.chunk_config = benchmark_chunks(chunk_target)
        self.tokenizer = default_tokenizer()
        self._source_guard = threading.Lock()
        self._source_locks: dict[str, threading.Lock] = {}

    def build_episode(
        self, benchmark: str, episode: dict[str, Any],
    ) -> tuple[str, bool, int, int]:
        docs = prepare_parents(
            [_parent_doc(item) for item in episode["memories"]],
            benchmark_mode(benchmark),
            require_turns=benchmark in DIALOGUE,
        )
        digest = hashlib.sha256(_serialize_docs(docs)).hexdigest()
        with self._source_guard:
            lock = self._source_locks.setdefault(digest, threading.Lock())
        with lock:
            # Reuse identical immutable corpora, retaining a distinct episode key
            # for causal HET isolation. Validate files before adopting an alias.
            if not self.force:
                for cached in self.registry.all():
                    if (
                        cached.source_sha256 != digest
                        or cached.status != "ready"
                        or cached.embedding_model != self.embedding_model
                    ):
                        continue
                    adapter = BenchmarkIndexAdapter(self.registry.path, chunk_target=self.chunk_config.target_tokens)
                    try:
                        adapter.resolve(
                            corpus_key=cached.corpus_key,
                            embedding_model=self.embedding_model,
                        )
                    except Exception:
                        continue
                    finally:
                        adapter.close()
                    episode_id = str(episode["episode_id"])
                    key = corpus_key(benchmark, episode_id)
                    if key == cached.corpus_key:
                        return key, True, cached.n_parent_docs, cached.n_chunks
                    self.registry.materialized(
                        benchmark=benchmark,
                        episode_id=episode_id,
                        corpus_key=key,
                        source_dir=cached.source_dir,
                        source_sha256=digest,
                        n_parent_docs=cached.n_parent_docs,
                    )
                    self.registry.indexed(
                        benchmark,
                        episode_id,
                        index_dir=cached.index_dir,
                        n_chunks=cached.n_chunks,
                    )
                    self.registry.ready(
                        benchmark,
                        episode_id,
                        embedding_model=self.embedding_model,
                        embedding_dimension=cached.embedding_dimension,
                    )
                    return key, True, cached.n_parent_docs, cached.n_chunks
            return self._build_episode(benchmark, episode, docs)

    def _build_episode(
        self, benchmark: str, episode: dict[str, Any], docs: list[dict[str, Any]]
    ) -> tuple[str, bool, int, int]:
        episode_id = str(episode["episode_id"])
        key = corpus_key(benchmark, episode_id)
        source_dir = self.workspace / "sources" / benchmark / _slug(episode_id)
        source_sha256 = _write_if_changed(
            source_dir / "corpus.jsonl", _serialize_docs(docs)
        )
        record = self.registry.materialized(
            benchmark=benchmark,
            episode_id=episode_id,
            corpus_key=key,
            source_dir=source_dir,
            source_sha256=source_sha256,
            n_parent_docs=len(docs),
        )

        if (
            not self.force
            and record.status == "ready"
            and (self.bm25_only or record.embedding_model == self.embedding_model)
        ):
            adapter = BenchmarkIndexAdapter(self.registry.path, chunk_target=self.chunk_config.target_tokens)
            try:
                adapter.resolve(
                    corpus_key=key, embedding_model=record.embedding_model,
                )
                return key, True, record.n_parent_docs, record.n_chunks
            except Exception:
                pass
            finally:
                adapter.close()

        bundle = ensure_child_index(
            corpus_dir=source_dir,
            parent_docs=docs,
            chunk_config=self.chunk_config,
            tokenizer=self.tokenizer,
            force=self.force,
            workspace_dir=self.workspace,
        )
        self.registry.indexed(
            benchmark,
            episode_id,
            index_dir=bundle.index_dir,
            n_chunks=len(bundle.chunks),
        )
        if self.bm25_only:
            return key, bool(not bundle.rebuilt), len(docs), len(bundle.chunks)
        # Each episode is built once. Holding completed matrices in the query
        # cache would keep gigabytes of unrelated corpora alive during indexing.
        retriever = LocalEmbeddingSearch(
            bundle.chunks,
            corpus_dir=bundle.index_dir,
            base_urls=self.embedding_base_urls,
            model=self.embedding_model,
            api_key=self.embedding_api_key,
            batch_size=self.embedding_batch_size,
            timeout=self.embedding_timeout,
        )
        rows, dimension = retriever.ensure_index()
        if rows != len(bundle.chunks):
            raise RuntimeError(f"embedding rows={rows}, chunks={len(bundle.chunks)}")
        self.registry.ready(
            benchmark,
            episode_id,
            embedding_model=self.embedding_model,
            embedding_dimension=dimension,
        )
        return key, False, len(docs), len(bundle.chunks)


def _question_rows(
    data_root: Path, benchmarks: list[str], *, query_order: str = "primary"
) -> Iterable[dict[str, Any]]:
    for name in benchmarks:
        dataset = load_dataset(data_root / f"{name}.json")
        benchmark = str(dataset["benchmark"])
        for episode in dataset["episodes"]:
            key = corpus_key(benchmark, str(episode["episode_id"]))
            questions = episode["questions"]
            controlled = bool(episode.get("metadata", {}).get("controlled_revisit"))
            if controlled:
                from bench.revisit_runtime import ordered_questions

                questions = ordered_questions(episode, query_order)
            for ordinal, item in enumerate(questions):
                idx = str(item["idx"])
                metadata = item.get("metadata") or {}
                yield {
                    "id": f"{benchmark}:{idx}",
                    "idx": idx,
                    "benchmark": benchmark,
                    "episode_id": str(episode["episode_id"]),
                    "corpus_id": key,
                    "question": str(item["question"]),
                    "system_prompt": str(metadata.get("system_prompt") or ""),
                    "gold_answers": item.get("gold_answers") or [],
                    "category": item.get("category") or "",
                    **(
                        {
                            "controlled_revisit": True,
                            "query_order": query_order,
                            "episode_query_order": ordinal,
                            "source_benchmark": episode["metadata"]["source_benchmark"],
                            "source_episode_id": episode["metadata"][
                                "source_episode_id"
                            ],
                            "cell_id": episode["metadata"]["cell_id"],
                        }
                        if controlled
                        else {}
                    ),
                }


def _write_questions(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    count = 0
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return count


def parser() -> argparse.ArgumentParser:
    repo = Path(__file__).resolve().parents[2]
    result = argparse.ArgumentParser(
        description="Prebuild chunk, BM25, and embedding indexes for the normalized bench"
    )
    result.add_argument("--data-root", type=Path, default=repo / "bench" / "data")
    result.add_argument("--workspace", type=Path, default=None, help="default: cache/index or cache/index-512")
    result.add_argument(
        "--input",
        type=Path,
        default=None,
        help="build only episodes referenced by corpus_id in this question JSONL",
    )
    result.add_argument("--env", type=Path, default=None)
    result.add_argument(
        "--benchmark",
        action="append",
        choices=(*BENCHMARK_FILES, "controlled-revisit"),
        help="build only selected benchmark(s); default: all",
    )
    result.add_argument("--parallel", type=int, default=10)
    result.add_argument("--summary-output", type=Path, default=None)
    result.add_argument("--questions-output", type=Path, default=None)
    result.add_argument(
        "--query-order",
        choices=("primary", "robustness_seed_43", "robustness_seed_44"),
        default="primary",
    )
    result.add_argument("--embedding-base-urls", default=None)
    result.add_argument("--embedding-model", default=None)
    result.add_argument("--embedding-api-key", default=None)
    result.add_argument(
        "--chunk-target", type=int, choices=(512, 1024), default=1024,
        help="Knowledge target. Memory turns always use 512.",
    )
    result.add_argument("--embedding-batch-size", type=int, default=32)
    result.add_argument("--embedding-timeout", type=float, default=120.0)
    result.add_argument("--force", action="store_true")
    result.add_argument(
        "--bm25-only",
        action="store_true",
        help="materialize chunks and BM25 now; leave dense indexes resumable",
    )
    result.add_argument("--fail-fast", action="store_true")
    return result


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    benchmarks = list(dict.fromkeys(args.benchmark or BENCHMARK_FILES))
    selected_keys: set[str] | None = None
    if args.input is not None:
        with args.input.expanduser().resolve().open(encoding="utf-8") as stream:
            selected_keys = {
                str(row.get("corpus_id") or row.get("corpus_key") or "")
                for line in stream
                if line.strip()
                for row in [json.loads(line)]
            }
        selected_keys.discard("")
        if not selected_keys:
            raise ValueError("--input contains no corpus_id values")
    index_name = "index" if args.chunk_target == 1024 or set(benchmarks) <= MEMORY_BENCHMARKS else "index-512"
    workspace = (args.workspace or default_workspace_dir() / index_name).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    dotenv = load_env_file(
        args.env or default_env_path(Path(__file__).resolve().parents[2])
    )
    urls = normalize_base_urls(
        first_nonempty(
            args.embedding_base_urls,
            dotenv.get("EMBEDDING_BASE"),
            dotenv.get("EMBEDDING_BASE_URLS"),
            dotenv.get("EMBEDDING_BASE_URL"),
            dotenv.get("API_BASE"),
            os.environ.get("EMBEDDING_BASE"),
            os.environ.get("EMBEDDING_BASE_URLS"),
            os.environ.get("EMBEDDING_BASE_URL"),
            ",".join(f"http://127.0.0.1:{port}/v1" for port in range(18080, 18082)),
        )
    )
    if not urls:
        raise ValueError("at least one embedding endpoint is required")
    embedding_model = (
        args.embedding_model
        or dotenv.get("EMBEDDING_MODEL")
        or dotenv.get("EMBEDDING_MODEL_ENDPOINT")
        or os.environ.get("EMBEDDING_MODEL")
        or "bge-m3"
    )
    embedding_api_key = (
        args.embedding_api_key
        or dotenv.get("EMBEDDING_API_KEY")
        or dotenv.get("API_KEY")
        or os.environ.get("EMBEDDING_API_KEY")
        or "EMPTY"
    )

    total = 0
    for name in benchmarks:
        dataset = load_dataset(args.data_root / f"{name}.json")
        validate_dataset(dataset, name)
        total += sum(
            1
            for episode in dataset["episodes"]
            if selected_keys is None
            or corpus_key(name, str(episode["episode_id"])) in selected_keys
        )
        del dataset

    registry_path = workspace / "registry.sqlite3"
    errors: list[tuple[str, str]] = []
    total_parents = total_chunks = reused = 0
    progress = TerminalProgress("index", total=total)
    with IndexRegistry(registry_path) as registry:
        builder = BenchmarkIndexBuilder(
            workspace=workspace,
            registry=registry,
            embedding_base_urls=urls,
            embedding_model=embedding_model,
            embedding_api_key=embedding_api_key,
            embedding_batch_size=max(1, int(args.embedding_batch_size)),
            embedding_timeout=max(1.0, float(args.embedding_timeout)),
            force=bool(args.force),
            bm25_only=bool(args.bm25_only),
            chunk_target=args.chunk_target,
        )
        with ThreadPoolExecutor(max_workers=max(1, int(args.parallel))) as pool:
            for name in benchmarks:
                # Keep only one large normalized dataset resident at a time.
                dataset = load_dataset(args.data_root / f"{name}.json")
                episodes = [
                    episode
                    for episode in dataset["episodes"]
                    if selected_keys is None
                    or corpus_key(name, str(episode["episode_id"])) in selected_keys
                ]
                restore_message_offsets(name, episodes, args.data_root / "raw")
                futures = {
                    pool.submit(builder.build_episode, name, episode): episode
                    for episode in episodes
                }
                for future in as_completed(futures):
                    episode = futures[future]
                    try:
                        _, was_reused, parents, chunks = future.result()
                        total_parents += parents
                        total_chunks += chunks
                        if was_reused:
                            reused += 1
                            progress.reused = reused
                        progress.update(benchmark=name)
                    except Exception as exc:
                        episode_id = str(episode.get("episode_id") or "")
                        try:
                            registry.failed(name, episode_id, exc)
                        except Exception:
                            pass
                        errors.append(
                            (f"{name}/{episode_id}", f"{type(exc).__name__}: {exc}")
                        )
                        progress.update(benchmark=name, error=True)
                        if args.fail_fast:
                            raise
                del futures, episodes, dataset
        progress.close()
        n_questions = _write_questions(
            args.questions_output or workspace / "questions.jsonl",
            (row for row in _question_rows(args.data_root, benchmarks, query_order=args.query_order)
             if selected_keys is None or row["corpus_id"] in selected_keys),
        )
        summary = {
            "registry": str(registry_path),
            "workspace": str(workspace),
            "benchmarks": benchmarks,
            "episodes": total,
            "parent_docs": total_parents,
            "chunks": total_chunks,
            "questions": n_questions,
            "reused": reused,
            "status": registry.status_counts(),
            "embedding_model": embedding_model,
            "bm25_only": bool(args.bm25_only),
            "embedding_base_urls": list(urls),
            "chunking": asdict(TURN_CHUNK_CONFIG if set(benchmarks) <= MEMORY_BENCHMARKS else builder.chunk_config),
            "mode_by_benchmark": {name: benchmark_mode(name) for name in benchmarks},
            "chunking_by_benchmark": {
                name: asdict(TURN_CHUNK_CONFIG if name in MEMORY_BENCHMARKS else builder.chunk_config)
                for name in benchmarks
            },
            "errors": [{"index": key, "error": error} for key, error in errors],
        }
        summary_path = args.summary_output or workspace / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


__all__ = ["BENCHMARK_FILES", "BenchmarkIndexBuilder", "corpus_key", "main"]
