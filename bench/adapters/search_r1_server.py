"""Search-R1 protocol adapter over local, prebuilt dense corpus indexes.

Generation uses the suite-wide MEM_AGENT_LLM.  Corpus vectors and every query
search stay local through the configured BGE-M3 endpoint.
"""

from __future__ import annotations

import re
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from memseeker.src.chunking import MEMSEEKER_CHUNK_CONFIG, default_tokenizer
from memseeker.src.corpus import load_corpus_docs
from memseeker.src.embedding import get_shared_embedding_search
from memseeker.src.index_adapter import BenchmarkIndexAdapter
from memseeker.src.indexing import load_child_index

from .http import create_app, serve
from .runtime import (
    AdapterConfig,
    ThreadBoundMeter,
    meter_chat_completions,
    resolve_config,
)
from .service import (
    ConcurrencyGate,
    EpisodeRegistry,
    EpisodeSlot,
    SearchResult,
    UsageMeter,
    base_parser,
)


DEFAULT_STORAGE = Path("cache/bench-adapters/search-r1")
DEFAULT_MAX_TURNS = 30
SEARCH_RE = re.compile(r"<search>\s*(.*?)\s*</search>", re.I | re.S)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
SYSTEM_PROMPT = """Answer the question using the local search engine.
Reason briefly inside <think>...</think>. If more evidence is needed, output one
query inside <search>...</search>. Search results will be returned inside
<information>...</information>. When sufficient, output only the concise final
answer inside <answer>...</answer>."""


def restore_search_stop(text: str) -> str:
    """Restore </search> stripped by an OpenAI-compatible stop sequence."""

    value = str(text or "").strip()
    if "<search>" in value.lower() and "</search>" not in value.lower():
        value += "</search>"
    return value


def truncate_observation(text: str, max_chars: int) -> str:
    """Bound one retrieval observation like Search-R1's max_obs_length.

    The released PPO configuration clips every search observation to 500
    tokens.  This adapter uses a conservative character bound so long memory
    records cannot consume the whole policy context in one turn.
    """

    limit = max(0, int(max_chars))
    if not limit or len(text) <= limit:
        return text
    suffix = "\n[observation truncated]"
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


@dataclass
class SearchR1Store:
    retriever: Any
    n_parent_docs: int
    content_signature: str = ""


def content_signature(docs):
    return hashlib.sha256(json.dumps(
        [(str(d.get("id") or ""), str(d.get("contents") or "")) for d in docs],
        ensure_ascii=False,
    ).encode()).hexdigest()


class SearchR1Backend:
    name = "search-r1"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        index_registry: Path,
        max_turns: int,
        retrieval_topk: int,
        max_observation_chars: int,
        truncate_prompt_tokens: int,
    ) -> None:
        self._config = config
        self._indexes = BenchmarkIndexAdapter(index_registry)
        self._max_turns = max(1, int(max_turns))
        self._retrieval_topk = max(1, int(retrieval_topk))
        self._max_observation_chars = max(0, int(max_observation_chars))
        self._truncate_prompt_tokens = max(0, int(truncate_prompt_tokens))
        self._thread_meter = ThreadBoundMeter()
        self._client = OpenAI(
            api_key=config.llm_api_key, base_url=config.llm_base_url, timeout=600.0,
        )
        meter_chat_completions(
            self._client,
            meter=self._thread_meter,
            gate=ConcurrencyGate(config.llm_concurrency),
            max_output_tokens=config.max_output_tokens,
        )
        self.registry = EpisodeRegistry(self._build_store, maxsize=config.episode_cache)

    def _build_store(self, episode_id: str, meter: UsageMeter) -> SearchR1Store:
        del meter
        benchmark, separator, raw_episode_id = episode_id.partition(":")
        if not separator:
            raise ValueError(f"invalid benchmark episode id: {episode_id!r}")
        record = self._indexes.resolve(
            benchmark=benchmark,
            episode_id=raw_episode_id,
            embedding_model=self._config.embedding_model,
        )
        docs = load_corpus_docs(record.source_dir)
        bundle = load_child_index(
            corpus_dir=record.source_dir,
            parent_docs=docs,
            chunk_config=MEMSEEKER_CHUNK_CONFIG,
            tokenizer=default_tokenizer(),
            workspace_dir=self._indexes.workspace_dir,
        )
        retriever = get_shared_embedding_search(
            bundle.index_dir,
            bundle.chunks,
            base_urls=self._config.embedding_base_urls,
            model=self._config.embedding_model,
            api_key=self._config.embedding_api_key,
            timeout=600.0,
            require_cached=True,
        )
        return SearchR1Store(retriever=retriever, n_parent_docs=len(docs), content_signature=content_signature(docs))

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        del metadata
        store = self.registry.store(slot)
        if store.n_parent_docs != len(memories):
            raise ValueError(
                f"prebuilt index has {store.n_parent_docs} parent docs, "
                f"request supplied {len(memories)}"
            )
        from memseeker.src.index_bench import _parent_doc
        if store.content_signature and content_signature([_parent_doc(m) for m in memories]) != store.content_signature:
            raise ValueError("supplied corpus content differs from the prebuilt index; rebuild it explicitly")
        slot.progress.expect(1, unit="prebuilt-index")
        slot.progress.advance()
        return {"n_memories": len(memories), "reused": True}

    def _information(
        self, store: SearchR1Store, query: str
    ) -> tuple[str, list[dict[str, Any]]]:
        hits = store.retriever.search(query, topk=self._retrieval_topk)
        memories = []
        blocks = []
        per_doc_chars = (
            max(1, self._max_observation_chars // max(1, len(hits)))
            if self._max_observation_chars
            else 0
        )
        for index, hit in enumerate(hits, start=1):
            text = str(hit.get("contents") or "")
            memories.append(
                {
                    "id": str(hit.get("id") or index),
                    "text": text,
                    "score": float(hit.get("score") or 0.0),
                }
            )
            label = f"Doc {index}: "
            excerpt = truncate_observation(
                text, max(1, per_doc_chars - len(label)) if per_doc_chars else 0,
            )
            blocks.append(f"{label}{excerpt}")
        information = truncate_observation(
            "\n".join(blocks), self._max_observation_chars,
        )
        return information, memories

    def _complete(self, messages: list[dict[str, str]], *, stop_at_search: bool) -> Any:
        request: dict[str, Any] = {
            "model": self._config.llm_model,
            "messages": messages,
            "temperature": 0,
        }
        if stop_at_search:
            # Search-R1's released inference loop executes retrieval as soon as
            # the action closes, before the policy can speculate past it.
            request["stop"] = ["</search>"]
        if self._truncate_prompt_tokens:
            # vLLM truncates from the left, matching Search-R1's rolling-state
            # cap.  Keep this opt-in because hosted APIs need not support it.
            request["extra_body"] = {
                "truncate_prompt_tokens": self._truncate_prompt_tokens,
            }
        return self._client.chat.completions.create(**request)

    def retrieve(self, *, slot: EpisodeSlot, query: str, top_k: int) -> SearchResult:
        del top_k
        self._thread_meter.attach(slot.meter)
        store = self.registry.store(slot)
        slot.progress.expect(self._max_turns + 1, unit="turn")
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {query}"},
        ]
        retrieved: list[dict[str, Any]] = []
        last_text = ""
        finish_reason = "max_turns"
        for _ in range(self._max_turns):
            response = self._complete(messages, stop_at_search=True)
            text = restore_search_stop(response.choices[0].message.content or "")
            last_text = text or last_text
            messages.append({"role": "assistant", "content": text})
            slot.progress.advance()
            answer_match = ANSWER_RE.search(text)
            if answer_match:
                return SearchResult(
                    memories=retrieved[-self._retrieval_topk :],
                    answer=answer_match.group(1).strip(),
                    detail={"participant_finish_reason": "answer", "n_loops": _ + 1},
                )
            search_match = SEARCH_RE.search(text)
            if not search_match:
                messages.append(
                    {
                        "role": "user",
                        "content": "Output exactly one <search> query or one <answer>.",
                    }
                )
                continue
            information, hits = self._information(store, search_match.group(1).strip())
            retrieved.extend(hits)
            messages.append(
                {
                    "role": "user",
                    "content": f"<information>\n{information}\n</information>",
                }
            )

        messages.append(
            {
                "role": "user",
                "content": "Search budget exhausted. Give the best concise answer now inside <answer>...</answer>.",
            }
        )
        response = self._complete(messages, stop_at_search=False)
        final_text = str(response.choices[0].message.content or "").strip()
        slot.progress.advance()
        answer_match = ANSWER_RE.search(final_text)
        answer = (
            answer_match.group(1).strip() if answer_match else (final_text or last_text)
        )
        return SearchResult(
            memories=retrieved[-self._retrieval_topk :],
            answer=answer or "[NO_ANSWER]",
            detail={
                "participant_finish_reason": finish_reason,
                "n_loops": self._max_turns + 1,
            },
        )

    def close(self) -> None:
        self.registry.close()
        self._indexes.close()


def main() -> None:
    parser = base_parser("bench participant adapter for Search-R1")
    parser.set_defaults(port=8807)
    parser.add_argument(
        "--index-registry", type=Path, default=Path("cache/index/registry.sqlite3"),
    )
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--retrieval-topk", type=int, default=3)
    parser.add_argument(
        "--max-observation-chars",
        type=int,
        default=2000,
        help="maximum characters injected by one retrieval observation; 0 disables",
    )
    parser.add_argument(
        "--truncate-prompt-tokens",
        type=int,
        default=0,
        help="optional vLLM left-truncation cap for the rolling prompt",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = SearchR1Backend(
        config,
        index_registry=args.index_registry,
        max_turns=args.max_turns,
        retrieval_topk=args.retrieval_topk,
        max_observation_chars=args.max_observation_chars,
        truncate_prompt_tokens=args.truncate_prompt_tokens,
    )
    print(
        f"search-r1 adapter: model={config.llm_model} topk={args.retrieval_topk} "
        f"index_registry={args.index_registry}",
        flush=True,
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
