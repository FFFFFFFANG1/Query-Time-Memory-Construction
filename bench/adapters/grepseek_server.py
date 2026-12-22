"""Bench adapter for GrepSeek's local grep-based inference loop.

The controller model comes from ``bench/.env`` (deepseek-v4-flash for the
general-suite run); only the corpus and shell search execute locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

from memseeker.src.chunking import default_tokenizer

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
    memory_text,
    safe_name,
)


DEFAULT_STORAGE = Path("cache/bench-adapters/grepseek")
GREPSEEK_ROOT = Path(__file__).resolve().parents[2] / "baselines" / "grepseek"


def create_with_context_room(create, **request):
    """Respect vLLM's measured context room despite template token drift."""
    for attempt in range(3):
        try:
            return create(**request)
        except Exception as error:
            match = re.search(
                r"passed\s+(\d+)\s+input tokens.*?context length is only\s+(\d+)",
                str(error),
                re.DOTALL,
            )
            if getattr(error, "status_code", None) != 400 or not match or attempt == 2:
                raise
            room = int(match[2]) - int(match[1]) - 128
            if room <= 0:
                raise
            request["max_tokens"] = min(request.get("max_tokens") or room, room)


def _load_agent() -> Any:
    root = str(GREPSEEK_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from inference.agent import run_agent_on_example

    return run_agent_on_example


class _TokenizerProxy:
    def __init__(self) -> None:
        self._codec = default_tokenizer()

    def __call__(
        self, text: str, *, add_special_tokens: bool = False
    ) -> dict[str, Any]:
        del add_special_tokens
        return {"input_ids": self._codec.encode(text)}

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return str(self._codec.decode(ids))


def _corpus_payload(memories: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (
            json.dumps(
                {
                    "id": str(memory.get("id") or index),
                    "contents": memory_text(memory),
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for index, memory in enumerate(memories, start=1)
    )


class GrepSeekBackend:
    name = "grepseek"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        max_turns: int,
        tool_max_tokens: int,
        tool_timeout: float,
        tokenizer_path: str | None = None,
        native_tool_roles: bool = False,
    ) -> None:
        self._config = config
        self._max_turns = max(1, int(max_turns))
        self._tool_max_tokens = max(1, int(tool_max_tokens))
        self._tool_timeout = max(1.0, float(tool_timeout))
        self._run_agent = _load_agent()
        self._tokenizer = _TokenizerProxy()
        if tokenizer_path:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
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
        # GrepSeek's XML protocol does not use OpenAI native tool calls. vLLM
        # accepts a free-standing role=tool observation, while Ark correctly
        # requires a matching tool_call_id. Present those XML observations as
        # user messages on this endpoint without changing their payload.
        create_metered = self._client.chat.completions.create

        def create_compatible(**request: Any) -> Any:
            request["messages"] = [
                {
                    **message,
                    "role": "user",
                    "content": f"Tool result:\n{message.get('content') or ''}",
                }
                if message.get("role") == "tool"
                else message
                for message in request.get("messages", [])
            ]
            return create_metered(**request)

        if not native_tool_roles:
            self._client.chat.completions.create = create_compatible
        else:
            self._client.chat.completions.create = lambda **request: create_with_context_room(
                create_metered, **request
            )
        self.registry = EpisodeRegistry(self._build_store, maxsize=config.episode_cache)

    def _episode_root(self, episode_id: str) -> Path:
        return self._config.storage / safe_name(episode_id)

    def _build_store(self, episode_id: str, meter: UsageMeter) -> Path:
        del meter
        root = self._episode_root(episode_id)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def ingest(
        self,
        *,
        slot: EpisodeSlot,
        memories: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        del metadata
        root = self.registry.store(slot)
        payload = _corpus_payload(memories)
        digest = hashlib.sha256(payload).hexdigest()
        corpus = root / "wiki_corpus.jsonl"
        manifest = root / "manifest.json"
        reused = False
        if corpus.is_file() and manifest.is_file():
            try:
                reused = json.loads(manifest.read_text(encoding="utf-8")) == {
                    "sha256": digest,
                    "n_memories": len(memories),
                }
            except (OSError, ValueError, TypeError):
                reused = False
        if not reused:
            temporary = corpus.with_name(f".{corpus.name}.{os.getpid()}.tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, corpus)
            manifest.write_text(
                json.dumps({"sha256": digest, "n_memories": len(memories)}, indent=2)
                + "\n",
                encoding="utf-8",
            )
        slot.progress.expect(1, unit="corpus")
        slot.progress.advance()
        return {"n_memories": len(memories), "reused": reused}

    def retrieve(self, *, slot: EpisodeSlot, query: str, top_k: int) -> SearchResult:
        del top_k
        self._thread_meter.attach(slot.meter)
        root = self.registry.store(slot)
        slot.progress.expect(self._max_turns + 1, unit="turn")
        record = self._run_agent(
            {"id": query, "question": query, "golden_answers": []},
            client=self._client,
            model=self._config.llm_model,
            tokenizer=self._tokenizer,
            corpus_dir=str(root),
            max_assistant_turns=self._max_turns,
            max_tokens_per_turn=self._config.max_output_tokens,
            tool_max_tokens=self._tool_max_tokens,
            tool_timeout=self._tool_timeout,
            temperature=0.0,
            force_answer=True,
        )
        slot.progress.advance(record.n_assistant_turns)
        if record.finish_reason == "api_error":
            if "context" in str(record.error) and (
                "400" in str(record.error) or "no room to generate" in str(record.error)
            ):
                record.finish_reason = "context_limit"
            else:
                raise RuntimeError(f"GrepSeek inference API failed: {record.error}")
        traces = root / "trajectories"
        traces.mkdir(exist_ok=True)
        trace = traces / (hashlib.sha256(query.encode()).hexdigest() + ".json")
        temporary = trace.with_suffix(".tmp")
        temporary.write_text(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        os.replace(temporary, trace)
        observations = [
            str(turn.get("content") or "")
            for turn in record.turns
            if turn.get("role") == "tool" and not turn.get("synthetic")
        ]
        return SearchResult(
            memories=[
                {"id": f"obs{index}", "text": value[:6000]}
                for index, value in enumerate(observations[-8:], start=1)
            ],
            # A native agent failure must remain a native failure.  Returning
            # an explicit sentinel prevents the outer harness from silently
            # invoking its configured answer LLM and contaminating this run.
            answer=(
                record.prediction if record.prediction is not None else "[NO_ANSWER]"
            ),
            detail={
                "agent_finish_reason": record.finish_reason,
                "participant_finish_reason": record.finish_reason,
                "n_loops": record.n_assistant_turns,
                "agent_error": record.error,
                "trajectory_path": str(trace),
                "n_tool_calls": record.n_tool_calls,
                "tool_time_s": record.tool_time_s,
            },
        )

    def close(self) -> None:
        self.registry.close()


def main() -> None:
    parser = base_parser("bench participant adapter for GrepSeek")
    parser.set_defaults(port=8806)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--tool-max-tokens", type=int, default=2048)
    parser.add_argument("--tool-timeout", type=float, default=60.0)
    parser.add_argument(
        "--tokenizer-path", help="original checkpoint tokenizer for the trained track"
    )
    parser.add_argument(
        "--native-tool-roles",
        action="store_true",
        help="preserve upstream tool messages on a compatible local server",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = GrepSeekBackend(
        config,
        max_turns=args.max_turns,
        tool_max_tokens=args.tool_max_tokens,
        tool_timeout=args.tool_timeout,
        tokenizer_path=args.tokenizer_path,
        native_tool_roles=args.native_tool_roles,
    )
    print(
        f"grepseek adapter: model={config.llm_model} max_turns={args.max_turns} "
        f"storage={config.storage}",
        flush=True,
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
