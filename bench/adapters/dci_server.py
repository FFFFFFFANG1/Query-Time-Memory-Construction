"""Bench participant adapter for DCI-Agent-Lite's bash+read loop.

DCI searches the raw episode corpus with terminal tools instead of a retriever.
This adapter keeps that interface (Pi's `read` and `bash` only, L3-style
truncation + compaction) as a Python ReAct loop on the shared bench LLM, so it
does not require a built `pi-mono` checkout.

`/add` writes the episode as files. `/search` runs the agent and returns its
final answer so the harness does not re-answer.

Run from the MemSeeker repo root:

    .venv/bin/python -m bench.adapters.dci_server --port 8804
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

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
from .trajectory import ActionLog

DEFAULT_STORAGE = Path("cache/bench-adapters/dci")
DEFAULT_MAX_TURNS = 30
TRUNCATE_CHARS = 20_000
COMPACT_TOOL_CHARS = 240_000
KEEP_RECENT_TURNS = 12
BASH_TIMEOUT_S = 20.0
TOOL_PLACEHOLDER = "[Old tool result cleared]"

DCI_SYSTEM_PROMPT = """You are a careful research assistant answering questions from a local textual corpus.

Working directory: {cwd}

Rules:
- Use only files in the working directory. Do not use web search or any external network.
- Prefer rg (ripgrep) over grep.
- Use bash for search, globbing, and extracting local context; use read to inspect a file.
- You may issue multiple tool calls in one turn.
- When you have enough evidence, stop calling tools and give a concise final answer grounded in the files you inspected.
"""

DCI_USER_PROMPT = """Answer the following question using only the corpus in the current directory. Do not use web search. Prefer rg over grep.

QUESTION:
{query}
"""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a shell command in the corpus working directory. "
                "Prefer rg for search. Do not use network tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to run from the working directory.",
                    }
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a UTF-8 file in the working directory. Optional 1-based "
                "offset/limit select a line range."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
]


def truncate_text(text: str, limit: int = TRUNCATE_CHARS) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"


def tool_result_chars(messages: list[dict[str, Any]]) -> int:
    return sum(
        len(str(message.get("content") or ""))
        for message in messages
        if message.get("role") == "tool"
    )


def compact_tool_history(
    messages: list[dict[str, Any]],
    *,
    keep_last: int = KEEP_RECENT_TURNS,
    placeholder: str = TOOL_PLACEHOLDER,
) -> list[dict[str, Any]]:
    """Replace older tool results with placeholders, keeping the latest turns.

    A turn is one assistant message plus the tool results that follow it.
    Compaction is in-memory and does not call the model.
    """

    if keep_last < 0:
        return messages
    tool_groups: list[list[int]] = []
    current: list[int] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant" and current:
            tool_groups.append(current)
            current = []
        if role == "tool":
            current.append(index)
    if current:
        tool_groups.append(current)
    if len(tool_groups) <= keep_last:
        return messages
    drop = {index for group in tool_groups[:-keep_last] for index in group}
    compacted: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if index not in drop:
            compacted.append(message)
            continue
        updated = dict(message)
        updated["content"] = placeholder
        compacted.append(updated)
    return compacted


def maybe_compact(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if tool_result_chars(messages) <= COMPACT_TOOL_CHARS:
        return messages
    return compact_tool_history(messages)


def _safe_path(root: Path, raw: str) -> Path:
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"path escapes corpus directory: {raw}")
    return resolved


def read_file(root: Path, arguments: dict[str, Any]) -> str:
    path = _safe_path(root, str(arguments.get("path") or ""))
    if not path.is_file():
        return f"error: not a file: {arguments.get('path')}"
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    offset = arguments.get("offset")
    limit = arguments.get("limit")
    start = 0
    if offset is not None:
        start = max(0, int(offset) - 1)
    end = len(lines)
    if limit is not None:
        end = min(len(lines), start + max(0, int(limit)))
    selected = lines[start:end]
    numbered = [f"{start + index + 1}\t{line}" for index, line in enumerate(selected)]
    header = f"# {path.relative_to(root)} lines {start + 1}-{start + len(selected)}/{len(lines)}"
    return header + "\n" + "\n".join(numbered)


_BLOCKED_NETWORK = (
    "/dev/tcp",
    "/dev/udp",
    "curl ",
    "wget ",
    "nc ",
    "ncat ",
    "socat ",
    "ssh ",
    "telnet ",
)


def bash_command(root: Path, command: str, *, timeout: float = BASH_TIMEOUT_S) -> str:
    lowered = command.casefold()
    blocked = next((token for token in _BLOCKED_NETWORK if token in lowered), None)
    if blocked:
        return f"error: network forbidden ({blocked.strip()})"
    bash = shutil.which("bash")
    if not bash:
        return "error: bash is not available"
    bwrap = shutil.which("bwrap")
    rg = shutil.which("rg")
    path_entries = ["/opt/memseeker-tools", "/usr/bin", "/bin", "/usr/local/bin"]
    if rg:
        path_entries.insert(0, str(Path(rg).parent))
    env = {
        "PATH": ":".join(path_entries),
        "HOME": str(root),
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    try:
        if bwrap:
            wrapped = [
                bwrap,
                "--die-with-parent",
                "--unshare-net",
                "--bind",
                str(root),
                str(root),
                "--chdir",
                str(root),
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
            ]
            if Path("/lib").exists():
                wrapped.extend(["--ro-bind", "/lib", "/lib"])
            if Path("/lib64").exists():
                wrapped.extend(["--ro-bind", "/lib64", "/lib64"])
            if rg:
                wrapped.extend(
                    [
                        "--dir",
                        "/opt",
                        "--dir",
                        "/opt/memseeker-tools",
                        "--ro-bind",
                        rg,
                        "/opt/memseeker-tools/rg",
                    ]
                )
            wrapped.extend([bash, "-lc", command])
            completed = subprocess.run(
                wrapped,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
                env=env,
            )
        else:
            raise FileNotFoundError("bwrap")
    except subprocess.TimeoutExpired:
        return f"error: bash timed out after {timeout:.0f}s"
    except (OSError, FileNotFoundError):
        try:
            completed = subprocess.run(
                [bash, "-lc", command],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                cwd=str(root),
                env={**os.environ, **env},
            )
        except subprocess.TimeoutExpired:
            return f"error: bash timed out after {timeout:.0f}s"
        except OSError as exc:
            return f"error: {type(exc).__name__}: {exc}"
    output = (completed.stdout or "") + (
        f"\n[stderr]\n{completed.stderr}" if completed.stderr else ""
    )
    if completed.returncode:
        output = f"[exit {completed.returncode}]\n{output}"
    return output.strip() or "(no output)"


def execute_tool(root: Path, name: str, arguments: dict[str, Any]) -> str:
    if name == "read":
        try:
            return read_file(root, arguments)
        except Exception as exc:
            return f"error: {type(exc).__name__}: {exc}"
    if name == "bash":
        return bash_command(root, str(arguments.get("command") or ""))
    return f"error: unknown tool {name}"


def write_corpus(root: Path, memories: list[dict[str, Any]]) -> int:
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    index_lines: list[str] = []
    jsonl_path = root / "corpus.jsonl"
    txt_path = root / "corpus.txt"
    txt_lines: list[str] = []
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for index, record in enumerate(memories, start=1):
            text = memory_text(record)
            name = f"{index:05d}.txt"
            (docs / name).write_text(text, encoding="utf-8")
            relative = f"docs/{name}"
            index_lines.append(f"{relative}\t{record.get('id') or index}")
            jsonl.write(
                json.dumps(
                    {
                        "id": record.get("id") or str(index),
                        "path": relative,
                        "created_at": record.get("created_at") or "",
                        "text": text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            txt_lines.append(text.replace("\n", " "))
    (root / "INDEX.txt").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    txt_path.write_text("\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8")
    return len(memories)


def corpus_matches(root: Path, memories: list[dict[str, Any]]) -> bool:
    """Return whether a persisted DCI corpus exactly matches an /add payload.

    This lets resumed full-set runs reuse episode stores created by the subset
    phase without weakening /add idempotence: changed payloads still rebuild.
    """

    jsonl_path = root / "corpus.jsonl"
    if not jsonl_path.is_file() or not (root / "corpus.txt").is_file():
        return False
    try:
        with jsonl_path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    except (OSError, json.JSONDecodeError):
        return False
    if len(rows) != len(memories):
        return False
    for index, (row, record) in enumerate(zip(rows, memories), start=1):
        if row != {
            "id": record.get("id") or str(index),
            "path": f"docs/{index:05d}.txt",
            "created_at": record.get("created_at") or "",
            "text": memory_text(record),
        }:
            return False
    return all((root / f"docs/{index:05d}.txt").is_file() for index in range(1, len(rows) + 1))


def _tool_call_payload(call: Any) -> tuple[str, str, dict[str, Any]]:
    call_id = str(getattr(call, "id", "") or "")
    function = getattr(call, "function", None)
    name = str(getattr(function, "name", "") or "")
    raw_args = getattr(function, "arguments", "") or "{}"
    try:
        arguments = json.loads(raw_args)
    except json.JSONDecodeError:
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return call_id, name, arguments


def _assistant_message_dict(message: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": "assistant",
        "content": message.content,
    }
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        payload["tool_calls"] = [
            {
                "id": str(getattr(call, "id", "") or ""),
                "type": "function",
                "function": {
                    "name": str(getattr(getattr(call, "function", None), "name", "") or ""),
                    "arguments": getattr(getattr(call, "function", None), "arguments", "")
                    or "{}",
                },
            }
            for call in tool_calls
        ]
    return payload


class DciBackend:
    name = "dci"

    def __init__(
        self,
        config: AdapterConfig,
        *,
        max_turns: int,
        bash_timeout: float,
        context_level: str,
    ) -> None:
        self._config = config
        self._max_turns = max(1, int(max_turns))
        self._bash_timeout = max(1.0, float(bash_timeout))
        self._context_level = str(context_level or "level3")
        self._thread_meter = ThreadBoundMeter()
        self._llm_gate = ConcurrencyGate(config.llm_concurrency)
        self._client = OpenAI(
            api_key=config.llm_api_key,
            base_url=config.llm_base_url,
            timeout=600.0,
        )
        meter_chat_completions(
            self._client,
            meter=self._thread_meter,
            gate=self._llm_gate,
            max_output_tokens=config.max_output_tokens,
        )
        self.registry = EpisodeRegistry(
            self._build_store,
            maxsize=config.episode_cache,
        )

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
        self.registry.drop(slot)
        root = self._episode_root(slot.episode_id)
        if corpus_matches(root, memories):
            self.registry.store(slot)
            slot.progress.expect(1, unit="corpus")
            slot.progress.advance()
            return {
                "n_files": len(memories),
                "n_memories": len(memories),
                "reused": True,
            }
        if root.exists():
            shutil.rmtree(root)
        self.registry.store(slot)
        slot.progress.expect(1, unit="corpus")
        n_files = write_corpus(root, memories)
        slot.progress.advance()
        return {"n_files": n_files, "n_memories": len(memories)}

    def retrieve(
        self, *, slot: EpisodeSlot, query: str, top_k: int
    ) -> SearchResult:
        del top_k
        self._thread_meter.attach(slot.meter)
        root = self.registry.store(slot)
        slot.progress.expect(self._max_turns, unit="turn")
        action_log = ActionLog(
            self._config.storage / "_action_logs" / safe_name(slot.episode_id),
            agent=self.name,
            query=query,
        )
        try:
            answer, observations = self._run_agent(
                root, query, progress=slot.progress, action_log=action_log
            )
        except Exception as exc:
            action_log.record(
                {
                    "event": "stop",
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            raise
        finally:
            action_log.close()
        memories = [
            {"id": f"obs{index}", "text": truncate_text(item, 2000)}
            for index, item in enumerate(observations[-8:], start=1)
        ]
        return SearchResult(memories=memories, answer=answer or None)

    def close(self) -> None:
        self.registry.close()

    def _run_tools(self, root: Path, tool_calls: list[Any]) -> list[dict[str, Any]]:
        limit = 0 if self._context_level == "level0" else TRUNCATE_CHARS
        results: list[dict[str, Any] | None] = [None] * len(tool_calls)

        def run_one(index: int, call: Any) -> tuple[int, dict[str, Any]]:
            call_id, name, arguments = _tool_call_payload(call)
            if name == "bash":
                output = bash_command(
                    root,
                    str(arguments.get("command") or ""),
                    timeout=self._bash_timeout,
                )
            else:
                output = execute_tool(root, name, arguments)
            return index, {
                "role": "tool",
                "tool_call_id": call_id or f"call_{index}",
                "content": truncate_text(output, limit),
            }

        if len(tool_calls) == 1:
            _, payload = run_one(0, tool_calls[0])
            return [payload]
        with ThreadPoolExecutor(max_workers=min(4, len(tool_calls))) as pool:
            futures = [
                pool.submit(run_one, index, call)
                for index, call in enumerate(tool_calls)
            ]
            for future in as_completed(futures):
                index, payload = future.result()
                results[index] = payload
        return [item for item in results if item is not None]

    def _run_agent(
        self, root: Path, query: str, *, progress: Any, action_log: ActionLog
    ) -> tuple[str, list[str]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                # bash_command already executes with cwd=root.  Expose an
                # absolute path so that a model which explicitly `cd`s to the
                # advertised directory does not accidentally resolve a
                # relative storage path underneath root a second time.
                "content": DCI_SYSTEM_PROMPT.format(cwd=str(root.resolve())),
            },
            {"role": "user", "content": DCI_USER_PROMPT.format(query=query)},
        ]
        observations: list[str] = []
        last_text = ""
        for _turn in range(self._max_turns):
            if self._context_level != "level0":
                messages = maybe_compact(messages)
            response = self._client.chat.completions.create(
                model=self._config.llm_model,
                temperature=0,
                messages=messages,
                tools=TOOL_SCHEMAS,
            )
            message = response.choices[0].message
            messages.append(_assistant_message_dict(message))
            progress.advance()
            tool_calls = list(getattr(message, "tool_calls", None) or [])
            text = str(message.content or "").strip()
            if text:
                last_text = text
            if not tool_calls:
                action_log.record(
                    {"event": "stop", "turn": _turn + 1, "status": "answered"}
                )
                return last_text, observations
            call_metadata: list[tuple[str, str, dict[str, Any]]] = []
            for ordinal, call in enumerate(tool_calls, start=1):
                call_id, name, arguments = _tool_call_payload(call)
                call_metadata.append((call_id, name, arguments))
                action_log.record(
                    {
                        "event": "tool_call",
                        "turn": _turn + 1,
                        "ordinal": ordinal,
                        "tool_call_id": call_id,
                        "tool": name,
                        "arguments": arguments,
                    }
                )
            for ordinal, (metadata, payload) in enumerate(
                zip(call_metadata, self._run_tools(root, tool_calls)), start=1
            ):
                call_id, name, _arguments = metadata
                observations.append(str(payload.get("content") or ""))
                messages.append(payload)
                action_log.record(
                    {
                        "event": "tool_result",
                        "turn": _turn + 1,
                        "ordinal": ordinal,
                        "tool_call_id": call_id,
                        "tool": name,
                        "content": str(payload.get("content") or ""),
                    }
                )
        action_log.record(
            {
                "event": "stop",
                "turn": self._max_turns,
                "status": "max_turns",
                "returned_intermediate_text": bool(last_text),
            }
        )
        if last_text:
            return last_text, observations
        return f"Reached max_turns={self._max_turns} without a final answer.", observations


def main() -> None:
    parser = base_parser("bench participant adapter for DCI-Agent-Lite")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help="ReAct turn cap. Shared evaluation default is 30 (paper budget: 300)",
    )
    parser.add_argument(
        "--bash-timeout",
        type=float,
        default=BASH_TIMEOUT_S,
        help="seconds before a bash tool call is killed",
    )
    parser.add_argument(
        "--context-level",
        choices=("level0", "level3"),
        default="level3",
        help="level0 keeps full tool history; level3 truncates and compacts",
    )
    args = parser.parse_args()
    config = resolve_config(args, default_storage=DEFAULT_STORAGE)
    backend = DciBackend(
        config,
        max_turns=args.max_turns,
        bash_timeout=args.bash_timeout,
        context_level=args.context_level,
    )
    print(
        f"dci adapter: llm={config.llm_model} base={config.llm_base_url} "
        f"max_turns={args.max_turns} context={args.context_level} "
        f"storage={config.storage}"
    )
    serve(create_app(backend=backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
