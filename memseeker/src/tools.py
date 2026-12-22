"""Phase-specific tools and bounded retrieval runtime for MemSeeker."""
from __future__ import annotations

import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .bm25 import _texts_payload, get_shared_bm25
from .corpus import render_raw, write_retrieval_corpus_view
from .turns import turn_position

from .embedding import LocalEmbeddingSearch, get_shared_embedding_search, normalize_base_urls


SEARCH_TOOL_NAMES = ("search", "bash")
SUMMARY_TOOL_NAMES = ("write_file", "answer")
TOOL_NAMES = (*SEARCH_TOOL_NAMES, *SUMMARY_TOOL_NAMES)
_REF_RE = re.compile(r"(?i)\[R(\d+(?:\.\d+)?)\]")


def format_rn(value: Any) -> str:
    return f"[R{value}]"


def build_tool_schemas(
    *,
    max_known: int = 20,
    max_gap: int = 20,
    max_hypotheses: int = 20,
    max_item_chars: int = 500,
    chunked_corpus: bool = False,
) -> list[dict[str, Any]]:
    """Return the complete four-tool catalog; callers filter it by phase."""

    del max_known, max_gap, max_hypotheses, max_item_chars
    search_refs = (
        "Returned chunks carry stable child IDs such as [R5.2]."
        if chunked_corpus
        else "Returned records carry [Rn] IDs."
    )
    bash_layout = (
        "corpus.txt is the sole agent-visible corpus. Each physical line is "
        "exactly `[R<parent>.<chunk>] <single-line text>`; the citation label "
        "is literal, and original newlines inside a chunk are flattened to spaces."
        if chunked_corpus
        else (
            "corpus.txt is the sole agent-visible corpus. Each physical line is "
            "exactly `[R<record>] <single-line text>`; the citation label is literal."
        )
    )
    return [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": (
                    "Semantic retrieval over the memory corpus. Use a focused query "
                    "for one concrete information gap. "
                    f"{search_refs}"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 1},
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": (
                    f"Run a read-only retrieval script in /memory. {bash_layout} "
                    "Use rg/grep/awk/sed/sort/uniq/head/tail/"
                    "cut/wc for exact or regex matching, filtering, enumeration, "
                    "aggregation, and corpus-grounded calculation. /scratch is "
                    "writable for intermediate artifacts. Network is unavailable."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "script": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 16_000,
                        },
                    },
                    "required": ["script"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": (
                    "Replace the complete l0.txt workspace file. Use path=l0.txt and "
                    "write the canonical structured # Known / # Gaps Markdown format."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "enum": ["l0.txt"]},
                        "content": {"type": "string", "minLength": 1},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "answer",
                "description": "Finish with the concise evidence-supported answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "minLength": 1},
                    },
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def schemas_for_phase(
    schemas: list[dict[str, Any]], phase: str
) -> list[dict[str, Any]]:
    allowed = set(SEARCH_TOOL_NAMES if phase == "search" else SUMMARY_TOOL_NAMES)
    if phase not in {"search", "summary"}:
        raise ValueError(f"invalid phase: {phase!r}")
    return [
        schema
        for schema in schemas
        if schema.get("function", {}).get("name") in allowed
    ]


TOOL_RESULT_CHARS = 20_000


def _render_line(text: str, method: str, role: str = "") -> str:
    if method == "bash" and not _REF_RE.match(text):
        return text
    return render_raw(text, role)


def _fit_line(text: str, limit: int, method: str, role: str = "") -> str:
    """Clip the source, never its escaped representation or closing tag."""
    if limit <= 0:
        return ""
    if len(text) <= limit and len(_render_line(text, method, role)) <= limit:
        return text
    ref = _REF_RE.match(text)
    lo, hi = 0, min(len(text), limit)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(_render_line(text[:mid], method, role)) <= limit:
            lo = mid
        else:
            hi = mid - 1
    if ref and not text[ref.end():lo].strip():
        return ""
    return text[:lo]


def _bounded_lines(texts: list[str], method: str) -> tuple[list[str], bool]:
    """Cap the rendered body including wrappers, escapes and separators."""
    remaining = TOOL_RESULT_CHARS
    result = []
    for text in texts:
        if result:
            remaining -= 1
        visible = _fit_line(text, remaining, method)
        if not visible:
            return result, True
        result.append(visible)
        if visible != text:
            return result, True
        remaining -= len(_render_line(text, method))
    return result, False


def _payload_texts(payload: dict[str, Any]) -> list[str]:
    keys = sorted(
        (key for key in payload if key.startswith("text_")),
        key=lambda key: int(key.split("_", 1)[1]),
    )
    return [str(payload[key]) for key in keys if str(payload[key]).strip()]


def _match_groups(
    docs: list[dict[str, Any]], lines: list[int | None]
) -> list[dict[str, list[int]]]:
    """Group consecutive turns. One-based indices point to raw text_N fields."""
    groups: list[dict[str, list[int]]] = []
    last = None
    for rank in sorted(range(len(lines)), key=lambda i: lines[i] or 0):
        line = lines[rank]
        pos = turn_position(docs[line - 1].get("parent_id")) if line else None
        if not (pos and last and pos[0] == last[0] and pos[1] <= last[1] + 1):
            groups.append({"Previous": [], "Match": [], "Next": []})
        groups[-1]["Match"].append(rank + 1)
        last = pos
    return sorted(groups, key=lambda group: min(group["Match"]))


def render_tool_body(payload: dict[str, Any]) -> str:
    """Group dialogue only for display. L1 observes the original cited excerpts."""
    groups = payload.get("turn_groups")
    if not groups:
        method = payload.get("method", "search")
        return "\n".join(_render_line(t, method) for t in _payload_texts(payload)) or "(no matching items)"
    return "\n\n".join(
        "\n".join(
            render_raw(payload[f"text_{i}"], role)
            for role in ("Previous", "Match", "Next")
            for i in group[role]
        )
        for group in groups
    )


def render_retrieval_results(
    calls: list[tuple[str, dict[str, Any]]],
    payloads: list[dict[str, Any]],
) -> str:
    """Keep all independently bounded results in request order."""

    blocks: list[str] = []
    for index, ((name, arguments), payload) in enumerate(
        zip(calls, payloads), start=1
    ):
        request = arguments.get("query") if name == "search" else arguments.get("script")
        header = (
            f"## call {index}: {name}\n"
            f"request: {request}\n"
            f"status: {'success' if payload.get('ok') else 'failed'}\n"
            f"returned_items: {max(0, int(payload.get('n_returned') or 0))}"
        )
        if payload.get("truncated"):
            header += "\ntruncated: true"
        if payload.get("ok"):
            body = render_tool_body(payload)
        else:
            body = f"error: {payload.get('error') or 'tool execution failed'}"
        blocks.append(f"{header}\n{body}")
    return "\n\n".join(blocks) or "(no retrieval result)"


@dataclass
class ToolRuntime:
    """Search/Bash-only retrieval runtime used by the two-phase controller."""

    corpus_dir: Path
    docs: list[dict[str, Any]]
    scratch_dir: Optional[Path] = None
    search_max_turns: int = 20
    bm25_topk: int = 10
    search_mode: str = "bm25"
    embedding_base_urls: tuple[str, ...] = ("http://127.0.0.1:18080/v1",)
    embedding_model: str = "bge-m3"
    embedding_api_key: str = "EMPTY"
    embedding_batch_size: int = 32
    embedding_timeout: float = 60.0
    embedding_cache_dir: Optional[Path] = None
    require_embedding_cache: bool = False
    rrf_k: int = 60
    max_parallel_retrievals: int = 4
    bash_timeout_s: float = 20.0
    max_script_chars: int = 16_000
    tokenizer: Any = None
    bm25: Any = None
    embedding_search: Optional[LocalEmbeddingSearch] = None

    def __post_init__(self) -> None:
        self.corpus_dir = Path(self.corpus_dir).resolve()
        if self.scratch_dir is not None:
            self.scratch_dir = Path(self.scratch_dir).resolve()
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
        if self.embedding_cache_dir is not None:
            self.embedding_cache_dir = Path(self.embedding_cache_dir).resolve()
        mode = str(self.search_mode or "bm25").strip().lower()
        if mode not in {"bm25", "embedding", "rrf"}:
            raise ValueError(f"invalid search_mode={self.search_mode!r}")
        self.search_mode = mode
        if mode in {"bm25", "rrf"} and self.bm25 is None:
            self.bm25 = get_shared_bm25(self.corpus_dir, self.docs)
        if mode in {"embedding", "rrf"} and self.embedding_search is None:
            self.embedding_search = get_shared_embedding_search(
                self.embedding_cache_dir or self.corpus_dir,
                self.docs,
                base_urls=normalize_base_urls(self.embedding_base_urls),
                model=self.embedding_model,
                api_key=self.embedding_api_key,
                batch_size=max(1, int(self.embedding_batch_size)),
                timeout=max(1.0, float(self.embedding_timeout)),
                require_cached=self.require_embedding_cache,
            )

    @staticmethod
    def _ref_meta(texts: list[str]) -> dict[str, Any]:
        refs = [raw for text in texts for raw in _REF_RE.findall(text)]
        return {"ref_ids": list(dict.fromkeys(refs))}

    def _ref_for_line(self, line: int | None) -> str | None:
        if line is None or not 1 <= line <= len(self.docs):
            return None
        raw = str(self.docs[line - 1].get("ref") or line).strip().strip("[]")
        return raw[1:] if raw[:1].casefold() == "r" else raw

    def _with_runtime_ref(self, line: int | None, contents: str) -> str:
        ref = self._ref_for_line(line)
        if not ref:
            return contents
        label = f"[R{ref}]"
        stripped = contents.lstrip()
        if stripped == label or stripped.startswith(f"{label} "):
            return stripped
        return f"{label} {contents}"

    def _search_hits(
        self, query: str, *, topk_override: int | None = None
    ) -> list[dict[str, Any]]:
        topk = max(
            1,
            int(self.bm25_topk if topk_override is None else topk_override),
        )
        if self.search_mode == "bm25":
            return list(self.bm25.search(query, topk=topk))
        if self.search_mode == "embedding":
            assert self.embedding_search is not None
            return list(self.embedding_search.search(query, topk=topk))

        assert self.bm25 is not None and self.embedding_search is not None
        candidate_k = min(len(self.docs), max(topk * 4, 20))
        sources = [
            self.bm25.search(query, topk=candidate_k),
            self.embedding_search.search(query, topk=candidate_k),
        ]
        fused: dict[int, dict[str, Any]] = {}
        rrf_k = max(1, int(self.rrf_k))
        for hits in sources:
            for rank, hit in enumerate(hits, start=1):
                try:
                    line = int(hit.get("line"))
                except (TypeError, ValueError):
                    continue
                if not 1 <= line <= len(self.docs):
                    continue
                item = fused.setdefault(
                    line,
                    {
                        "line": line,
                        "contents": self.docs[line - 1].get("contents"),
                        "score": 0.0,
                    },
                )
                item["score"] += 1.0 / (rrf_k + rank)
        ranked = sorted(
            fused.values(),
            key=lambda item: (-float(item["score"]), int(item["line"])),
        )
        return ranked[:topk]

    def _dialogue_results(
        self, texts: list[str], lines: list[int | None]
    ) -> tuple[list[str], bool, dict[str, Any]]:
        """Budget hits first, then take the nearest chunk of each adjacent turn."""
        clipped = False
        while True:
            groups = _match_groups(self.docs, lines)
            # Count the exact rendered body, including labels and group separators.
            payload = _texts_payload(texts, extra={"turn_groups": groups})
            used = len(render_tool_body(payload))
            if used <= TOOL_RESULT_CHARS:
                break
            clipped = True
            room = TOOL_RESULT_CHARS - used + len(render_raw(texts[-1], "Match"))
            visible = _fit_line(texts[-1], room, "search", "Match")
            if visible:
                texts[-1] = visible
                break
            # Drop a hit if its citation and at least one character cannot fit.
            texts.pop()
            lines.pop()

        audit = dict(primary_count=len(texts), turn_groups=groups, context_refs=[])
        if clipped:
            return texts, True, audit

        seen = {line - 1 for line in lines if line}
        for group in groups:
            matches = group["Match"]
            if min(matches) > 5:
                break
            # Extend the outer edges of a run, including adjacent lower-ranked hits.
            for role, rank, offset in (("Previous", matches[0], -1), ("Next", matches[-1], 1)):
                line = lines[rank - 1]
                if line is None:
                    continue
                hit = self.docs[line - 1]
                position = turn_position(hit.get("parent_id"))
                if position is None:
                    continue
                session, number = position
                start = line - int(hit["chunk_index"])
                pos = start - 1 if offset < 0 else start + hit["num_chunks"]
                if not 0 <= pos < len(self.docs):
                    continue
                neighbor = self.docs[pos]
                # pos is already the previous turn's last child or the next
                # turn's first child, even for a hit in the middle of a turn.
                if pos in seen or neighbor.get("parent_id") != f"s{session}:m{number + offset}":
                    continue
                if self.search_max_turns > 0 and len(texts) >= self.search_max_turns:
                    break
                text = self._with_runtime_ref(pos + 1, neighbor["contents"].strip())
                cost = 1 + len(render_raw(text, role))
                if used + cost <= TOOL_RESULT_CHARS:
                    texts.append(text)
                    group[role].append(len(texts))
                    audit["context_refs"].append(neighbor["ref"])
                    seen.add(pos)
                    used += cost
        return texts, False, audit

    def _search(
        self,
        arguments: dict[str, Any],
        *,
        topk_override: int | None = None,
    ) -> dict[str, Any]:
        if set(arguments) != {"query"}:
            return {
                "ok": False,
                "error": "search requires exactly query",
                "n_returned": 0,
            }
        query = str(arguments.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "search query must not be empty", "n_returned": 0}
        try:
            hits = self._search_hits(query, topk_override=topk_override)
        except Exception as exc:
            return {
                "ok": False,
                "error": f"search_runtime_error: {type(exc).__name__}: {exc}",
                "n_returned": 0,
            }
        texts: list[str] = []
        lines = []
        for hit in hits:
            contents = str(hit.get("contents") or "").strip()
            if not contents:
                continue
            try:
                line = int(hit.get("line"))
            except (TypeError, ValueError):
                line = None
            if line is not None and not 1 <= line <= len(self.docs):
                line = None
            candidate = self._with_runtime_ref(line, contents)
            if self.search_max_turns > 0 and len(texts) >= self.search_max_turns:
                break
            texts.append(candidate)
            lines.append(line)
        if any(line and turn_position(self.docs[line - 1].get("parent_id")) for line in lines):
            texts, clipped, audit = self._dialogue_results(texts, lines)
        else:
            texts, clipped = _bounded_lines(texts, "search")
            audit = {}
        truncated = clipped or len(texts) < len(hits)
        return _texts_payload(
            texts,
            method="search",
            extra={
                "source": self.search_mode,
                **audit,
                "n_candidates": len(hits),
                "n_returned": len(texts),
                "truncated": truncated,
                **self._ref_meta(texts),
            },
        )

    def execute_controller_search(
        self,
        *,
        query: str,
        topk: int = 10,
    ) -> dict[str, Any]:
        """Execute a controller-initiated search without changing tool schemas."""

        return self._search(
            {"query": query},
            topk_override=max(1, int(topk)),
        )

    def _bash_command(self, script: str) -> tuple[list[str], dict[str, str]] | dict[str, Any]:
        blocked_network = (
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
        lowered = script.casefold()
        blocked = next((token for token in blocked_network if token in lowered), None)
        if blocked:
            return {"ok": False, "error": f"bash_network_forbidden: {blocked.strip()}", "n_returned": 0}
        if re.search(r"(^|[;&|]\s*)cd(?:\s|$)", script):
            return {"ok": False, "error": "bash_cd_forbidden", "n_returned": 0}
        bwrap = shutil.which("bwrap")
        bash = shutil.which("bash")
        if not bwrap or not bash:
            return {"ok": False, "error": "bash_sandbox_unavailable", "n_returned": 0}

        command = [
            bwrap,
            "--die-with-parent",
            "--unshare-user",
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--new-session",
            "--dir",
            "/bin",
            "--ro-bind",
            str(Path(bash).resolve()),
            "/bin/bash",
            "--dir",
            "/tools",
            "--ro-bind",
            "/lib",
            "/lib",
        ]
        if Path("/lib64").exists():
            command.extend(["--ro-bind", "/lib64", "/lib64"])
        for name in (
            "rg",
            "grep",
            "awk",
            "sed",
            "sort",
            "uniq",
            "head",
            "tail",
            "cut",
            "wc",
            "tr",
            "cat",
            "nl",
            "tac",
            "seq",
            "comm",
            "paste",
            "join",
            "xargs",
            "find",
            "date",
            "bc",
        ):
            binary = shutil.which(name)
            if binary:
                command.extend(["--ro-bind", str(Path(binary).resolve()), f"/tools/{name}"])
        command.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])
        command.extend(["--ro-bind", str(self.corpus_dir), "/memory"])
        if self.scratch_dir is not None:
            command.extend(["--bind", str(self.scratch_dir), "/scratch"])
        else:
            command.extend(["--tmpfs", "/scratch"])
        command.extend(
            [
                "--chdir",
                "/memory",
                "--setenv",
                "HOME",
                "/scratch",
                "--setenv",
                "PATH",
                "/tools",
                "--setenv",
                "LC_ALL",
                "C",
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                script,
            ]
        )
        return command, {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}

    def _bash(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if set(arguments) != {"script"}:
            return {
                "ok": False,
                "error": "bash requires exactly script",
                "n_returned": 0,
            }
        script = str(arguments.get("script") or "").strip()
        if not script:
            return {"ok": False, "error": "bash script must not be empty", "n_returned": 0}
        if len(script) > max(1, int(self.max_script_chars)):
            return {"ok": False, "error": "bash_script_too_long", "n_returned": 0}
        built = self._bash_command(script)
        if isinstance(built, dict):
            return built
        command, environment = built
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(0.1, float(self.bash_timeout_s)),
                check=False,
                env=environment,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "bash_timeout", "n_returned": 0}
        stderr = (completed.stderr or "").strip()
        if completed.returncode not in {0, 1} or (completed.returncode == 1 and stderr):
            return {
                "ok": False,
                "error": f"bash_runtime_error: exit={completed.returncode}: {stderr[:1000]}",
                "n_returned": 0,
            }
        raw_lines = [line.strip() for line in (completed.stdout or "").splitlines() if line.strip()]
        texts: list[str] = []
        for line in raw_lines:
            numbered = re.match(r"^\s*(\d+)(?::|-|\t|\s{2,})(.*)$", line)
            if numbered and 1 <= int(numbered.group(1)) <= len(self.docs):
                texts.append(
                    self._with_runtime_ref(
                        int(numbered.group(1)),
                        numbered.group(2).strip(),
                    )
                )
            else:
                texts.append(line)
        packed, truncated = _bounded_lines(texts, "bash")
        return _texts_payload(
            packed,
            method="bash",
            extra={
                "source": "bash",
                "exit_code": completed.returncode,
                "n_output_lines": len(raw_lines),
                "n_returned": len(packed),
                "truncated": truncated,
                **self._ref_meta(packed),
            },
        )

    def execute_retrieval_batch(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        **_: Any,
    ) -> list[dict[str, Any]]:
        requested = list(calls or [])
        limit = max(1, min(4, int(self.max_parallel_retrievals)))
        if not requested:
            return [{"ok": False, "error": "missing retrieval call", "n_returned": 0}]
        if len(requested) > limit:
            return [
                {
                    "ok": False,
                    "error": f"too_many_parallel_retrievals: maximum={limit}",
                    "n_returned": 0,
                }
                for _ in requested
            ]

        def execute_one(call: tuple[str, dict[str, Any]]) -> dict[str, Any]:
            name, arguments = call
            if name == "search":
                return self._search(arguments)
            if name == "bash":
                return self._bash(arguments)
            return {
                "ok": False,
                "error": f"invalid retrieval tool: {name}",
                "n_returned": 0,
            }

        if len(requested) == 1:
            return [execute_one(requested[0])]
        with ThreadPoolExecutor(max_workers=len(requested)) as pool:
            return list(pool.map(execute_one, requested))

    def execute_search_batch(
        self, arguments_batch: list[dict[str, Any]], **_: Any
    ) -> list[dict[str, Any]]:
        return self.execute_retrieval_batch(
            [("search", arguments) for arguments in arguments_batch]
        )

    def execute_bash_batch(
        self, arguments_batch: list[dict[str, Any]], **_: Any
    ) -> list[dict[str, Any]]:
        return self.execute_retrieval_batch(
            [("bash", arguments) for arguments in arguments_batch]
        )

__all__ = [
    "SEARCH_TOOL_NAMES",
    "SUMMARY_TOOL_NAMES",
    "TOOL_NAMES",
    "ToolRuntime",
    "build_tool_schemas",
    "format_rn",
    "render_retrieval_results",
    "render_tool_body",
    "schemas_for_phase",
    "TOOL_RESULT_CHARS",
    "write_retrieval_corpus_view",
]
