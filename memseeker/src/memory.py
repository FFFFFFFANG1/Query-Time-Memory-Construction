"""Three-layer memory for MemSeeker."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bm25 import count_tokens
from .corpus import render_raw


_CITATION_RE = re.compile(
    r"(?:\[(?P<bracket>R\d+(?:\.\d+)?(?:\s*,\s*R\d+(?:\.\d+)?)*)\]|"
    r"\((?P<paren>R\d+(?:\.\d+)?(?:\s*,\s*R\d+(?:\.\d+)?)*)\))",
    re.IGNORECASE,
)
_SOURCE = r"(?:R\d+(?:\.\d+)?|C[1-9]\d*(?:-revise)?)"
_SOURCES = rf"{_SOURCE}(?:\s*,\s*{_SOURCE})*"
_MIXED_CITATION_RE = re.compile(
    rf"\[(?P<bracket>{_SOURCES})\]|\((?P<paren>{_SOURCES})\)", re.I
)
_CITATION_NUMBER_RE = re.compile(r"R(\d+(?:\.\d+)?)", re.IGNORECASE)


def _clean_text(value: Any, *, max_chars: int) -> str:
    text = " ".join(str(value or "").split()).strip()
    if len(text) > max_chars:
        raise ValueError(f"memory item exceeds {max_chars} characters")
    return text


def _clean_list(value: Any, *, max_items: int, max_chars: int) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    cleaned: list[str] = []
    for raw in values:
        item = _clean_text(raw, max_chars=max_chars)
        if item and item not in cleaned:
            cleaned.append(item)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _normalize_ref(value: Any) -> str:
    raw = str(value or "").strip().strip("[]")
    if raw[:1].casefold() == "r":
        raw = raw[1:]
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return ""
    return ".".join(str(int(part)) for part in raw.split("."))


def citations_in_known(known: list[str]) -> list[str]:
    """Return unique record numbers in first-mention order."""

    ordered: list[str] = []
    for item in known:
        for match in _MIXED_CITATION_RE.finditer(str(item or "")):
            group = match.group("bracket") or match.group("paren") or ""
            for raw_ref in _CITATION_NUMBER_RE.findall(group):
                ref = _normalize_ref(raw_ref)
                if ref not in ordered:
                    ordered.append(ref)
    return ordered


def retrieval_request(tool_name: str, arguments: dict[str, Any]) -> str:
    """Keep the original retrieval request for the compact L2 ledger."""
    return str(arguments.get("query" if tool_name == "search" else "script") or "")


@dataclass
class L0Memory:
    """Durable structured Markdown memory whose canonical file is ``l0.txt``."""

    max_known: int = 20
    max_gap: int = 20
    max_hypotheses: int = 20
    max_item_chars: int = 500
    known: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    het_mode: str = "static"

    def to_dict(self) -> dict[str, Any]:
        return {
            "known": list(self.known),
            "gaps": list(self.gaps),
        }

    def seed_root_gap(self, question: str) -> None:
        if self.gaps:
            return
        text = " ".join(f"Evidence needed to answer: {question}".split()).strip()
        text = text[: max(1, int(self.max_item_chars))]
        self.gaps = [text]

    def render(self) -> str:
        lines: list[str] = ["# Known"]
        lines.extend(f"{index}. {item}" for index, item in enumerate(self.known, start=1))
        lines.extend(["", "# Gaps"])
        lines.extend(f"{index}. {item}" for index, item in enumerate(self.gaps, start=1))
        return "\n".join(lines) + "\n"

    def parse(self, text: str) -> dict[str, Any]:
        """Parse the canonical ``# Known`` / ``# Gaps`` Markdown structure."""

        known: list[str] = []
        gaps: list[str] = []
        section: str | None = None
        seen_headers: list[str] = []
        for line_number, raw in enumerate(str(text or "").splitlines(), start=1):
            if not raw.strip():
                continue
            line = raw.strip()
            if line in {"# Known", "# Gaps"}:
                expected = "# Known" if not seen_headers else "# Gaps"
                if line != expected or line in seen_headers:
                    raise ValueError("l0.txt must contain # Known then # Gaps exactly once")
                seen_headers.append(line)
                section = "known" if line == "# Known" else "gaps"
                continue
            if section is None:
                raise ValueError(f"l0.txt content before # Known on line {line_number}")
            items = known if section == "known" else gaps
            numbered = re.fullmatch(r"(\d+)\.\s+(.+)", line)
            if not numbered or int(numbered.group(1)) != len(items) + 1:
                raise ValueError(
                    f"{section.title()} items must use contiguous numbering on line {line_number}"
                )
            items.append(numbered.group(2).strip())

        if seen_headers != ["# Known", "# Gaps"]:
            raise ValueError("l0.txt must contain # Known then # Gaps exactly once")
        known = _clean_list(
            known,
            max_items=max(0, int(self.max_known)),
            max_chars=max(1, int(self.max_item_chars)),
        )
        if len(gaps) > max(0, int(self.max_gap)):
            raise ValueError(f"L0 contains more than {self.max_gap} gaps")
        gaps = [_clean_text(item, max_chars=max(1, int(self.max_item_chars))) for item in gaps]
        known_ids = [m[1] for item in known if (m := re.match(r"^\[(K[0-9]+)\]", item))]
        if len(set(known_ids)) != len(known_ids):
            raise ValueError("Known IDs must be unique within l0.txt")
        updating = self.het_mode == "temporal"
        if updating:
            from .het_update import operations
        citation_re = _MIXED_CITATION_RE if updating else _CITATION_RE
        for item in known:
            if not updating and re.search(r"\bC[1-9]\d*-revise\b", item, re.I):
                raise ValueError("use only raw record citations (Rn.n)")
            claim_ops = operations(item) if updating else ()
            has_raw = any(
                _CITATION_NUMBER_RE.search(match.group("bracket") or match.group("paren") or "")
                for match in citation_re.finditer(item)
            )
            if has_raw:
                continue
            if claim_ops:
                if any(op == "revise" for _, op in claim_ops):
                    raise ValueError("a claim revision requires an explicit (Rn.n) citation")
                # The agent separately resolves these IDs against this query's retrieved claims.
                continue
            suffix = " or cite a retrieved claim (Cn)" if updating else ""
            raise ValueError(f"each known item must include at least one explicit (Rn.n) citation{suffix}")
        return {"known": known, "gaps": gaps}

    def replace_from_text(self, text: str) -> dict[str, Any] | None:
        """Replace known facts and open gaps after validation."""

        validated = self.parse(text)
        before = self.to_dict()
        if validated == before:
            return None
        self.known = validated["known"]
        self.gaps = validated["gaps"]
        return before


def _require_l0_path(value: Any) -> None:
    normalized = str(value or "").strip()
    if normalized not in {"l0.txt", "./l0.txt"}:
        raise ValueError("file tool path must be exactly l0.txt")


def execute_l0_file_tool(
    l0: L0Memory,
    path: str | Path,
    *,
    name: str,
    arguments: dict[str, Any],
    citation_catalog: set[str] | None = None,
) -> dict[str, Any] | None:
    """Execute a validated file call; return ``None`` when content is unchanged."""

    target = Path(path)
    if target.name != "l0.txt":
        raise ValueError("L0 workspace file must be named l0.txt")
    if name == "write_file":
        if set(arguments) != {"path", "content"}:
            raise ValueError("write_file requires exactly path and content")
        _require_l0_path(arguments.get("path"))
        candidate = str(arguments.get("content") or "")
    else:
        raise ValueError(f"unsupported L0 file tool: {name}")

    proposed = l0.parse(candidate)
    if citation_catalog is not None:
        normalized_catalog = {
            ref
            for value in citation_catalog
            if (ref := _normalize_ref(value))
        }
        unresolved = [
            ref
            for item in proposed["known"]
            for ref in citations_in_known([item])
            if ref not in normalized_catalog
        ]
        if unresolved:
            rendered = ", ".join(
                f"[R{ref}]" for ref in dict.fromkeys(unresolved)
            )
            raise ValueError(
                "L0 known citations are not resolvable in the active corpus "
                f"catalog: {rendered}"
            )

    before = l0.replace_from_text(candidate)
    if before is None:
        return None
    canonical = l0.render()
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(canonical, encoding="utf-8")
    temporary.replace(target)
    return before


@dataclass
class L1CitationFIFO:
    """L0-cited spans actually observed in raw tool bodies, ordered by promotion."""

    docs: list[dict[str, Any]]
    capacity: int = 10
    _fifo: list[str] = field(default_factory=list)
    _previous_refs: set[str] = field(default_factory=set)
    _spans: dict[str, list[tuple[int, int]]] = field(default_factory=dict, init=False)
    _catalog: dict[str, dict[str, Any]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for index, doc in enumerate(self.docs, start=1):
            ref = _normalize_ref(doc.get("ref") or index)
            if ref:
                self._catalog[ref] = doc

    def _source(self, ref: str) -> str:
        return str(self._catalog[ref].get("contents") or "").replace("\r", " ").replace("\n", " ").strip()

    def observe(self, payloads: list[dict[str, Any]]) -> None:
        """Track exact visible ranges, excluding requests, HET text and diagnostics."""
        for payload in payloads:
            if not payload.get("ok"):
                continue
            for key, value in payload.items():
                if not key.startswith("text_"):
                    continue
                line = str(value).replace("\r", " ").replace("\n", " ").strip()
                match = re.match(r"^\[R(\d+(?:\.\d+)?)\]\s*(.+)$", line, re.I)
                if not match:
                    continue
                ref, fragment = _normalize_ref(match[1]), match[2].strip()
                if ref not in self._catalog or not fragment:
                    continue
                source = self._source(ref)
                start = source.find(fragment)
                if start < 0:
                    # Transformed output cannot be safely attributed to a raw span.
                    continue
                spans = self._spans.setdefault(ref, [])
                spans.append((start, start + len(fragment)))
                merged = []
                for left, right in sorted(spans):
                    if merged and left <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], right))
                    else:
                        merged.append((left, right))
                self._spans[ref] = merged

    def sync(self, known: list[str]) -> None:
        current = [ref for ref in citations_in_known(known) if ref in self._spans]
        current_set = set(current)
        self._fifo = [ref for ref in self._fifo if ref in current_set]
        for ref in current:
            if (
                ref not in self._previous_refs
                and ref not in self._fifo
                and ref in self._catalog
            ):
                self._fifo.append(ref)
        capacity = max(0, min(10, int(self.capacity)))
        self._fifo = self._fifo[-capacity:] if capacity else []
        self._previous_refs = current_set

    @property
    def refs(self) -> list[str]:
        return [f"[R{ref}]" for ref in self._fifo]

    @property
    def catalog_refs(self) -> set[str]:
        """Normalized references that can be materialized into L1."""

        return set(self._catalog)

    def _excerpt(self, ref: str) -> str:
        source = self._source(ref)
        parts = []
        cursor = 0
        for start, end in self._spans[ref]:
            if start > cursor:
                parts.append("[…]")
            parts.append(source[start:end])
            cursor = end
        if cursor < len(source):
            parts.append("[…]")
        return "".join(parts)

    def records(self) -> list[str]:
        return [
            f"[R{ref}] {self._excerpt(ref)}"
            for ref in self._fifo
        ]

    def render(self) -> str:
        return "\n".join(render_raw(item) for item in self.records()) if self._fifo else "(empty)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "capacity": max(0, min(10, int(self.capacity))),
            "refs": self.refs,
            "records": self.records(),
        }


def _truncate_prefix(text: str, *, max_tokens: int, tokenizer: Any = None) -> str:
    if count_tokens(text, tokenizer) <= max_tokens:
        return text
    marker = " …[truncated]"
    if (
        tokenizer is not None
        and hasattr(tokenizer, "encode")
        and hasattr(tokenizer, "decode")
    ):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            marker_ids = tokenizer.encode(marker, add_special_tokens=False)
            keep = max(0, max_tokens - len(marker_ids))
            return tokenizer.decode(ids[:keep]) + marker
        except Exception:
            pass
    # count_tokens uses a three-characters-per-token fallback.
    keep_chars = max(0, max_tokens * 3 - len(marker))
    return text[:keep_chars] + marker


@dataclass
class L2HistoryItem:
    iteration: int
    tool_name: str
    request: str
    status: str
    returned: int
    feedback: str
    truncated: bool
    promoted: list[str] = field(default_factory=list)

    def render(self) -> str:
        promoted = ",".join(self.promoted) if self.promoted else "none"
        request = json.dumps(self.request, ensure_ascii=False)
        return (
            f"[iter {self.iteration}] [{self.tool_name}] "
            f"request={request} "
            f"status={self.status} returned={self.returned} promoted={promoted} "
            f"truncated={self.truncated} feedback={self.feedback}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "tool_name": self.tool_name,
            "request": self.request,
            "tool_return": {
                "status": self.status,
                "returned": self.returned,
                "truncated": self.truncated,
                "feedback": self.feedback,
                "promoted": list(self.promoted),
            },
        }


@dataclass
class L2History:
    """Compact search/bash ledger; raw returns and reasoning are never retained."""

    request_max_tokens: int = 100
    tokenizer: Any = None
    items: list[L2HistoryItem] = field(default_factory=list)

    def append_iteration(
        self,
        *,
        iteration: int,
        calls: list[tuple[str, dict[str, Any]]],
        payloads: list[dict[str, Any]],
        promoted_refs: set[str],
        answered: bool = False,
        answer_failed: bool = False,
        write_failed: bool = False,
        retry: bool = False,
    ) -> None:
        for (tool_name, arguments), payload in zip(calls, payloads):
            request = retrieval_request(tool_name, arguments)
            request = _truncate_prefix(
                request,
                max_tokens=max(1, int(self.request_max_tokens)),
                tokenizer=self.tokenizer,
            )
            result_refs = [
                ref
                for raw_ref in payload.get("ref_ids", [])
                if (ref := _normalize_ref(raw_ref))
            ]
            promoted = [
                f"[R{ref}]" for ref in result_refs if ref in promoted_refs
            ]
            returned = max(0, int(payload.get("n_returned") or 0))
            if not payload.get("ok"):
                feedback = "tool execution failed"
            elif retry:
                feedback = "batch retried before summary"
            elif write_failed:
                feedback = "summary write failed, memory unchanged"
            elif answer_failed:
                feedback = "answer pending repair"
            elif answered:
                feedback = "summary answered directly"
            elif not returned:
                feedback = "no matching items returned"
            elif promoted:
                feedback = "returned evidence was promoted into known"
            else:
                feedback = "returned evidence was not promoted into known"
            self.items.append(
                L2HistoryItem(
                    iteration=max(1, int(iteration)),
                    tool_name=tool_name,
                    request=request,
                    status="success" if payload.get("ok") else "failed",
                    returned=returned,
                    truncated=bool(payload.get("truncated")),
                    feedback=feedback,
                    promoted=promoted,
                )
            )

    def render(self) -> str:
        return "\n".join(item.render() for item in self.items) or "(empty)"

    def to_dict(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.items]


def persist_memory_layers(
    directory: str | Path,
    *,
    l0: L0Memory,
    l1: L1CitationFIFO,
    l2: L2History,
) -> None:
    """Atomically persist controller-owned snapshots for inspection."""

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    l0_path = target / "l0.txt"
    l0_temporary = l0_path.with_suffix(l0_path.suffix + ".tmp")
    l0_temporary.write_text(l0.render(), encoding="utf-8")
    l0_temporary.replace(l0_path)
    snapshots = {
        "l1.json": l1.to_dict(),
        "l2.json": l2.to_dict(),
    }
    for name, value in snapshots.items():
        path = target / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


__all__ = [
    "L0Memory",
    "L1CitationFIFO",
    "L2History",
    "L2HistoryItem",
    "execute_l0_file_tool",
    "citations_in_known",
    "retrieval_request",
    "persist_memory_layers",
]
