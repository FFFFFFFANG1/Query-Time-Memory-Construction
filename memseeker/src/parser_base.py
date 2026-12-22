"""Parse native Chat Completions tool calls."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class ParsedAction:
    name: Optional[str]
    arguments: dict[str, Any]
    raw_tool_call: Optional[str]
    thinking: Optional[str]
    error: Optional[str]
    tool_call_only: str


def _native_tool_parts(tool_call: Any) -> tuple[str, Any]:
    """Extract ``(name, arguments)`` from OpenAI objects or plain dicts."""
    if isinstance(tool_call, dict):
        function = tool_call.get("function") or {}
        return str(function.get("name") or ""), function.get("arguments", {})
    function = getattr(tool_call, "function", None)
    return (
        str(getattr(function, "name", "") or ""),
        getattr(function, "arguments", "{}") or "{}",
    )


def _quote_bare_json_strings(text: str) -> str:
    """Quote bare object/array string values so slightly-invalid JSON can parse.

    Models sometimes emit ``{"gap": some text, "known": more text}`` or
    ``["a", b without quotes]``. Quotes around string values are optional for us.
    """
    out: list[str] = []
    i = 0
    n = len(text)

    def _peek_ws(j: int) -> int:
        while j < n and text[j].isspace():
            j += 1
        return j

    def _is_value_start(ch: str) -> bool:
        return ch in '"\'{[tfn' or ch.isdigit() or ch in "-+"

    def _read_bare_string(start: int, *, end_at_comma: bool) -> tuple[str, int]:
        """Read until a structural boundary; return (raw_value, index_after)."""
        j = start
        while j < n:
            ch = text[j]
            if ch == "}":
                break
            if ch == "]" and not end_at_comma:
                # inside object value that somehow has ]; treat as content
                pass
            if end_at_comma and ch == "]":
                break
            if ch == ",":
                # Object: comma starts next `"key"`; array: next element.
                k = _peek_ws(j + 1)
                if end_at_comma:
                    break
                if k < n and text[k] == '"':
                    break
                if k < n and _is_value_start(text[k]):
                    break
                if k >= n or text[k] in "}]":
                    break
            j += 1
        raw = text[start:j].rstrip()
        # Drop a trailing comma that belongs to the object/array separator.
        return raw, j

    while i < n:
        ch = text[i]
        if ch == '"':
            # Pass through a JSON string, including escapes.
            out.append(ch)
            i += 1
            while i < n:
                c = text[i]
                out.append(c)
                i += 1
                if c == "\\":
                    if i < n:
                        out.append(text[i])
                        i += 1
                    continue
                if c == '"':
                    break
            continue

        if ch == ":":
            out.append(ch)
            i += 1
            j = _peek_ws(i)
            out.append(text[i:j])
            i = j
            if i >= n:
                break
            if _is_value_start(text[i]):
                continue
            bare, nxt = _read_bare_string(i, end_at_comma=False)
            out.append(json.dumps(bare, ensure_ascii=False))
            i = nxt
            continue

        if ch == "[":
            out.append(ch)
            i += 1
            while True:
                j = _peek_ws(i)
                out.append(text[i:j])
                i = j
                if i >= n:
                    break
                if text[i] == "]":
                    break
                if _is_value_start(text[i]):
                    # Let the main loop handle quoted/object/array/number/keyword.
                    break
                bare, nxt = _read_bare_string(i, end_at_comma=True)
                out.append(json.dumps(bare, ensure_ascii=False))
                i = nxt
                j = _peek_ws(i)
                out.append(text[i:j])
                i = j
                if i < n and text[i] == ",":
                    out.append(",")
                    i += 1
                    continue
                break
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _as_str_list(value: Any) -> list[str]:
    """Normalize gap/known-like fields: one string or a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    s = str(value).strip()
    return [s] if s else []


def _normalize_tool_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    if name == "summarize":
        if "gap" in args:
            args["gap"] = _as_str_list(args.get("gap"))
        if "known" in args:
            args["known"] = _as_str_list(args.get("known"))
    elif name == "answer" and "answer" in args and args["answer"] is not None:
        args["answer"] = str(args["answer"])
    elif name == "search":
        if "text" in args and args["text"] is not None:
            args["text"] = str(args["text"])
        if "method" in args and args["method"] is not None:
            args["method"] = str(args["method"])
    return args


def _loads_tool_arguments(raw_arguments: Any) -> tuple[dict[str, Any], str]:
    """Parse tool arguments; tolerate unquoted string values for gap/known/etc."""
    if isinstance(raw_arguments, dict):
        return raw_arguments, json.dumps(raw_arguments, ensure_ascii=False)

    raw_text = str(raw_arguments or "{}").strip() or "{}"
    candidates = [raw_text]
    repaired = _quote_bare_json_strings(raw_text)
    if repaired != raw_text:
        candidates.append(repaired)

    last_exc: Exception | None = None
    for cand in candidates:
        try:
            data = json.loads(cand)
        except (json.JSONDecodeError, TypeError) as exc:
            last_exc = exc
            continue
        if not isinstance(data, dict):
            last_exc = TypeError("tool arguments must decode to an object")
            continue
        return data, raw_text
    assert last_exc is not None
    raise last_exc


def parse_native_tool_calls(
    *,
    content: Optional[str],
    tool_calls: Any,
    reasoning: Optional[str] = None,
    max_parallel_searches: int = 2,
) -> list[ParsedAction]:
    """Parse one native tool-calling phase.

    A SEARCH phase may contain up to ``max_parallel_searches`` search calls.
    SUMMARIZE and ANSWER phases contain exactly one call. State-specific tool
    validation is performed by the controller in ``agent.py``.
    """
    thinking = (reasoning or "").strip() or (content or "").strip() or None
    calls = list(tool_calls or [])
    if not calls:
        return [
            ParsedAction(
                name=None,
                arguments={},
                raw_tool_call=None,
                thinking=thinking,
                error="no native tool call found",
                tool_call_only="",
            )
        ]

    parsed_calls: list[ParsedAction] = []
    for tool_call in calls:
        name, raw_arguments = _native_tool_parts(tool_call)
        name = name.strip().lower()
        try:
            arguments, raw_arguments_text = _loads_tool_arguments(raw_arguments)
            arguments = _normalize_tool_arguments(name, arguments)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            rendered = json.dumps(
                {"name": name, "arguments": raw_arguments}, ensure_ascii=False
            )
            parsed_calls.append(
                ParsedAction(
                    name=name or None,
                    arguments={},
                    raw_tool_call=str(raw_arguments),
                    thinking=thinking,
                    error=f"invalid arguments for {name or 'tool'}: {exc}",
                    tool_call_only=rendered,
                )
            )
            # Keep scanning later calls so a bad summarize does not drop search.
            thinking = None
            continue

        rendered = json.dumps(
            {"name": name, "arguments": arguments}, ensure_ascii=False
        )
        if name not in {"search", "summarize", "answer"}:
            parsed_calls.append(
                ParsedAction(
                    name=name or None,
                    arguments=arguments,
                    raw_tool_call=raw_arguments_text,
                    thinking=thinking,
                    error=f"unknown native tool: {name!r}",
                    tool_call_only=rendered,
                )
            )
            thinking = None
            continue
        parsed_calls.append(
            ParsedAction(
                name=name,
                arguments=arguments,
                raw_tool_call=raw_arguments_text,
                thinking=thinking,
                error=None,
                tool_call_only=rendered,
            )
        )
        thinking = None

    good = [a for a in parsed_calls if not a.error]
    if not good:
        return [parsed_calls[0]]

    first = good[0]
    if first.name != "search":
        return [first]
    limit = max(1, int(max_parallel_searches))
    return [action for action in good if action.name == "search"][:limit]


# Title / name abbreviations whose trailing '.' is NOT a sentence end.
_ABBREV_BEFORE_DOT = {
    "st", "mr", "mrs", "ms", "dr", "prof", "jr", "sr", "vs", "etc",
    "approx", "inc", "ltd", "dept", "ave", "blvd", "rd", "no", "nos",
    "fig", "vol", "pp", "cf", "al", "eg", "ie", "gen", "gov", "sgt",
    "capt", "col", "rev", "hon",
}


def truncate_think_first_sentence(text: str) -> str:
    """Keep only the first sentence while avoiding common false boundaries."""
    text = (text or "").strip()
    if not text:
        return text
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch not in ".!?":
            i += 1
            continue
        if ch == ".":
            if text.startswith("...", i):
                i += 3
                continue
            if i > 0 and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit():
                i += 1
                continue
            j = i - 1
            while j >= 0 and text[j].isalpha():
                j -= 1
            word = text[j + 1 : i]
            if word.lower() in _ABBREV_BEFORE_DOT:
                i += 1
                continue
            if len(word) == 1 and word.isalpha():
                i += 1
                continue
            if re.match(r"^\s+[a-z]", text[i + 1 :]):
                i += 1
                continue
        return text[: i + 1].rstrip()
    return text
