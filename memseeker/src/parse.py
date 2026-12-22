"""Native-call parser for the v2 search-summary protocol."""
from __future__ import annotations

import json
from typing import Any, Optional

from .parser_base import ParsedAction, _loads_tool_arguments, _native_tool_parts

from .tools import SEARCH_TOOL_NAMES, SUMMARY_TOOL_NAMES, TOOL_NAMES


def _normalize(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(arguments)
    if name == "search" and normalized.get("query") is not None:
        normalized["query"] = str(normalized["query"])
    elif name == "bash" and normalized.get("script") is not None:
        normalized["script"] = str(normalized["script"])
    elif name == "write_file":
        if normalized.get("path") is not None:
            normalized["path"] = str(normalized["path"])
        if normalized.get("content") is not None:
            normalized["content"] = str(normalized["content"])
    elif name == "answer" and normalized.get("answer") is not None:
        normalized["answer"] = str(normalized["answer"])
    return normalized


def parse_native_tool_calls(
    *,
    content: Optional[str],
    tool_calls: Any,
    reasoning: Optional[str] = None,
) -> list[ParsedAction]:
    """Parse every emitted native call without phase-dependent mutation."""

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

    parsed: list[ParsedAction] = []
    for call in calls:
        name, raw_arguments = _native_tool_parts(call)
        name = name.strip().lower()
        try:
            arguments, raw_text = _loads_tool_arguments(raw_arguments)
            arguments = _normalize(name, arguments)
            error = None if name in TOOL_NAMES else f"unknown native tool: {name!r}"
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            arguments = {}
            raw_text = str(raw_arguments)
            error = f"invalid arguments for {name or 'tool'}: {exc}"
        rendered = json.dumps(
            {"name": name, "arguments": arguments if not error else raw_arguments},
            ensure_ascii=False,
            default=str,
        )
        parsed.append(
            ParsedAction(
                name=name or None,
                arguments=arguments,
                raw_tool_call=raw_text,
                thinking=thinking,
                error=error,
                tool_call_only=rendered,
            )
        )
        thinking = None
    return parsed


def validate_phase_actions(
    actions: list[ParsedAction],
    *,
    phase: str,
    max_parallel_retrievals: int = 4,
) -> Optional[str]:
    """Return the protocol violation for a phase, if any."""

    errors = [str(action.error) for action in actions if action.error]
    if errors:
        return "; ".join(dict.fromkeys(errors))
    if phase == "search":
        limit = max(1, min(4, int(max_parallel_retrievals)))
        if not 1 <= len(actions) <= limit:
            return f"search phase requires 1..{limit} retrieval calls"
        if any(action.name not in SEARCH_TOOL_NAMES for action in actions):
            return "search phase accepts only search/bash calls"
        return None
    if phase == "summary":
        if len(actions) != 1:
            return "summary phase requires exactly one call"
        if actions[0].name not in SUMMARY_TOOL_NAMES:
            return "summary phase accepts only write_file/answer"
        return None
    return f"invalid phase: {phase!r}"


__all__ = [
    "ParsedAction",
    "parse_native_tool_calls",
    "validate_phase_actions",
]
