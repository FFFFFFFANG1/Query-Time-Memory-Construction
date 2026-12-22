"""Controller-owned raw plus optional HET first retrieval for MemSeeker.

Speculative retrieval executes the original question against raw records and,
when enabled, causally prior HET claim peaks before the first LLM call. A
successful result replaces only the first search-phase model call; the normal
summary/answer phase, memory commit, budget, and history rules remain unchanged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .tools import ToolRuntime, render_tool_body


@dataclass(frozen=True)
class SpeculativeRetrieval:
    calls: list[tuple[str, dict[str, Any]]]
    payloads: list[dict[str, Any]]
    rendered_result: str
    latency_s: float
    used: bool
    error: str | None = None
    het: dict[str, Any] | None = None
    het_used: bool = False
    het_error: str | None = None


def run_speculative_retrieval(
    *,
    runtime: ToolRuntime,
    question: str,
    topk: int = 8,
    het_retriever: Any = None,
    het_topk: int = 8,
    before_trajectory_order: int | None = None,
) -> SpeculativeRetrieval:
    """Run controller-owned raw/HET retrieval as one ephemeral batch.

    Failure is deliberately non-fatal: callers can fall back to the ordinary
    search phase without spending a retrieval iteration or a tool retry.
    """

    started = time.time()
    arguments = {"query": str(question or "").strip()}
    calls = [("search", arguments)]
    payload = runtime.execute_controller_search(
        query=arguments["query"],
        topk=max(1, int(topk)),
    )
    het_result = None
    het_payload: dict[str, Any] | None = None
    het_rendered = ""
    het_error: str | None = None
    if het_retriever is not None:
        try:
            het_result = het_retriever.retrieve(
                arguments["query"],
                topk=max(0, int(het_topk)),
                before_trajectory_order=before_trajectory_order,
            )
            het_payload = het_result.to_dict()
            het_rendered = het_result.render()
        except Exception as exc:
            het_error = f"{type(exc).__name__}: {exc}"
    payloads = [payload]
    latency_s = time.time() - started
    het_used = bool(het_result is not None and het_result.used)
    if not payload.get("ok") and not het_used:
        errors = [str(payload.get("error") or "raw speculative retrieval failed")]
        if het_error:
            errors.append(f"HET: {het_error}")
        return SpeculativeRetrieval(
            calls=calls,
            payloads=payloads,
            rendered_result="",
            latency_s=latency_s,
            used=False,
            error=" | ".join(errors),
            het=het_payload,
            het_used=False,
            het_error=het_error,
        )
    raw = render_tool_body(payload) if payload.get("ok") else "(raw search failed)"
    if payload.get("truncated"):
        raw += "\n(truncated)"
    rendered = "\n\n".join(part for part in (het_rendered, f"## Raw records\n{raw}") if part)
    return SpeculativeRetrieval(
        calls=calls,
        payloads=payloads,
        rendered_result=rendered,
        latency_s=latency_s,
        used=True,
        het=het_payload,
        het_used=het_used,
        het_error=het_error,
    )


__all__ = ["SpeculativeRetrieval", "run_speculative_retrieval"]
