"""Context assembly for the v2 phase-isolated agent."""
from __future__ import annotations

from typing import Any

from .memory import L0Memory, L1CitationFIFO, L2History
from .prompt_block import (
    build_phase_system_prompt,
    build_search_user_prompt,
    build_summary_user_prompt,
)


def build_search_messages(
    *,
    question: str,
    system_prompt: str = "",
    l0: L0Memory,
    l1: L1CitationFIFO,
    l2: L2History,
    iteration: int,
    max_iterations: int,
    max_parallel_retrievals: int,
    max_item_chars: int = 500,
    error_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Search sees question + L0 + bounded L1 + compact L2, never raw results."""

    phase_system_prompt = build_phase_system_prompt(
        phase="search",
        iteration=iteration,
        max_iterations=max_iterations,
        l1_capacity=l1.capacity,
        history_request_tokens=l2.request_max_tokens,
        max_parallel_retrievals=max_parallel_retrievals,
        max_item_chars=max_item_chars,
    )
    if system_prompt.strip():
        phase_system_prompt += (
            "\n\n# Upstream task system prompt\n" + system_prompt.strip()
        )
    return [
        {
            "role": "system",
            "content": phase_system_prompt,
        },
        {
            "role": "user",
            "content": build_search_user_prompt(
                question=question,
                l0=l0.render(),
                l1=l1.render(),
                l2=l2.render(),
                l1_capacity=l1.capacity,
                error_feedback=error_feedback,
            ),
        },
    ]


def build_summary_messages(
    *,
    question: str,
    system_prompt: str = "",
    l0: L0Memory,
    l1: L1CitationFIFO,
    retrieval_result: str,
    initial_retrieval: bool = False,
    answer_only: bool = False,
    iteration: int,
    max_iterations: int,
    max_parallel_retrievals: int,
    max_item_chars: int = 500,
    error_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Summary sees the current evidence batch, never L2 or earlier results."""

    phase_system_prompt = build_phase_system_prompt(
        phase="summary",
        het_mode=l0.het_mode,
        answer_only=answer_only,
        iteration=iteration,
        max_iterations=max_iterations,
        l1_capacity=l1.capacity,
        max_parallel_retrievals=max_parallel_retrievals,
        max_item_chars=max_item_chars,
    )
    if system_prompt.strip():
        phase_system_prompt += (
            "\n\n# Upstream task system prompt\n" + system_prompt.strip()
        )
    return [
        {
            "role": "system",
            "content": phase_system_prompt,
        },
        {
            "role": "user",
            "content": build_summary_user_prompt(
                question=question,
                l0=l0.render(),
                l1=l1.render(),
                search_result=retrieval_result,
                initial_retrieval=initial_retrieval,
                iteration=iteration,
                l1_capacity=l1.capacity,
                error_feedback=error_feedback,
            ),
        },
    ]


def serialized_message_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(str(message.get("content") or "")) for message in messages)


__all__ = [
    "build_search_messages",
    "build_summary_messages",
    "serialized_message_chars",
]
