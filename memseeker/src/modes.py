"""Method selection shared by the indexer, runner and general suite."""

from __future__ import annotations

from .turns import DIALOGUE

MEMORY = "memory-mode"
KNOWLEDGE = "knowledge-mode"
MEMORY_BENCHMARKS = DIALOGUE | {"ama"}
RETRIEVAL_POLICY = "claims-first-raw-blocks-v3"


def benchmark_mode(name: str | None) -> str:
    return MEMORY if name in MEMORY_BENCHMARKS else KNOWLEDGE


def het_mode(mode: str) -> str:
    if mode not in (MEMORY, KNOWLEDGE):
        raise ValueError(f"unknown method mode: {mode}")
    return "temporal" if mode == MEMORY else "static"
