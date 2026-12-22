from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _as_float(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class LlmUsage:
    """One LLM-cost bundle: ingest, search, answer, or a sum of those stages."""

    n_llm_calls: float = 0.0
    prompt_tokens: float = 0.0
    completion_tokens: float = 0.0
    total_tokens: float = 0.0
    latency_s: float = 0.0

    def __add__(self, other: "LlmUsage") -> "LlmUsage":
        return LlmUsage(
            n_llm_calls=self.n_llm_calls + other.n_llm_calls,
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            latency_s=self.latency_s + other.latency_s,
        )

    def share(self, parts: int) -> "LlmUsage":
        denom = max(1, int(parts))
        return LlmUsage(
            n_llm_calls=self.n_llm_calls / denom,
            prompt_tokens=self.prompt_tokens / denom,
            completion_tokens=self.completion_tokens / denom,
            total_tokens=self.total_tokens / denom,
            latency_s=self.latency_s / denom,
        )

    def as_fields(self, prefix: str) -> dict[str, float]:
        return {
            f"{prefix}_llm_calls": self.n_llm_calls,
            f"{prefix}_prompt_tokens": self.prompt_tokens,
            f"{prefix}_completion_tokens": self.completion_tokens,
            f"{prefix}_total_tokens": self.total_tokens,
            f"{prefix}_time_s": self.latency_s,
        }

    @classmethod
    def from_fields(cls, row: dict[str, Any], prefix: str) -> "LlmUsage":
        keys = (
            f"{prefix}_llm_calls",
            f"{prefix}_prompt_tokens",
            f"{prefix}_completion_tokens",
            f"{prefix}_total_tokens",
            f"{prefix}_time_s",
        )
        if not any(key in row and row[key] is not None and row[key] != "" for key in keys):
            return cls()
        prompt = _as_float(row.get(f"{prefix}_prompt_tokens"))
        completion = _as_float(row.get(f"{prefix}_completion_tokens"))
        total = _as_float(row.get(f"{prefix}_total_tokens"))
        if total == 0.0 and (prompt or completion):
            total = prompt + completion
        return cls(
            n_llm_calls=_as_float(row.get(f"{prefix}_llm_calls")),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            latency_s=_as_float(row.get(f"{prefix}_time_s")),
        )

    @classmethod
    def from_chat(
        cls,
        usage: dict[str, Any] | None,
        *,
        latency_s: float = 0.0,
        n_llm_calls: float = 1.0,
    ) -> "LlmUsage":
        blob = usage or {}
        prompt = _as_float(blob.get("prompt_tokens"))
        completion = _as_float(blob.get("completion_tokens"))
        total = _as_float(blob.get("total_tokens"))
        if total == 0.0:
            total = prompt + completion
        return cls(
            n_llm_calls=float(n_llm_calls),
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            latency_s=float(latency_s or 0.0),
        )


def parse_usage(payload: Any) -> LlmUsage:
    """Read optional usage from an /add or /search JSON body."""

    if not isinstance(payload, dict):
        return LlmUsage()
    blob = payload.get("usage")
    if blob is None:
        blob = payload.get("llm_usage")
    if blob is None:
        blob = payload.get("cost")
    if not isinstance(blob, dict):
        if any(
            key in payload
            for key in (
                "n_llm_calls",
                "llm_calls",
                "prompt_tokens",
                "input_tokens",
                "total_tokens",
            )
        ):
            blob = payload
        else:
            return LlmUsage()
    prompt = _as_float(blob.get("prompt_tokens", blob.get("input_tokens")))
    completion = _as_float(blob.get("completion_tokens", blob.get("output_tokens")))
    total = _as_float(blob.get("total_tokens"))
    if total == 0.0:
        total = prompt + completion
    calls = blob.get("n_llm_calls", blob.get("llm_calls", blob.get("calls")))
    if calls is None:
        calls = 1.0 if (prompt or completion or total) else 0.0
    return LlmUsage(
        n_llm_calls=_as_float(calls),
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        latency_s=_as_float(blob.get("latency_s", blob.get("time_s"))),
    )


def has_stage(row: dict[str, Any], prefix: str) -> bool:
    return any(
        key in row and row[key] is not None and row[key] != ""
        for key in (
            f"{prefix}_llm_calls",
            f"{prefix}_prompt_tokens",
            f"{prefix}_total_tokens",
        )
    )
