from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .usage import LlmUsage, parse_usage

INGEST_DETAIL_KEYS = (
    "n_windows_failed",
    "extraction_failed",
    "extraction_failures",
    "n_dialogues",
    "n_entries",
    "n_add_calls",
    "n_facts",
    "n_pages",
    "reused",
    "population_cache_reused",
    "cold_population_latency_s",
    "actual_population_llm_calls",
)


def _ingest_detail(payload: dict[str, Any]) -> dict[str, Any]:
    detail = {key: payload[key] for key in INGEST_DETAIL_KEYS if key in payload}
    if isinstance(payload.get("embedding_usage"), dict):
        detail["embedding_usage"] = dict(payload["embedding_usage"])
    return detail


PROGRESS_KEYS = ("stage", "done", "total", "unit")
SEARCH_DETAIL_KEYS = (
    "budget_used",
    "n_loops",
    "participant_finish_reason",
    "trajectory_path",
)


def parse_progress_response(payload: Any) -> dict[str, dict[str, Any]]:
    """Read `/progress` into `{episode_id: {stage, done, total, unit}}`.

    The endpoint is advisory, so anything unparseable is reported as "nothing
    known" rather than failing a run over a display detail.
    """

    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if isinstance(episodes, dict):
        items = episodes.items()
    elif isinstance(episodes, list):
        items = [
            (value.get("episode_id"), value)
            for value in episodes
            if isinstance(value, dict)
        ]
    else:
        return {}
    found: dict[str, dict[str, Any]] = {}
    for episode_id, state in items:
        if not episode_id or not isinstance(state, dict):
            continue
        found[str(episode_id)] = {
            key: state[key] for key in PROGRESS_KEYS if key in state
        }
    return found


class MemorySystem(Protocol):
    """The AML-style participant boundary used by the runner."""

    def add(
        self, *, episode_id: str, memories: list[dict[str, Any]], metadata: dict[str, Any]
    ) -> tuple[LlmUsage, dict[str, Any]]: ...

    def search(
        self, *, episode_id: str, query: str, top_k: int
    ) -> tuple[list[dict[str, Any]], LlmUsage] | tuple[
        list[dict[str, Any]], LlmUsage, str | None
    ] | tuple[
        list[dict[str, Any]], LlmUsage, str | None, dict[str, Any]
    ]: ...

    def progress(self) -> dict[str, dict[str, Any]]: ...


def _as_memories(values: Any) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        raise TypeError("/search must return a list or {memories|results: [...]} object")
    result = []
    for index, value in enumerate(values):
        if isinstance(value, str):
            result.append({"id": str(index), "text": value})
        elif isinstance(value, dict):
            text = value.get("text", value.get("memory", value.get("content", "")))
            result.append({**value, "text": str(text)})
        else:
            raise TypeError(f"/search result {index} is not a string/object")
    return result


def _search_answer(payload: dict[str, Any]) -> str | None:
    for key in ("answer", "prediction"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def parse_search_response(
    payload: Any,
) -> tuple[list[dict[str, Any]], LlmUsage, str | None, dict[str, Any]]:
    if isinstance(payload, list):
        return _as_memories(payload), LlmUsage(), None, {}
    if not isinstance(payload, dict):
        raise TypeError("/search must return a list or JSON object")
    values = payload.get("memories", payload.get("results", []))
    detail = {key: payload[key] for key in SEARCH_DETAIL_KEYS if key in payload}
    if isinstance(payload.get("embedding_usage"), dict):
        detail["embedding_usage"] = dict(payload["embedding_usage"])
    return _as_memories(values), parse_usage(payload), _search_answer(payload), detail


def unpack_search_result(
    result: Any,
) -> tuple[list[dict[str, Any]], LlmUsage, str | None, dict[str, Any]]:
    """Accept retrieval, agent, and agent-with-telemetry contracts."""

    if not isinstance(result, tuple):
        raise TypeError("search must return a tuple")
    if len(result) == 4:
        memories, usage, answer, detail = result
        return memories, usage, answer, dict(detail or {})
    if len(result) == 3:
        memories, usage, answer = result
        return memories, usage, answer, {}
    if len(result) == 2:
        memories, usage = result
        return memories, usage, None, {}
    raise TypeError(f"search returned {len(result)} values; expected 2, 3, or 4")


@dataclass
class HttpMemorySystem:
    base_url: str
    api_key: str = ""
    timeout: float = 180.0
    progress_timeout: float = 5.0

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def progress(self) -> dict[str, dict[str, Any]]:
        """What each live episode is doing inside the participant, if it says.

        Polled purely to render progress, on its own short timeout, and while a
        long `/add` occupies another connection -- so every failure mode here,
        including an endpoint that does not exist, has to be silent.
        """

        try:
            response = httpx.get(
                self.base_url.rstrip("/") + "/progress",
                headers=self.headers,
                timeout=self.progress_timeout,
            )
            response.raise_for_status()
            return parse_progress_response(response.json())
        except Exception:
            return {}

    def add(
        self, *, episode_id: str, memories: list[dict[str, Any]], metadata: dict[str, Any]
    ) -> tuple[LlmUsage, dict[str, Any]]:
        payload = {"episode_id": episode_id, "memories": memories, "metadata": metadata}
        response = httpx.post(
            self.base_url.rstrip("/") + "/add",
            headers=self.headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        if not response.content or not response.content.strip():
            return LlmUsage(), {}
        try:
            body = response.json()
        except ValueError:
            return LlmUsage(), {}
        if not isinstance(body, dict):
            return LlmUsage(), {}
        return parse_usage(body), _ingest_detail(body)

    def search(
        self, *, episode_id: str, query: str, top_k: int
    ) -> tuple[list[dict[str, Any]], LlmUsage, str | None, dict[str, Any]]:
        response = httpx.post(
            self.base_url.rstrip("/") + "/search",
            headers=self.headers,
            json={"episode_id": episode_id, "query": query, "top_k": top_k},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return parse_search_response(response.json())
