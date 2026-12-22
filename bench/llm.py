from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from .env import BENCH_ENV, ChatEndpoint, require_agent_endpoint, require_judge_endpoint


def _is_rate_limit_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status == 429 or getattr(response, "status_code", None) == 429:
        return True
    blob = f"{type(exc).__name__} {exc}".lower()
    return any(
        marker in blob
        for marker in (
            "ratelimit",
            "rate_limit",
            "rate limit",
            "too many requests",
            "accountratelimitexceeded",
            "429",
        )
    )


@dataclass
class ChatModel:
    model: str
    api_key: str
    base_url: str = ""
    timeout: float = 180.0
    limiter: Any = None
    disable_thinking: bool = False
    reasoning_effort: str | None = None
    max_rate_limit_retries: int = 7
    api_gate_dir: str | None = None
    last_latency_s: float = field(default=0.0, init=False, repr=False)
    last_usage: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _client: OpenAI | None = field(default=None, init=False, repr=False)
    _init_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @classmethod
    def from_endpoint(cls, endpoint: ChatEndpoint) -> "ChatModel":
        return cls(
            model=endpoint.model,
            api_key=endpoint.api_key,
            base_url=endpoint.base_url,
        )

    @classmethod
    def from_env(cls, prefix: str) -> "ChatModel":
        model = os.environ.get(f"{prefix}_MODEL", "")
        api_key = os.environ.get(f"{prefix}_API_KEY", "")
        base_url = os.environ.get(f"{prefix}_API_BASE", "")
        if not model:
            raise RuntimeError(f"{prefix}_MODEL is required")
        if not api_key:
            raise RuntimeError(f"{prefix}_API_KEY is required")
        return cls(model=model, api_key=api_key, base_url=base_url)

    @classmethod
    def from_judge_env(cls, path: Path = BENCH_ENV) -> "ChatModel":
        """Load the suite-wide judge only from bench/.env."""

        model = cls.from_endpoint(require_judge_endpoint(path))
        model.disable_thinking = True
        return model

    @classmethod
    def from_agent_env(cls, path: Path = BENCH_ENV) -> "ChatModel":
        """Load the suite-wide MemSeeker / answer model only from bench/.env."""

        return cls.from_endpoint(require_agent_endpoint(path))

    def clone(self) -> "ChatModel":
        return ChatModel(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            limiter=self.limiter,
            disable_thinking=self.disable_thinking,
            reasoning_effort=self.reasoning_effort,
            max_rate_limit_retries=self.max_rate_limit_retries,
            api_gate_dir=self.api_gate_dir,
        )

    def complete(
        self,
        *,
        prompt: str,
        system: str = "",
        max_tokens: int = 2048,
        reasoning_effort: str | None = None,
    ) -> str:
        if self.limiter is None:
            return self._complete(
                prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        with self.limiter:
            return self._complete(
                prompt=prompt,
                system=system,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )

    def _complete(
        self,
        *,
        prompt: str,
        system: str,
        max_tokens: int,
        reasoning_effort: str | None,
    ) -> str:
        if self._client is None:
            with self._init_lock:
                if self._client is None:
                    self._client = OpenAI(
                        api_key=self.api_key,
                        base_url=self.base_url or None,
                        timeout=self.timeout,
                    )
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        reasoning_effort = reasoning_effort or self.reasoning_effort
        if reasoning_effort is not None:
            request["reasoning_effort"] = reasoning_effort
        else:
            request["temperature"] = 0.0
            request["max_tokens"] = max_tokens
            if self.disable_thinking:
                request["extra_body"] = {"thinking": {"type": "disabled"}}
        started = time.perf_counter()
        rate_limit_attempt = 0
        while True:
            try:
                from memseeker.src.api_gate import api_request_gate
                with api_request_gate(self.base_url, self.api_gate_dir):
                    response = self._client.chat.completions.create(**request)
                break
            except Exception as exc:
                if (
                    not _is_rate_limit_error(exc)
                    or rate_limit_attempt >= self.max_rate_limit_retries
                ):
                    raise
                delay_s = min(60.0, 2.0**rate_limit_attempt)
                rate_limit_attempt += 1
                time.sleep(delay_s + random.uniform(0.0, 1.0))
        self.last_latency_s = time.perf_counter() - started
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_tokens", prompt_tokens + completion_tokens)
            or prompt_tokens + completion_tokens
        )
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "reasoning_tokens": reasoning_tokens,
        }
        message = response.choices[0].message
        content = str(message.content or "").strip()
        reasoning = str(getattr(message, "reasoning_content", None) or "").strip()
        if self.disable_thinking or reasoning_effort:
            return content
        if content and reasoning and content != reasoning:
            return f"{reasoning}\n{content}"
        return content or reasoning
