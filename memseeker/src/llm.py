"""Primary → backup LLM failover on rate limits (reads backup_* from .env)."""
from __future__ import annotations

import random
import threading
import time
from typing import Any, Optional

from openai import OpenAI
from .api_gate import api_request_gate


def is_rate_limit_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status == 429:
        return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 429:
        return True
    needles = (
        "ratelimit",
        "rate_limit",
        "rate limit",
        "too many requests",
        "accountratelimitexceeded",
        "quota",
        "429",
        "resource exhausted",
    )
    blob = f"{name} {msg}"
    return any(n in blob for n in needles)


def backup_from_dotenv(
    dotenv: dict[str, str]
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    model = (
        dotenv.get("backup_llm")
        or dotenv.get("BACKUP_LLM")
        or dotenv.get("BACKUP_MODEL")
    )
    base = (
        dotenv.get("backup_base")
        or dotenv.get("BACKUP_BASE")
        or dotenv.get("BACKUP_BASE_URL")
    )
    key = (
        dotenv.get("backup_key")
        or dotenv.get("BACKUP_KEY")
        or dotenv.get("BACKUP_API_KEY")
    )
    if model and base and key:
        return model.strip(), base.strip(), key.strip()
    return None, None, None


class FailoverChat:
    """Thread-safe OpenAI chat wrapper that flips to backup once on 429."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        backup_model: Optional[str] = None,
        backup_base_url: Optional[str] = None,
        backup_api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        api_gate_dir: Optional[str] = None,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.backup_model = backup_model
        self.backup_base_url = backup_base_url
        self.backup_api_key = backup_api_key
        self.timeout = timeout
        self.api_gate_dir = api_gate_dir
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout,)
        self.stream_response = False
        self.using_backup = False
        self._lock = threading.Lock()

    def _try_switch(self, exc: BaseException) -> bool:
        if not is_rate_limit_error(exc):
            return False
        if not (self.backup_model and self.backup_base_url and self.backup_api_key):
            return False
        with self._lock:
            if self.using_backup:
                return False
            self.client = OpenAI(
                api_key=self.backup_api_key,
                base_url=self.backup_base_url,
                timeout=self.timeout,
            )
            self.model = self.backup_model
            self.base_url = self.backup_base_url
            self.api_key = self.backup_api_key
            self.using_backup = True
            print(
                f"[failover] rate-limit → backup model={self.model} base_url={self.base_url}",
                flush=True,
            )
            return True

    def chat_completions_create(self, **kwargs: Any) -> Any:
        kwargs = dict(kwargs)
        kwargs.setdefault("model", self.model)
        # The Ark endpoints enforce a burst-sensitive account-level limit.
        # The OpenAI client's short built-in retry window is not sufficient for
        # a benchmark batch, so keep transient 429s inside the same measured
        # request instead of turning them into missing predictions.
        rate_limit_attempt = 0
        while True:
            try:
                with api_request_gate(self.base_url, self.api_gate_dir):
                    if self.stream_response:
                        # Read incremental events so a long generation does not
                        # hit the idle read timeout. Never expose partial tools.
                        with self.client.chat.completions.stream(
                            **kwargs, stream_options={"include_usage": True}
                        ) as stream:
                            result = stream.get_final_completion()
                        if not result.choices or not result.choices[0].finish_reason:
                            raise RuntimeError("incomplete streamed response")
                        return result
                    return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                if self._try_switch(exc):
                    kwargs["model"] = self.model
                    rate_limit_attempt = 0
                    continue
                if not is_rate_limit_error(exc):
                    raise
                # Ark's rolling usage cap reports a future reset time. This is
                # infrastructure backpressure, not a failed benchmark answer;
                # wait in short, observable intervals until the window opens.
                if "accountquotaexceeded" in str(exc).lower():
                    print(
                        "[llm-backpressure] account quota window exhausted; retrying in 60s",
                        flush=True,
                    )
                    time.sleep(60.0 + random.uniform(0.0, 1.0))
                    continue
                if rate_limit_attempt >= 7:
                    raise
                delay_s = min(60.0, 2.0 ** rate_limit_attempt) + random.uniform(
                    0.0, 1.0
                )
                rate_limit_attempt += 1
                print(
                    f"[llm-backpressure] rate limit; retry {rate_limit_attempt}/7 in {delay_s:.1f}s",
                    flush=True,
                )
                time.sleep(delay_s)
