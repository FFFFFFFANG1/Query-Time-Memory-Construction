"""Explicit, metered same-model routing after a provider content-filter response."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from ..env import load_env_file
from openai import OpenAI

from memseeker.src.api_gate import api_request_gate


@lru_cache(maxsize=4)
def _client(base_url, credentials_file, key_name):
    key = load_env_file(Path(credentials_file)).get(key_name)
    if not key:
        raise RuntimeError("Configured fallback API credential is missing")
    return OpenAI(base_url=base_url, api_key=key, timeout=300, max_retries=2)


def filtered(response):
    return any(
        getattr(c, "finish_reason", None) == "content_filter"
        for c in getattr(response, "choices", [])
    )


def complete(response, request, *, meter, gate, primary_base, context=None):
    """Primary response is already metered; only explicit filter responses route."""
    config_path = os.environ.get("REVISIT_PROVIDER_FALLBACK")
    if not config_path or not filtered(response):
        return response
    config = json.loads(Path(config_path).read_text())
    if request.get("model") != config["primary_model"] or str(primary_base).rstrip(
        "/"
    ) != config["primary_base"].rstrip("/"):
        return response
    client = _client(
        config["base_url"], config["credentials_file"], config["api_key_name"]
    )
    forwarded = {**request, "model": config["model"]}
    # Preserve an explicitly disabled native thinking setting across providers.
    extra = dict(forwarded.get("extra_body") or {})
    if (extra.get("thinking") or {}).get("type") == "disabled":
        extra.pop("thinking")
        extra["reasoning"] = {"enabled": False}
        forwarded["extra_body"] = extra
    record = {
        "time": time.time(),
        "context": context or {},
        "request_sha256": hashlib.sha256(
            json.dumps(request, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "primary_host": urlparse(str(primary_base)).hostname,
        "primary_model": request["model"],
        "primary_finish_reason": "content_filter",
        "fallback_host": urlparse(config["base_url"]).hostname,
        "fallback_model": config["model"],
    }
    try:
        # Use the primary account's gate key so both routes share the total cap.
        with gate, api_request_gate(str(primary_base)):
            answer = client.chat.completions.create(**forwarded)
        usage = getattr(answer, "usage", None)
        if usage is None:
            meter.record_untracked_llm_call()
        else:
            meter.record_llm(usage)
        record.update(
            finish_reason=answer.choices[0].finish_reason,
            usage=usage.model_dump() if usage else {},
            response=answer.model_dump(),
        )
        return answer
    except Exception as error:
        record.update(
            error_type=type(error).__name__,
            status_code=getattr(error, "status_code", None),
        )
        raise
    finally:
        directory = Path(config["journal_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "routes.jsonl").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
