"""Durable pre-built memory caches with cold-population cost retained on reuse."""
from __future__ import annotations
import hashlib
import json
import os
import time
import fcntl
from pathlib import Path
from typing import Any


def validated_response(generate, validate, *, attempts=3):
    """Retry malformed model output; API errors and exhausted failures propagate."""
    for attempt in range(attempts):
        response = generate()
        try:
            validate(response)
            return response
        except (ValueError, TypeError):
            if attempt + 1 == attempts:
                raise
            print(f"[extraction-format] retry {attempt + 1}/{attempts - 1}", flush=True)


def record_failure(storage, slot, error, latency_s):
    """Keep failed-attempt cost outside corpus directories rebuilt on resume."""
    from .service import safe_name

    root = Path(storage) / "_population_failures"
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "episode_id": slot.episode_id,
        "time": time.time(),
        "error": f"{type(error).__name__}: {error}",
        "latency_s": latency_s,
        "usage": {**slot.meter.llm_usage(), **slot.meter.embedding_usage()},
    }
    with (root / f"{safe_name(slot.episode_id)}.jsonl").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def fingerprint(
    memories: list[dict[str, Any]], config: Any, parameters: dict[str, Any]
) -> str:
    contract = {
        "memories": memories,
        "parameters": parameters,
        "llm": config.llm_model,
        "llm_base": config.llm_base_url,
        "embedding": config.embedding_model,
        "embedding_dims": config.embedding_dims,
        "max_output_tokens": config.max_output_tokens,
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load(root: Path, digest: str, meter: Any) -> dict[str, Any] | None:
    path = root / "population-cache.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    if value["fingerprint"] != digest:
        return None
    # Cost accounting reports the original complete population, even when the
    # actual restart only loads files. Cache savings are explicitly separate.
    for key, count in value["usage"].items():
        setattr(meter, key, int(count))
    return {
        **value["detail"],
        "population_cache_reused": True,
        "cold_population_latency_s": value["latency_s"],
        "actual_population_llm_calls": 0,
    }


def save(
    root: Path, digest: str, meter: Any, detail: dict[str, Any], latency_s: float
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    value = {
        "fingerprint": digest,
        "usage": {**meter.llm_usage(), **meter.embedding_usage()},
        "detail": detail,
        "latency_s": latency_s,
    }
    target = root / "population-cache.json"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    return {
        **detail,
        "population_cache_reused": False,
        "cold_population_latency_s": latency_s,
        "actual_population_llm_calls": meter.n_llm_calls,
    }
