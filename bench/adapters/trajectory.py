"""Small, concurrency-safe-by-construction action logs for agent adapters.

Each search request owns one file under its episode directory, so different
episodes never append to the same file.  The file deliberately contains only
observable actions and tool/retrieval results; model reasoning is not logged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ActionLog:
    def __init__(self, episode_root: Path, *, agent: str, query: str):
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:20]
        directory = episode_root / "trajectories"
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"{digest}.actions.jsonl"
        self._stream = self.path.open("w", encoding="utf-8")
        self.record({"event": "trajectory_start", "agent": agent, "query": query})

    def record(self, event: dict[str, Any]) -> None:
        self._stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        self._stream.flush()

    def close(self) -> None:
        if not self._stream.closed:
            self._stream.close()

