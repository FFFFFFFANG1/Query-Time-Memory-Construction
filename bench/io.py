from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield value


def recover_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], bool]:
    """Load JSONL and truncate only a malformed final record left by a crash."""

    target = Path(path)
    if not target.exists():
        return [], False
    raw_lines = target.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    offset = 0
    for index, raw in enumerate(raw_lines):
        if not raw.strip():
            offset += len(raw)
            continue
        try:
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            remaining = raw_lines[index + 1 :]
            if any(line.strip() for line in remaining):
                raise ValueError(f"{target}:{index + 1}: malformed JSONL record") from exc
            with target.open("r+b") as stream:
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
            return rows, True
        rows.append(value)
        offset += len(raw)
    if raw_lines and raw_lines[-1].strip() and not raw_lines[-1].endswith((b"\n", b"\r")):
        with target.open("ab") as stream:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        return rows, True
    return rows, False


def write_jsonl_row(stream: Any, row: dict[str, Any]) -> None:
    """Write one durable checkpoint record."""

    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def dump_jsonl(path: str | Path, rows: Iterable[dict[str, Any]], *, append: bool = False) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a" if append else "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_dataset(path: str | Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict) or not isinstance(value.get("episodes"), list):
        raise ValueError(f"{path}: expected a normalized dataset object with episodes")
    return value
