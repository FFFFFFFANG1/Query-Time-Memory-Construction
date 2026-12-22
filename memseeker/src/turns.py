"""Preserve real utterance boundaries when indexing dialogue corpora."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

DIALOGUE = frozenset({"locomo", "locomo-refined", "longmemeval", "beam", "memora"})
_TURN = re.compile(r"s([1-9]\d*):m([1-9]\d*)")


def turn_position(value: object) -> tuple[int, int] | None:
    match = _TURN.fullmatch(str(value))
    return (int(match[1]), int(match[2])) if match else None


def _message_bodies(doc: dict[str, Any]) -> list[str] | None:
    """Never infer turns from newlines, which also occur inside one message."""
    if "messages" in doc:
        from bench.prepare import _text_messages

        return [_text_messages([message]) for message in doc["messages"]]
    metadata = doc.get("metadata") or {}
    refs = metadata.get("source_refs") or []
    ends = metadata.get("message_ends")
    # HotpotQA also numbers sentence references with message_index.
    if ends is None and not ("session_index" in metadata and refs and "message_index" in refs[0]):
        return None
    date = doc.get("created_at")
    body = doc["contents"]
    if date:
        body = body.removeprefix(f"created_at: {date}\n")
    if ends is None:
        parts = [body[ref["char_start"] : ref["char_end"]] for ref in refs]
    else:
        parts = []
        start = 0
        for end in ends:
            if not start <= end <= len(body):
                raise ValueError(f"invalid message offset: {doc.get('id')}")
            parts.append(body[start:end])
            start = end + 1
    if "\n".join(parts) != body:
        raise ValueError(f"message boundaries do not match the source: {doc.get('id')}")
    return parts


def turn_documents(
    docs: list[dict[str, Any]], *, require_turns: bool = False
) -> list[dict[str, Any]]:
    """Return one parent per message. Keep ordinary records and pre-split turns intact."""
    result = []
    for session, doc in enumerate(docs, 1):
        parts = _message_bodies(doc)
        if parts is None:
            if require_turns and not turn_position(doc.get("id")):
                raise ValueError(
                    f"missing message boundaries for {doc.get('id')}; rebuild the dialogue data"
                )
            result.append(doc)
            continue
        date = doc.get("created_at") or ""
        for number, body in enumerate(parts, 1):
            message = doc["messages"][number - 1] if "messages" in doc else {}
            when = (message.get("created_at") if isinstance(message, dict) else None) or date
            prefix = f"created_at: {when}\n" if when else ""
            result.append(
                {
                    "id": f"s{session}:m{number}",
                    "contents": prefix + body,
                    "created_at": when,
                    "metadata": {
                        "source_record": doc.get("id", str(session)),
                        "session_ordinal": session,
                        "message_ordinal": number,
                    },
                }
            )
    return result


def restore_message_offsets(name: str, episodes: list[dict[str, Any]], raw: Path) -> None:
    """Restore message offsets and BEAM batch dates in older prepared datasets."""
    if name not in ("memora", "beam"):
        return
    incomplete = {
        e["episode_id"]: e
        for e in episodes
        if any(
            not turn_position(m["id"]) and (
                "message_ends" not in (m.get("metadata") or {})
                or (name == "beam" and not m.get("created_at")
                    and "time_anchor" not in (m.get("metadata") or {}))
            )
            for m in e["memories"]
        )
    }
    if not incomplete:
        return
    from bench.prepare import prepare_beam, prepare_memora

    source = raw / ("beam/beam.json" if name == "beam" else "memora")
    if not source.exists():
        raise FileNotFoundError(
            f"legacy {name} data lacks offsets or dates; restore {source} or run bench.prepare again"
        )
    fresh = (prepare_beam if name == "beam" else prepare_memora)(source)
    for episode in fresh["episodes"]:
        previous = incomplete.pop(episode["episode_id"], None)
        if previous is None:
            continue
        for old, new in zip(previous["memories"], episode["memories"], strict=True):
            if old["id"] != new["id"] or old["text"] != new["text"]:
                raise ValueError(f"raw data disagrees with normalized {name} memory {old['id']}")
            metadata = old.setdefault("metadata", {})
            metadata["message_ends"] = new["metadata"]["message_ends"]
            if name == "beam":
                metadata["time_anchor"] = new["metadata"]["time_anchor"]
                if new["created_at"]:
                    old["created_at"] = new["created_at"]
    if incomplete:
        raise ValueError(f"missing raw {name} episode: {next(iter(incomplete))}")
