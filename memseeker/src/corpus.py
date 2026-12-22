"""Read MemSeeker's line-addressable corpus format."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .modes import KNOWLEDGE, MEMORY
from .turns import turn_documents, turn_position


def render_raw(text: str, role: str = "") -> str:
    """Delimit one cited excerpt without changing the underlying record."""
    label = f"[{role}] " if role else ""
    # Escape markup, retaining ordinary Markdown blockquotes and arrows.
    body = text.replace("&", "&amp;").replace("<", "&lt;").replace("]]>", "]]&gt;")
    return f"<raw>\n{label}{body}\n</raw>"


def prepare_parents(
    docs: list[dict[str, Any]], mode: str | None, *, require_turns: bool = False,
) -> list[dict[str, Any]]:
    """Keep knowledge records intact. A flat memory stream is one session."""
    if mode == KNOWLEDGE:
        if any("messages" in d or turn_position(d.get("id")) for d in docs):
            raise ValueError("use memory-mode for dialogue, or supply plain knowledge documents")
        return docs
    parents = turn_documents(docs, require_turns=require_turns)
    if mode == MEMORY and any(not turn_position(d.get("id")) for d in parents):
        if any(turn_position(d.get("id")) for d in parents):
            raise ValueError("use either sessions or a flat stream of memory records")
        # AMA steps and custom one-record-per-turn streams have no session wrapper.
        return [
            {
                **doc,
                "id": f"s1:m{i}",
                "metadata": {
                    **(doc.get("metadata") or {}),
                    "source_record": doc.get("id"),
                    "session_ordinal": 1,
                    "message_ordinal": i,
                },
            }
            for i, doc in enumerate(parents, 1)
        ]
    return parents


def load_corpus_docs(corpus_dir: Path, *, mode: str | None = None) -> list[dict[str, Any]]:
    path = Path(corpus_dir) / "corpus.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    with path.open(encoding="utf-8") as stream:
        return prepare_parents([json.loads(line) for line in stream if line.strip()], mode)


def write_retrieval_corpus_view(
    corpus_dir: Path,
    docs: list[dict[str, Any]],
) -> None:
    """Materialize the sole agent-visible, line-addressable corpus view.

    Each physical line carries its literal stable citation followed by one
    flattened child chunk.  Structured chunk metadata remains internal to the
    persistent index and is deliberately not exposed in the Bash sandbox.
    """

    target = Path(corpus_dir)
    target.mkdir(parents=True, exist_ok=True)
    # v3 exposes one canonical text ABI. Remove the retired duplicate view when
    # rewriting an existing test or development directory in place.
    (target / "corpus.jsonl").unlink(missing_ok=True)
    lines: list[str] = []
    for index, doc in enumerate(docs, start=1):
        raw_ref = str(doc.get("ref") or doc.get("id") or index).strip().strip("[]")
        ref = raw_ref if raw_ref[:1].casefold() == "r" else f"R{raw_ref}"
        contents = (
            str(doc.get("contents") or "")
            .replace("\r", " ")
            .replace("\n", " ")
        )
        lines.append(f"[{ref}] {contents}")
    (target / "corpus.txt").write_text(
        "\n".join(lines) + ("\n" if lines else ""),
        encoding="utf-8",
    )


__all__ = ["load_corpus_docs", "write_retrieval_corpus_view"]
