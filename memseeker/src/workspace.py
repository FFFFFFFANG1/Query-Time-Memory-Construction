"""Repository-level persistent workspace paths for MemSeeker."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_workspace_dir() -> Path:
    """Return the default shared workspace under the MemSeeker repository."""

    return repository_root() / "cache"


def resolve_workspace_dir(value: str | Path | None = None) -> Path:
    return Path(value).expanduser().resolve() if value else default_workspace_dir()


def corpus_workspace_dir(
    workspace_dir: str | Path,
    corpus_dir: str | Path,
) -> Path:
    """Return a stable, collision-resistant cache namespace for one corpus path."""

    source = (Path(corpus_dir).expanduser().resolve() / "corpus.jsonl").resolve()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", source.parent.name).strip("._-")
    slug = slug or "corpus"
    path_hash = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]
    return resolve_workspace_dir(workspace_dir) / "corpora" / f"{slug}-{path_hash}"


def initialize_corpus_workspace(
    workspace_dir: str | Path,
    corpus_dir: str | Path,
) -> Path:
    """Create/update the human-readable source manifest for one corpus cache."""

    source = (Path(corpus_dir).expanduser().resolve() / "corpus.jsonl").resolve()
    if not source.is_file():
        raise FileNotFoundError(f"missing {source}")
    target = corpus_workspace_dir(workspace_dir, corpus_dir)
    target.mkdir(parents=True, exist_ok=True)
    stat = source.stat()
    payload = {
        "source": str(source),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    manifest = target / "source.json"
    try:
        if json.loads(manifest.read_text(encoding="utf-8")) == payload:
            return target
    except (OSError, ValueError, TypeError):
        pass
    temporary = target / f".source.{os.getpid()}.{threading.get_ident()}.tmp"
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, manifest)
    return target


__all__ = [
    "corpus_workspace_dir",
    "default_workspace_dir",
    "initialize_corpus_workspace",
    "repository_root",
    "resolve_workspace_dir",
]
