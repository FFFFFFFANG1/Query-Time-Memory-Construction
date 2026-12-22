"""Rule-materialized Hierarchical Evidence Trees grounded in raw records.

The store has only two node kinds (claim and raw record) and two persisted edge
kinds:

* ``claim -> claim`` records an immutable revision lineage;
* ``claim -> record`` records references introduced by that revision.

Every claim version also stores its complete citation snapshot.  Consequently,
removed citations never leak back into a newer version merely because an older
claim remains reachable through the lineage.  A completed trajectory exposes
only its final active claim versions as retrieval documents; ancestors are
provenance and expansion nodes.

New trajectories should give every L0 known item a stable ``[K...]`` identifier.
Historical trajectories do not contain those identifiers, so this module uses a
conservative deterministic reconstruction: exact strings retain identity,
otherwise citation-overlap mutual matches and singleton replacements may form a
revision.  Ambiguous items begin new lineages.  This legacy inference affects
only the shape of the stored hierarchy, not which final claims are retrievable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .memory import citations_in_known


# New stores use the selected method name. The first populated prototype remains
# readable so the retrieval A/B does not need to be rebuilt just for a rename.
GRAPH_FORMAT = "memseeker_hierarchical_evidence_tree"
LEGACY_GRAPH_FORMATS = frozenset({"memseeker_claim_mountains"})
GRAPH_FORMAT_VERSION = 1
CLAIMS_FILENAME = "claims.jsonl"
CLAIM_EDGES_FILENAME = "claim_edges.jsonl"
RECORD_EDGES_FILENAME = "record_edges.jsonl"
MANIFEST_FILENAME = "manifest.json"
CATALOG_FILENAME = "catalog.json"

_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_KNOWN_ID_RE = re.compile(r"^\s*\[(K[A-Za-z0-9._-]+)\]\s*(.*)$", re.S)


def normalize_ref(value: Any) -> str:
    """Return a canonical ``Rn``/``Rn.m`` reference or an empty string."""

    raw = str(value or "").strip().strip("[]()")
    if raw[:1].casefold() == "r":
        raw = raw[1:]
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return ""
    return "R" + ".".join(str(int(part)) for part in raw.split("."))


def _multi_record(refs: Iterable[str]) -> bool:
    # Child chunks of one parent cannot corroborate each other.
    return len({ref.partition(".")[0] for ref in refs}) >= 2


def _clean(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _clean_known(value: Any) -> tuple[str, ...]:
    values = value if isinstance(value, list) else ([] if value is None else [value])
    result: list[str] = []
    for item in values:
        text = _clean(item)
        if text and text not in result:
            result.append(text)
    return tuple(result)


def _digest(kind: str, values: dict[str, Any]) -> str:
    canonical = json.dumps(
        values,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{kind}:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _safe_component(value: str) -> str:
    cleaned = _SAFE_RE.sub("_", str(value)).strip("._")[:48]
    return cleaned or "corpus"


def corpus_graph_dir(root: str | Path, corpus_id: str) -> Path:
    digest = hashlib.sha256(str(corpus_id).encode("utf-8")).hexdigest()[:12]
    return Path(root).expanduser().resolve() / "corpora" / (
        f"{_safe_component(corpus_id)}-{digest}"
    )


@dataclass(frozen=True)
class ClaimNode:
    """One immutable version of one task-local logical known item."""

    claim_id: str
    corpus_id: str
    trajectory_id: str
    trajectory_order: int
    logical_id: str
    version: int
    text: str
    refs: tuple[str, ...]
    introduced_refs: tuple[str, ...]
    removed_refs: tuple[str, ...]
    iteration: int
    level: int
    active: bool
    identity_method: str
    question: str = ""
    benchmark: str = ""
    episode_id: str = ""
    claim_date: str = ""

    @property
    def retrievable(self) -> bool:
        return self.active and bool(self.text) and _multi_record(self.refs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "corpus_id": self.corpus_id,
            "logical_id": self.logical_id,
            "version": self.version,
            "text": self.text,
            **({"claim_date": self.claim_date} if self.claim_date else {}),
            "refs_snapshot": list(self.refs),
            "introduced_refs": list(self.introduced_refs),
            "removed_refs": list(self.removed_refs),
            "iteration": self.iteration,
            "level": self.level,
            "active": self.active,
            "retrievable": self.retrievable,
            "identity_method": self.identity_method,
            "task": {
                "trajectory_id": self.trajectory_id,
                "trajectory_order": self.trajectory_order,
                "question": self.question,
                "benchmark": self.benchmark,
                "episode_id": self.episode_id,
            },
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ClaimNode":
        task = value.get("task") if isinstance(value.get("task"), dict) else {}
        return cls(
            claim_id=str(value.get("claim_id") or ""),
            corpus_id=str(value.get("corpus_id") or ""),
            trajectory_id=str(task.get("trajectory_id") or ""),
            trajectory_order=int(task.get("trajectory_order") or 0),
            logical_id=str(value.get("logical_id") or ""),
            version=int(value.get("version") or 0),
            text=_clean(value.get("text")),
            claim_date=_clean(value.get("claim_date")),
            refs=tuple(
                ref
                for item in value.get("refs_snapshot") or []
                if (ref := normalize_ref(item))
            ),
            introduced_refs=tuple(
                ref
                for item in value.get("introduced_refs") or []
                if (ref := normalize_ref(item))
            ),
            removed_refs=tuple(
                ref
                for item in value.get("removed_refs") or []
                if (ref := normalize_ref(item))
            ),
            iteration=int(value.get("iteration") or 0),
            level=int(value.get("level") or 0),
            active=bool(value.get("active")),
            identity_method=str(value.get("identity_method") or ""),
            question=str(task.get("question") or ""),
            benchmark=str(task.get("benchmark") or ""),
            episode_id=str(task.get("episode_id") or ""),
        )


@dataclass(frozen=True)
class ClaimRevisionEdge:
    """A newer immutable claim version pointing to its immediate parent."""

    edge_id: str
    corpus_id: str
    src: str
    dst: str
    identity_method: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "corpus_id": self.corpus_id,
            "src": self.src,
            "dst": self.dst,
            "relation": "revision_of",
            "identity_method": self.identity_method,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ClaimRevisionEdge":
        return cls(
            edge_id=str(value.get("edge_id") or ""),
            corpus_id=str(value.get("corpus_id") or ""),
            src=str(value.get("src") or ""),
            dst=str(value.get("dst") or ""),
            identity_method=str(value.get("identity_method") or ""),
        )


@dataclass(frozen=True)
class ClaimRecordEdge:
    """A claim version pointing to one raw reference introduced at that version."""

    edge_id: str
    corpus_id: str
    src: str
    dst: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "corpus_id": self.corpus_id,
            "src": self.src,
            "dst": self.dst,
            "relation": "introduced_ref",
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ClaimRecordEdge":
        return cls(
            edge_id=str(value.get("edge_id") or ""),
            corpus_id=str(value.get("corpus_id") or ""),
            src=str(value.get("src") or ""),
            dst=normalize_ref(value.get("dst")),
        )


@dataclass(frozen=True)
class ClaimBuildResult:
    claims: tuple[ClaimNode, ...]
    claim_edges: tuple[ClaimRevisionEdge, ...]
    record_edges: tuple[ClaimRecordEdge, ...]
    snapshots: int
    identity_counts: dict[str, int]


@dataclass(frozen=True)
class _KnownSpec:
    text: str
    refs: tuple[str, ...]
    explicit_id: str
    position: int


def _known_spec(
    raw: str,
    position: int,
    allowed: set[str] | None,
) -> _KnownSpec:
    matched = _KNOWN_ID_RE.match(raw)
    explicit_id = matched.group(1) if matched else ""
    text = _clean(matched.group(2) if matched else raw)
    refs = tuple(
        ref
        for ref in ("R" + number for number in citations_in_known([text]))
        if allowed is None or ref in allowed
    )
    return _KnownSpec(text=text, refs=refs, explicit_id=explicit_id, position=position)


def _citation_score(old: ClaimNode, new: _KnownSpec) -> tuple[float, float, int]:
    old_refs, new_refs = set(old.refs), set(new.refs)
    overlap = old_refs & new_refs
    union = old_refs | new_refs
    ref_jaccard = len(overlap) / len(union) if union else 0.0
    text_ratio = SequenceMatcher(None, old.text, new.text, autojunk=False).ratio()
    return ref_jaccard, text_ratio, len(overlap)


def _match_snapshot(
    previous: Sequence[ClaimNode],
    current: Sequence[_KnownSpec],
) -> dict[int, tuple[int, str]]:
    """Return ``new position -> (old position, identity method)`` matches."""

    matched: dict[int, tuple[int, str]] = {}
    used_old: set[int] = set()

    # Stable explicit IDs are authoritative when present.
    explicit_old = {
        claim.logical_id: index
        for index, claim in enumerate(previous)
        if claim.logical_id.startswith("K")
    }
    for new_index, spec in enumerate(current):
        old_index = explicit_old.get(spec.explicit_id) if spec.explicit_id else None
        if old_index is not None and old_index not in used_old:
            matched[new_index] = (old_index, "explicit_id")
            used_old.add(old_index)

    # Exact text retention is safe and also handles reordering.
    old_by_text: dict[str, list[int]] = defaultdict(list)
    for old_index, claim in enumerate(previous):
        if old_index not in used_old:
            old_by_text[claim.text].append(old_index)
    for new_index, spec in enumerate(current):
        if new_index in matched or spec.explicit_id:
            continue
        choices = old_by_text.get(spec.text) or []
        while choices and choices[0] in used_old:
            choices.pop(0)
        if choices:
            old_index = choices.pop(0)
            matched[new_index] = (old_index, "exact")
            used_old.add(old_index)

    # Historical logs lack IDs.  Shared citations provide a conservative,
    # deterministic mutual-best reconstruction for simultaneous rewrites.
    remaining_old = [i for i in range(len(previous)) if i not in used_old]
    remaining_new = [
        i
        for i in range(len(current))
        if i not in matched and not current[i].explicit_id
    ]
    pair_scores: dict[tuple[int, int], tuple[float, float, int, int]] = {}
    for old_index in remaining_old:
        for new_index in remaining_new:
            ref_jaccard, text_ratio, overlap = _citation_score(
                previous[old_index], current[new_index]
            )
            if not overlap:
                continue
            pair_scores[(old_index, new_index)] = (
                ref_jaccard,
                text_ratio,
                overlap,
                -abs(old_index - new_index),
            )
    best_new: dict[int, int] = {}
    best_old: dict[int, int] = {}
    for new_index in remaining_new:
        choices = [
            (score, old_index)
            for (old_index, candidate_new), score in pair_scores.items()
            if candidate_new == new_index
        ]
        if choices:
            best_new[new_index] = max(choices)[1]
    for old_index in remaining_old:
        choices = [
            (score, new_index)
            for (candidate_old, new_index), score in pair_scores.items()
            if candidate_old == old_index
        ]
        if choices:
            best_old[old_index] = max(choices)[1]
    for new_index, old_index in sorted(best_new.items()):
        if best_old.get(old_index) == new_index:
            matched[new_index] = (old_index, "legacy_citation")
            used_old.add(old_index)

    # A one-for-one residual replacement is structurally unambiguous even when
    # all citations changed.  Larger residual blocks remain deliberately split.
    remaining_old = [i for i in range(len(previous)) if i not in used_old]
    remaining_new = [
        i
        for i in range(len(current))
        if i not in matched and not current[i].explicit_id
    ]
    if len(remaining_old) == len(remaining_new) == 1:
        matched[remaining_new[0]] = (remaining_old[0], "legacy_singleton")

    return matched


def build_claims_from_trajectory(
    trajectory: dict[str, Any],
    *,
    trajectory_order: int = 0,
    valid_refs: Iterable[str] | None = None,
) -> ClaimBuildResult:
    """Build immutable claim revisions and their two edge families."""

    if not _clean(trajectory.get("finish_reason")):
        raise ValueError("trajectory is incomplete: missing finish_reason")
    corpus_id = _clean(trajectory.get("corpus_id") or trajectory.get("corpus_key"))
    if not corpus_id:
        raise ValueError("trajectory is missing corpus_id")
    trajectory_id = _clean(trajectory.get("id") or trajectory.get("idx"))
    if not trajectory_id:
        trajectory_id = hashlib.sha256(
            json.dumps(trajectory, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
    allowed = None
    if valid_refs is not None:
        allowed = {normalize_ref(ref) for ref in valid_refs}
        allowed.discard("")

    claims: list[ClaimNode] = []
    claim_edges: list[ClaimRevisionEdge] = []
    record_edges: list[ClaimRecordEdge] = []
    active: list[ClaimNode] = []
    next_lineage = 1
    snapshots = 0
    identity_counts: Counter[str] = Counter()

    initial_memory = (
        trajectory.get("initial_memory")
        if isinstance(trajectory.get("initial_memory"), dict)
        else {}
    )
    snapshot_values: list[tuple[int, tuple[str, ...]]] = []
    initial_known = _clean_known(initial_memory.get("known"))
    if initial_known:
        snapshot_values.append((0, initial_known))
    for ordinal, step in enumerate(trajectory.get("steps") or [], start=1):
        if not isinstance(step, dict) or step.get("type") != "summary_commit":
            continue
        payload = step.get("payload")
        if not isinstance(payload, dict) or payload.get("no_change"):
            continue
        l0 = payload.get("l0") if isinstance(payload.get("l0"), dict) else None
        if l0 is None:
            continue
        snapshot_values.append(
            (int(step.get("iteration") or ordinal), _clean_known(l0.get("known")))
        )

    for iteration, texts in snapshot_values:
        snapshots += 1
        specs = tuple(
            spec for position, text in enumerate(texts)
            if _multi_record((spec := _known_spec(text, position, allowed)).refs)
        )
        matches = _match_snapshot(active, specs)
        next_active: list[ClaimNode] = []
        for new_index, spec in enumerate(specs):
            old_match = matches.get(new_index)
            if old_match is None:
                logical_id = spec.explicit_id or f"L{next_lineage}"
                next_lineage += 1
                parent = None
                version = 1
                level = 1
                identity_method = "explicit_new" if spec.explicit_id else "legacy_new"
            else:
                old_index, identity_method = old_match
                parent = active[old_index]
                logical_id = parent.logical_id
                if parent.text == spec.text and parent.refs == spec.refs:
                    next_active.append(parent)
                    identity_counts[identity_method] += 1
                    continue
                version = parent.version + 1
                level = parent.level + 1

            old_refs = set(parent.refs) if parent is not None else set()
            introduced_refs = tuple(ref for ref in spec.refs if ref not in old_refs)
            removed_refs = tuple(ref for ref in (parent.refs if parent else ()) if ref not in set(spec.refs))
            claim_id = _digest(
                "C",
                {
                    "trajectory_id": trajectory_id,
                    "logical_id": logical_id,
                    "version": version,
                    "text": spec.text,
                    "refs": list(spec.refs),
                },
            )
            claim = ClaimNode(
                claim_id=claim_id,
                corpus_id=corpus_id,
                trajectory_id=trajectory_id,
                trajectory_order=int(trajectory_order),
                logical_id=logical_id,
                version=version,
                text=spec.text,
                refs=spec.refs,
                introduced_refs=introduced_refs,
                removed_refs=removed_refs,
                iteration=iteration,
                level=level,
                active=False,
                identity_method=identity_method,
                question=_clean(trajectory.get("question")),
                benchmark=_clean(trajectory.get("benchmark")),
                episode_id=_clean(trajectory.get("episode_id")),
            )
            claims.append(claim)
            next_active.append(claim)
            identity_counts[identity_method] += 1
            if parent is not None:
                claim_edges.append(
                    ClaimRevisionEdge(
                        edge_id=_digest(
                            "CC",
                            {"src": claim_id, "dst": parent.claim_id},
                        ),
                        corpus_id=corpus_id,
                        src=claim_id,
                        dst=parent.claim_id,
                        identity_method=identity_method,
                    )
                )
            for ref in introduced_refs:
                record_edges.append(
                    ClaimRecordEdge(
                        edge_id=_digest("CR", {"src": claim_id, "dst": ref}),
                        corpus_id=corpus_id,
                        src=claim_id,
                        dst=ref,
                    )
                )
        active = next_active

    active_ids = {claim.claim_id for claim in active}
    claims = [replace(claim, active=claim.claim_id in active_ids) for claim in claims]
    return ClaimBuildResult(
        claims=tuple(claims),
        claim_edges=tuple(claim_edges),
        record_edges=tuple(record_edges),
        snapshots=snapshots,
        identity_counts=dict(identity_counts),
    )


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(raw_tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class ClaimGraphStore:
    """One corpus-local persisted Hierarchical Evidence Tree store."""

    def __init__(self, graph_root: str | Path, corpus_id: str) -> None:
        self.graph_root = Path(graph_root).expanduser().resolve()
        self.corpus_id = str(corpus_id)
        if not self.corpus_id:
            raise ValueError("corpus_id must not be empty")
        self.root = corpus_graph_dir(self.graph_root, self.corpus_id)
        self.claims_path = self.root / CLAIMS_FILENAME
        self.claim_edges_path = self.root / CLAIM_EDGES_FILENAME
        self.record_edges_path = self.root / RECORD_EDGES_FILENAME
        self.manifest_path = self.root / MANIFEST_FILENAME

    def replace_all(
        self,
        claims: Sequence[ClaimNode],
        claim_edges: Sequence[ClaimRevisionEdge],
        record_edges: Sequence[ClaimRecordEdge],
    ) -> None:
        values = list(claims)
        if any(claim.corpus_id != self.corpus_id for claim in values):
            raise ValueError("claim corpus_id does not match store")
        _atomic_jsonl(
            self.claims_path,
            [claim.to_dict() for claim in sorted(values, key=lambda item: (item.trajectory_order, item.iteration, item.logical_id, item.version))],
        )
        _atomic_jsonl(
            self.claim_edges_path,
            [edge.to_dict() for edge in sorted(claim_edges, key=lambda item: item.edge_id)],
        )
        _atomic_jsonl(
            self.record_edges_path,
            [edge.to_dict() for edge in sorted(record_edges, key=lambda item: item.edge_id)],
        )
        _atomic_json(
            self.manifest_path,
            {
                "format": GRAPH_FORMAT,
                "format_version": GRAPH_FORMAT_VERSION,
                "design": "hierarchical_evidence_tree",
                "corpus_id": self.corpus_id,
                "node_kinds": ["claim", "record"],
                "edge_kinds": ["revision_of", "introduced_ref"],
                "retrieval_view": "active_grounded_claim_peaks",
                "claim_search_field": "text",
                "citation_state": "refs_snapshot",
                "counts": {
                    "claims": len(values),
                    "active_claims": sum(claim.active for claim in values),
                    "retrievable_claims": sum(claim.retrievable for claim in values),
                    "claim_edges": len(claim_edges),
                    "record_edges": len(record_edges),
                },
            },
        )

    @staticmethod
    def _load(path: Path, factory: Any) -> list[Any]:
        if not path.exists():
            return []
        result: list[Any] = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    result.append(factory(json.loads(line)))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise RuntimeError(f"invalid row at {path}:{line_number}") from exc
        return result

    def load_claims(self, *, peaks_only: bool = False) -> list[ClaimNode]:
        claims = self._load(self.claims_path, ClaimNode.from_dict)
        return [claim for claim in claims if claim.retrievable] if peaks_only else claims

    def load_claim_edges(self) -> list[ClaimRevisionEdge]:
        return self._load(self.claim_edges_path, ClaimRevisionEdge.from_dict)

    def load_record_edges(self) -> list[ClaimRecordEdge]:
        return self._load(self.record_edges_path, ClaimRecordEdge.from_dict)

    def claim_documents(self) -> list[dict[str, str]]:
        return [
            {"id": claim.claim_id, "contents": claim.text}
            for claim in self.load_claims(peaks_only=True)
        ]

    def upsert_trajectory(
        self,
        trajectory: dict[str, Any],
        *,
        trajectory_order: int,
        valid_refs: Iterable[str] | None = None,
    ) -> dict[str, int]:
        """Replace one trajectory's HET contribution using atomic file writes.

        Claim lineages are task-local, so replacing all nodes whose
        ``trajectory_id`` matches is sufficient for idempotent resume/replay.
        Other trajectories in the corpus-local store are preserved.
        """

        built = build_claims_from_trajectory(
            trajectory,
            trajectory_order=trajectory_order,
            valid_refs=valid_refs,
        )
        trajectory_id = _clean(trajectory.get("id") or trajectory.get("idx"))
        if not trajectory_id:
            trajectory_id = hashlib.sha256(
                json.dumps(
                    trajectory,
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()

        old_claims = self.load_claims()
        removed_claim_ids = {
            claim.claim_id
            for claim in old_claims
            if claim.trajectory_id == trajectory_id
        }
        claims = [
            claim for claim in old_claims if claim.trajectory_id != trajectory_id
        ]
        claims.extend(built.claims)
        claim_edges = [
            edge
            for edge in self.load_claim_edges()
            if edge.src not in removed_claim_ids and edge.dst not in removed_claim_ids
        ]
        claim_edges.extend(built.claim_edges)
        record_edges = [
            edge
            for edge in self.load_record_edges()
            if edge.src not in removed_claim_ids
        ]
        record_edges.extend(built.record_edges)
        self.replace_all(claims, claim_edges, record_edges)
        return {
            "claims": len(built.claims),
            "claim_peaks": sum(claim.retrievable for claim in built.claims),
            "claim_edges": len(built.claim_edges),
            "record_edges": len(built.record_edges),
        }


def iter_claim_stores(graph_root: str | Path) -> Iterator[ClaimGraphStore]:
    root = Path(graph_root).expanduser().resolve()
    for manifest_path in sorted((root / "corpora").glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") not in {GRAPH_FORMAT, *LEGACY_GRAPH_FORMATS}:
            continue
        yield ClaimGraphStore(root, str(manifest.get("corpus_id") or ""))


def populate_claim_graph(
    trajectories_path: str | Path,
    graph_root: str | Path,
) -> dict[str, Any]:
    """Stream a trajectory JSONL into corpus-local stores, replacing old data."""

    root = Path(graph_root).expanduser().resolve()
    grouped: dict[str, dict[str, list[Any]]] = defaultdict(
        lambda: {"claims": [], "claim_edges": [], "record_edges": []}
    )
    totals: Counter[str] = Counter()
    identity_counts: Counter[str] = Counter()
    with Path(trajectories_path).open(encoding="utf-8") as stream:
        for trajectory_order, line in enumerate(stream):
            if not line.strip():
                continue
            trajectory = json.loads(line)
            result = build_claims_from_trajectory(
                trajectory,
                trajectory_order=trajectory_order,
            )
            corpus_id = _clean(
                trajectory.get("corpus_id") or trajectory.get("corpus_key")
            )
            bucket = grouped[corpus_id]
            bucket["claims"].extend(result.claims)
            bucket["claim_edges"].extend(result.claim_edges)
            bucket["record_edges"].extend(result.record_edges)
            totals["trajectories"] += 1
            totals["snapshots"] += result.snapshots
            totals["claims"] += len(result.claims)
            totals["active_claims"] += sum(claim.active for claim in result.claims)
            totals["retrievable_claims"] += sum(
                claim.retrievable for claim in result.claims
            )
            totals["claim_edges"] += len(result.claim_edges)
            totals["record_edges"] += len(result.record_edges)
            identity_counts.update(result.identity_counts)

    for corpus_id, bucket in grouped.items():
        ClaimGraphStore(root, corpus_id).replace_all(
            bucket["claims"],
            bucket["claim_edges"],
            bucket["record_edges"],
        )
    result: dict[str, Any] = {
        "format": GRAPH_FORMAT,
        "format_version": GRAPH_FORMAT_VERSION,
        "design": "hierarchical_evidence_tree",
        "source_trajectories": str(Path(trajectories_path).resolve()),
        "corpora": len(grouped),
        "totals": dict(totals),
        "identity_counts": dict(identity_counts),
        "legacy_identity_warning": (
            "Historical trajectories lack stable known IDs; citation/singleton "
            "revision links are deterministic reconstruction only."
        ),
    }
    _atomic_json(root / CATALOG_FILENAME, result)
    return result


def _build_command(args: argparse.Namespace) -> int:
    result = populate_claim_graph(args.trajectories, args.graph_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build record-grounded Hierarchical Evidence Trees"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="populate stores from trajectories")
    build.add_argument("--trajectories", required=True)
    build.add_argument("--graph-root", required=True)
    build.set_defaults(handler=_build_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GRAPH_FORMAT",
    "GRAPH_FORMAT_VERSION",
    "LEGACY_GRAPH_FORMATS",
    "ClaimBuildResult",
    "ClaimGraphStore",
    "ClaimNode",
    "ClaimRecordEdge",
    "ClaimRevisionEdge",
    "build_claims_from_trajectory",
    "corpus_graph_dir",
    "iter_claim_stores",
    "populate_claim_graph",
]
