"""Opt-in explicit cross-query claim updates. No extraction/model calls here.

The single atomic event file is authoritative. Reconstructing a causal prefix
keeps later revisions from hiding peaks when replaying an earlier query.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from dataclasses import replace
from datetime import date, datetime
from functools import lru_cache

from .claim_graph import (
    ClaimGraphStore,
    ClaimNode,
    ClaimRecordEdge,
    ClaimRevisionEdge,
    _atomic_json,
    build_claims_from_trajectory,
    normalize_ref,
)

MODES = ("static", "temporal")
OP_RE = re.compile(r"(C[1-9]\d*)(?:-(revise))?")
GROUP_RE = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]")


@lru_cache(maxsize=4096)
def _mention_day(value: str) -> str:
    """Preserve local calendar days across ISO, LongMemEval and LoCoMo dates."""
    try:
        if " on " in value:
            return datetime.strptime(value.split(" on ", 1)[1], "%d %B, %Y").date().isoformat()
        return date.fromisoformat(value[:10].replace("/", "-")).isoformat()
    except ValueError:
        return ""


def mention_dates(refs, parents) -> dict[str, str]:
    """Journal only cited parents so replay never needs to reopen the corpus."""
    result = {}
    for ref in refs:
        parent = normalize_ref(ref).partition(".")[0]
        if not parent or parent in result:
            continue
        index = int(parent[1:]) - 1
        if 0 <= index < len(parents):
            day = _mention_day(str(parents[index].get("created_at") or "").strip())
            if day:
                result[parent] = day
    return result


def _claim_date(refs, dates) -> str:
    days = sorted({dates[p] for ref in refs if (p := ref.partition(".")[0]) in dates})
    if not days:
        return ""
    return days[0] if len(days) == 1 else f"{days[0]} → {days[-1]}"


def check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown HET mode: {mode}")
    return mode


def operations(text: str) -> tuple[tuple[str, str], ...]:
    """Resolve only explicit numbered claim citations, never prose mentions."""
    found = []
    for match in GROUP_RE.finditer(text):
        group = match[1] or match[2] or ""
        if not re.search(r"(?:^|,)\s*C\d", group, re.I):
            continue
        for token in group.split(","):
            token = token.strip()
            if re.fullmatch(r"R\d+(?:\.\d+)?", token, re.I):
                continue
            op = OP_RE.fullmatch(token)
            if not op:
                raise ValueError(f"invalid claim citation: {token}. Use C1 or C1-revise.")
            pair = (op[1], op[2] or "cite")
            if pair not in found:
                found.append(pair)
    if re.search(r"\bC\d+-(?:revise|extend|derive)\b", GROUP_RE.sub("", text)):
        raise ValueError("claim operations must be inside citation parentheses")
    return tuple(found)


def validate_known(known: list[str], visible: set[str] | dict[str, str]) -> None:
    aliases = visible if isinstance(visible, dict) else {cid: cid for cid in visible}
    owners = {}
    for i, text in enumerate(known):
        seen = {}
        for cid, op in resolved_operations(text, aliases):
            if cid in seen and seen[cid] != op:
                raise ValueError(f"claim has conflicting operations: {cid}")
            seen[cid] = op
            if op == "revise":
                if cid in owners and owners[cid] != i:
                    raise ValueError(f"multiple Known items revise the same claim: {cid}")
                owners[cid] = i


def claim_reference_map(hits) -> dict[str, str]:
    """Resolve displayed corpus-stable labels to internal identities."""
    aliases = {}
    for hit in hits:
        ident = hit["claim_id"]
        label = hit.get("citation_id")
        if label:
            if not re.fullmatch(r"C[1-9]\d*", label):
                raise ValueError(f"invalid numbered claim ID: {label}")
            if label in aliases and aliases[label] != ident:
                raise ValueError(f"ambiguous claim ID: {label}")
            aliases[label] = ident
    return aliases


def visible_claim_map(trajectory) -> dict[str, str]:
    return claim_reference_map(
        h
        for step in trajectory.get("steps", [])
        if step.get("type") == "retrieval"
        for h in (step.get("het") or {}).get("claim_hits", [])
    )


def resolved_operations(text, aliases):
    found = []
    for cid, op in operations(text):
        if cid not in aliases:
            raise ValueError(f"claim was not retrieved for this query: {cid}")
        pair = (aliases[cid], op)
        if pair not in found:
            found.append(pair)
    return tuple(found)


class TemporalClaimGraphStore(ClaimGraphStore):
    """Serialized corpus updates, atomic commit, strict idempotent replay."""

    @property
    def state_path(self):
        return self.root / "temporal_updates.json"

    def citation_labels(self) -> dict[str, str]:
        """Persist monotonic corpus-local C1, C2, ... labels, including retired versions."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "claim_citations.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            path = self.root / "claim_citations.json"
            state = (
                json.loads(path.read_text())
                if path.exists()
                else {"corpus_id": self.corpus_id, "labels": {}}
            )
            if state["corpus_id"] != self.corpus_id:
                raise ValueError("claim label corpus mismatch")
            labels = state["labels"]
            if len(set(labels.values())) != len(labels) or any(
                not re.fullmatch(r"C[1-9]\d*", v) for v in labels.values()
            ):
                raise ValueError("invalid or duplicate claim labels")
            next_number = max((int(v[1:]) for v in labels.values()), default=0) + 1
            changed = False
            for claim in sorted(
                self.load_claims(), key=lambda c: (c.trajectory_order, c.iteration, c.claim_id)
            ):
                if claim.claim_id not in labels:
                    labels[claim.claim_id] = f"C{next_number}"
                    next_number += 1
                    changed = True
            if changed or not path.exists():
                _atomic_json(path, state)
            return dict(labels)

    def _events(self) -> list[dict]:
        if (self.root / "rebuttal_updates.json").exists():
            raise ValueError(
                "legacy HET state requires its original code; use a fresh temporal store"
            )
        if self.claims_path.exists():
            raise ValueError("temporal requires a separate store from static HET")
        if not self.state_path.exists():
            return []
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        if state["mode"] != "temporal" or state["corpus_id"] != self.corpus_id:
            raise ValueError("HET state mode/corpus mismatch")
        return state["events"]

    def _view(self, before: int | None = None):
        events = [e for e in self._events() if before is None or e["order"] < before]
        claims = [ClaimNode.from_dict(c) for e in events for c in e["claims"]]
        retired = {
            edge["dst"]
            for e in events
            for edge in e["cross_edges"]
            if edge["relation"] == "revision_of"
        }
        return [replace(c, active=False) if c.claim_id in retired else c for c in claims]

    def load_claims(self, *, peaks_only=False, before_trajectory_order=None):
        claims = self._view(before_trajectory_order)
        return [c for c in claims if c.retrievable] if peaks_only else claims

    def load_claim_edges(self):
        return [
            ClaimRevisionEdge.from_dict(edge)
            for e in self._events()
            for edge in e["claim_edges"] + e["cross_edges"]
            if edge["relation"] == "revision_of"
        ]

    def load_record_edges(self):
        return [
            ClaimRecordEdge.from_dict(edge) for e in self._events() for edge in e["record_edges"]
        ]

    def upsert_trajectory(self, trajectory, *, trajectory_order, valid_refs=None):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "temporal_updates.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            return self._commit(
                trajectory, trajectory_order=trajectory_order, valid_refs=valid_refs
            )

    def _commit(self, trajectory, *, trajectory_order, valid_refs=None):
        if trajectory.get("finish_reason") != "terminate" or not trajectory.get("prediction"):
            raise ValueError("only successfully answered queries can update HET")
        if trajectory.get("corpus_id") != self.corpus_id:
            raise ValueError("trajectory corpus does not match HET")
        ident = str(trajectory.get("id") or trajectory.get("idx") or "")
        if not ident:
            raise ValueError("trajectory ID required")
        steps = trajectory.get("steps", [])
        aliases = visible_claim_map(trajectory)
        snapshots = []
        dates = {}
        for step in steps:
            if step.get("type") != "summary_commit":
                continue
            payload = step.get("payload", {})
            if not isinstance(payload.get("l0"), dict) or not payload.get("ok", True) or payload.get("no_change"):
                continue
            known = payload["l0"].get("known", [])
            validate_known(known, aliases)
            snapshots.append(known)
            dates.update(payload.get("mention_dates", {}))
        identity = [ident, trajectory_order, snapshots, sorted(aliases.items())]
        if dates:
            identity.append(dates)
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        events = self._events()
        old = next((e for e in events if e["id"] == ident), None)
        if old:
            if old["fingerprint"] != fingerprint:
                raise ValueError("cannot rewrite a committed trajectory; use a fresh update store")
            return old["counts"]
        if events and trajectory_order <= events[-1]["order"]:
            raise ValueError("temporal commits must follow strictly increasing corpus query order")
        prior = {
            c.claim_id: c
            for c in self.load_claims(peaks_only=True, before_trajectory_order=trajectory_order)
        }
        for known in snapshots:
            for text in known:
                for cid, _ in resolved_operations(text, aliases):
                    if cid not in prior:
                        raise ValueError(f"claim is not a current causal peak: {cid}")
        if valid_refs is not None:
            valid_refs = {normalize_ref(ref) for ref in valid_refs}
            valid_refs.discard("")

        # Bare C citations are read-only. Only explicit revisions can retire
        # an earlier peak, and only after the direct raw-record gate passes.
        built = build_claims_from_trajectory(
            trajectory, trajectory_order=trajectory_order, valid_refs=valid_refs
        )
        cross = []
        owners = {}
        for c in built.claims:
            if not c.retrievable:
                continue
            for cid, op in resolved_operations(c.text, aliases):
                if op != "revise":
                    continue
                if cid in owners:
                    raise ValueError("multiple active revisions of the same peak")
                owners[cid] = c.claim_id
                cross.append(
                    {
                        "edge_id": "CX:"
                        + hashlib.sha256(f"{c.claim_id}|{cid}".encode()).hexdigest()[:24],
                        "corpus_id": self.corpus_id,
                        "src": c.claim_id,
                        "dst": cid,
                        "relation": "revision_of",
                        "identity_method": "explicit_cross_query",
                    }
                )
        # Immutable versions remain inspectable; version numbers continue across
        # explicit revisions. Merges get a new lineage and retain all parent edges.
        updates = {}
        roots = {}
        for c in built.claims:
            roots.setdefault(c.logical_id, c.claim_id)
            if c.retrievable:
                parents = [
                    prior[cid] for cid, op in resolved_operations(c.text, aliases) if op == "revise"
                ]
                updates[c.logical_id] = parents
        stored = []
        for c in built.claims:
            parents = updates.get(c.logical_id, [])
            offset = max((p.version for p in parents), default=0)
            lineage = parents[0].logical_id if len(parents) == 1 else roots[c.logical_id]

            # Operation tags are control metadata, not facts to show in future retrieval.
            def clean_group(m):
                parts = (m.group(1) or m.group(2) or "").split(",")
                if not any(OP_RE.fullmatch(v.strip()) for v in parts):
                    return m.group(0)
                kept = [v.strip() for v in parts if not OP_RE.fullmatch(v.strip())]
                return "(" + ", ".join(kept) + ")" if kept else ""

            stored.append(
                replace(
                    c,
                    text=GROUP_RE.sub(clean_group, c.text).strip(),
                    claim_date=_claim_date(c.refs, dates),
                    logical_id=lineage,
                    version=c.version + offset,
                    level=c.level + max((p.level for p in parents), default=0),
                )
            )
        counts = {
            "claims": len(built.claims),
            "claim_peaks": sum(c.retrievable for c in built.claims),
            "claim_edges": len(built.claim_edges)
            + sum(e["relation"] == "revision_of" for e in cross),
            "record_edges": len(built.record_edges),
            "disabled_peaks": len(owners),
        }
        events.append(
            {
                "id": ident,
                "order": trajectory_order,
                "fingerprint": fingerprint,
                "claims": [c.to_dict() for c in stored],
                "claim_edges": [e.to_dict() for e in built.claim_edges],
                "record_edges": [e.to_dict() for e in built.record_edges],
                "cross_edges": cross,
                "counts": counts,
            }
        )
        _atomic_json(
            self.state_path,
            {
                "mode": "temporal",
                "corpus_id": self.corpus_id,
                "format_version": 1,
                "events": events,
            },
        )
        return counts


def make_store(root, corpus_id, mode="static"):
    check_mode(mode)
    store = (TemporalClaimGraphStore if mode == "temporal" else ClaimGraphStore)(root, corpus_id)
    if (store.root / "rebuttal_updates.json").exists():
        raise ValueError("legacy HET state requires its original code; use a fresh store")
    if mode != "temporal" and (store.root / "temporal_updates.json").exists():
        raise ValueError("static mode cannot open a temporal store")
    return store
