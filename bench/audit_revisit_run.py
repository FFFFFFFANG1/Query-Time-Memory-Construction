"""Audit completed checkpoints and HET provenance without invoking any API."""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path


def rows(path):
    if not path.exists():
        return []
    # Skip an in-flight partial tail; never mutate a running writer's file.
    result = []
    for line in path.read_text().split("\n"):
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return result


def audit(run, input_path):
    expected = rows(input_path)
    expected_by_id = {r["id"]: r for r in expected}
    predictions = rows(run / "predictions.jsonl")
    trajectories = rows(run / "logs/trajectories.jsonl")
    by_id = {r["id"]: r for r in predictions}
    errors = []
    hits = 0
    retrieval_errors = 0
    if len(by_id) != len(predictions):
        errors.append("duplicate predictions")
    for row in predictions:
        wanted = expected_by_id.get(row["id"])
        if wanted is None or wanted["question"] != row["question"]:
            errors.append("input/question mismatch")
        if row.get("finish_reason") == "api_error":
            errors.append("infrastructure failure persisted as an answer")
    last = {}
    for row in trajectories:
        corpus = row["corpus_id"]
        order = row["trajectory_order"]
        if order <= last.get(corpus, -1):
            errors.append("out-of-order episode checkpoint")
        last[corpus] = order
        for step in row.get("steps", []):
            if step.get("het_error"):
                retrieval_errors += 1
            for hit in (step.get("het") or {}).get("claim_hits", []):
                provenance = hit["provenance"]
                prior = by_id.get(provenance["trajectory_id"])
                if (
                    prior is None
                    or prior["corpus_id"] != corpus
                    or provenance["trajectory_order"] >= order
                ):
                    errors.append("non-causal or cross-corpus claim hit")
                hits += 1
    missing = set(expected_by_id) - set(by_id)
    remaining = Counter(expected_by_id[key]["episode_id"] for key in missing)
    return {
        "expected": len(expected),
        "completed": len(by_id),
        "missing": len(missing),
        "remaining_by_episode": dict(remaining),
        "causal_claim_hits_checked": hits,
        "het_retrieval_errors": retrieval_errors,
        "errors": sorted(set(errors)),
        "api_failure_attempts": len(rows(run / "logs/failures.jsonl")),
        "agent_failure_counts": dict(
            Counter(
                r.get("finish_reason")
                for r in predictions
                if r.get("finish_reason") != "terminate"
            )
        ),
        "status": "passed"
        if not missing and not errors and not retrieval_errors
        else "incomplete"
        if missing
        else "failed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, args.input)
    (args.run / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.require_complete and result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
