"""Paired controlled-revisit comparison and cumulative lifecycle diagnostics."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for label, path in [("stateless", args.baseline), ("het", args.candidate)]:
        scores = read(path / "scores.jsonl")
        latest = {r["idx"]: r for r in scores}
        if any(r.get("error") for r in latest.values()):
            raise ValueError("unresolved judge errors")
        data[label] = {
            "scores": latest,
            "answers": {r["idx"]: r for r in read(path / "predictions.jsonl")},
        }
    if set(data["stateless"]["scores"]) != set(data["het"]["scores"]):
        raise ValueError("unpaired selections")
    episode_deltas = defaultdict(list)
    sources = {}
    cells = {}
    for idx, left in data["stateless"]["scores"].items():
        right = data["het"]["scores"][idx]
        episode = left["episode_id"]
        episode_deltas[episode].append(right["score"] - left["score"])
        sources[episode] = f"{left['source_benchmark']}::{left['source_episode_id']}"
        cells[episode] = left["cell_id"]
    clusters = defaultdict(list)
    for episode, values in episode_deltas.items():
        clusters[sources[episode]].append(np.mean(values))
    delta = np.array([np.mean(v) for v in clusters.values()])
    rng = np.random.default_rng(42)
    boot = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
    summary = {
        "paired_questions": len(data["het"]["scores"]),
        "episodes": len(episode_deltas),
        "source_clusters": len(delta),
        "source_macro_delta": float(delta.mean()),
        "source_cluster_paired_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "systems": {
            label: json.loads((path / "scores-summary.json").read_text())
            for label, path in [("stateless", args.baseline), ("het", args.candidate)]
        },
    }
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    text = [
        "# Controlled revisit: MemSeeker A/B",
        "",
        f"Paired {summary['paired_questions']} queries, {len(episode_deltas)} episodes, {len(delta)} source clusters.",
        "",
        "| System | Source macro | Episode macro | Calls/query | Tokens/query |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, s in summary["systems"].items():
        r = s["revisit"]
        m = s["run_metrics"]
        text.append(
            f"| {label} | {r['source_macro_score']:.4f} | {r['episode_macro_score']:.4f} | {m['mean_llm_calls']:.2f} | {m['mean_total_tokens']:.0f} |"
        )
    text += [
        "",
        f"HET − stateless source macro: {delta.mean():+.4f}; paired source-cluster bootstrap 95% CI {summary['source_cluster_paired_ci95']}.",
        "",
        "Raw corpus indexes are shared and cached; HET state is run-local and causal. Scores describe derived revisit datasets, not official upstream scores.",
        "Human calibration is not completed. Cumulative curves average the same episodes at every position; an episode that has ended carries its final cumulative cost forward.",
    ]
    (args.output / "comparison.md").write_text("\n".join(text) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    grid = np.full((3, 3), np.nan)
    levels = ["low", "medium", "high"]
    for i, intensity in enumerate(levels):
        for j, concentration in enumerate(levels):
            vals = [
                np.mean(v)
                for e, v in episode_deltas.items()
                if cells[e] == f"{intensity}-{concentration}"
            ]
            if vals:
                grid[i, j] = np.mean(vals)
    im = axes[0, 0].imshow(
        grid,
        cmap="RdBu",
        vmin=-max(0.1, np.nanmax(abs(grid))),
        vmax=max(0.1, np.nanmax(abs(grid))),
    )
    for i in range(3):
        for j in range(3):
            if np.isfinite(grid[i, j]):
                axes[0, 0].text(j, i, f"{grid[i,j]:+.3f}", ha="center", va="center")
    axes[0, 0].set(
        xticks=range(3),
        xticklabels=levels,
        yticks=range(3),
        yticklabels=levels,
        xlabel="Concentration",
        ylabel="Intensity",
        title="HET − stateless episode accuracy",
    )
    fig.colorbar(im, ax=axes[0, 0])
    for label, values in data.items():
        episodes = defaultdict(list)
        for row in values["answers"].values():
            episodes[row["episode_id"]].append(row)
        for ax, key, title in [
            (axes[0, 1], "total_tokens", "Cumulative tokens"),
            (axes[1, 0], "n_llm_calls", "Cumulative LLM calls"),
            (axes[1, 1], "total_time_s", "Cumulative query latency (s)"),
        ]:
            buckets = defaultdict(list)
            max_position = max(map(len, episodes.values()))
            for rows in episodes.values():
                total = 0
                for position, row in enumerate(
                    sorted(rows, key=lambda r: r.get("trajectory_order", 0)), 1
                ):
                    total += float(row.get(key) or 0)
                    buckets[position].append(total)
                for position in range(len(rows) + 1, max_position + 1):
                    buckets[position].append(total)
            xs = sorted(buckets)
            ax.plot(
                xs,
                [np.mean(buckets[x]) for x in xs],
                label=label,
                marker=".",
                markersize=3,
            )
            ax.set(title=title, xlabel="Query position in episode")
            ax.legend()
            ax.grid(alpha=0.2)
    fig.suptitle(
        "Fixed episode cohort; completed episodes carry their final cumulative cost",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.output / "comparison.png", dpi=180)
    fig.savefig(args.output / "comparison.pdf")
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "systems"}, indent=2))


if __name__ == "__main__":
    main()
