from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .constants import BENCHMARKS, DATA_ROOT, FORMAT_SIZES, SCHEMA_VERSION
from .io import dump_json, load_dataset, load_json


STRATIFIED_BENCHMARKS = frozenset({"clbench", "clbench-life"})


def _episode_packed_sample(dataset: dict[str, Any], size: int, rng: random.Random) -> list[str]:
    """Select whole/shared episodes first, with category round-robin inside episodes."""
    episodes = [episode for episode in dataset["episodes"] if episode.get("questions")]
    rng.shuffle(episodes)
    # Fill the largest shared episodes first so selected questions stay concentrated.
    episodes.sort(key=lambda episode: len(episode["questions"]), reverse=True)
    selected: list[str] = []
    for episode in episodes:
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in episode["questions"]:
            by_category[str(item.get("category") or "unknown")].append(item)
        for values in by_category.values():
            rng.shuffle(values)
        while by_category and len(selected) < size:
            for category in sorted(list(by_category)):
                values = by_category[category]
                if values:
                    selected.append(str(values.pop()["idx"]))
                    if len(selected) == size:
                        break
                if not values:
                    by_category.pop(category, None)
        if len(selected) == size:
            break
    if len(selected) != size:
        raise ValueError(
            f"{dataset.get('benchmark')}: need {size} questions, found only {len(selected)}"
        )
    return selected


def _category_stratified_sample(
    dataset: dict[str, Any], size: int, rng: random.Random
) -> list[str]:
    """Round-robin categories so every prefix is as balanced as possible."""

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for episode in dataset["episodes"]:
        for item in episode.get("questions", []):
            by_category[str(item.get("category") or "unknown")].append(item)
    for values in by_category.values():
        rng.shuffle(values)
    selected: list[str] = []
    while by_category and len(selected) < size:
        for category in sorted(list(by_category)):
            values = by_category[category]
            if values:
                selected.append(str(values.pop()["idx"]))
                if len(selected) == size:
                    break
            if not values:
                by_category.pop(category, None)
    if len(selected) != size:
        raise ValueError(
            f"{dataset.get('benchmark')}: need {size} questions, found only {len(selected)}"
        )
    return selected


def make_selection(
    *,
    data_root: Path = DATA_ROOT,
    format_name: str,
    seed: int,
) -> dict[str, list[str]]:
    size = FORMAT_SIZES[format_name]
    result = {}
    for benchmark_index, benchmark in enumerate(BENCHMARKS):
        value = load_dataset(data_root / f"{benchmark}.json")
        sampler = (
            _category_stratified_sample
            if benchmark in STRATIFIED_BENCHMARKS
            else _episode_packed_sample
        )
        result[benchmark] = sampler(
            value, size, random.Random(seed + benchmark_index * 1_000_003)
        )
    return result


def build_fixed(*, data_root: Path = DATA_ROOT, seed: int = 42) -> dict[str, Any]:
    # subset is a prefix of full so a subset run is directly comparable to full.
    full = make_selection(data_root=data_root, format_name="full", seed=seed)
    value = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "full": full,
        "subset": {
            benchmark: indices[: FORMAT_SIZES["subset"]]
            for benchmark, indices in full.items()
        },
    }
    dump_json(data_root / "fixed.json", value)
    return value


def resolve_selection(
    *,
    data_root: Path,
    format_name: str,
    random_sample: bool,
    seed: int,
) -> dict[str, list[str]]:
    if random_sample:
        return make_selection(data_root=data_root, format_name=format_name, seed=seed)
    fixed_path = data_root / "fixed.json"
    if not fixed_path.exists():
        build_fixed(data_root=data_root, seed=42)
    fixed = load_json(fixed_path)
    expected_size = FORMAT_SIZES[format_name]
    selection = fixed.get(format_name, {})
    if set(selection) != set(BENCHMARKS) or any(
        len(selection.get(benchmark, [])) != expected_size for benchmark in BENCHMARKS
    ):
        fixed = build_fixed(data_root=data_root, seed=42)
    return fixed[format_name]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build or preview episode-packed benchmark selections")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--format", choices=FORMAT_SIZES, default="full")
    parser.add_argument("--random", action="store_true", dest="random_sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-fixed", action="store_true")
    args = parser.parse_args(argv)
    value = (
        build_fixed(data_root=args.data_root, seed=args.seed)
        if args.write_fixed
        else resolve_selection(
            data_root=args.data_root,
            format_name=args.format,
            random_sample=args.random_sample,
            seed=args.seed,
        )
    )
    print({key: len(indices) for key, indices in value.items()} if args.random_sample else "ok")


if __name__ == "__main__":
    main()
