from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

from .constants import DATA_ROOT


LOCOMO_REFINED_URL = "https://raw.githubusercontent.com/mem-eval-suite/LoCoMo_refined/main/data/raw/locomo_refined.json"
LONGMEMEVAL_REPO = "xiaowu0162/longmemeval-cleaned"
LONGMEMEVAL_FILENAME = "longmemeval_s_cleaned.json"
HOTPOTQA_REPO = "hotpotqa/hotpot_qa"
HOTPOTQA_DEV_FILENAME = "distractor/validation-00000-of-00001.parquet"
CLBENCH_REPO = "tencent/CL-bench"
CLBENCH_FILENAME = "CL-bench.jsonl"
CLBENCH_LIFE_REPO = "tencent/CL-bench-Life"
# The official Hub filename contains a space. Keep the normalized local filename
# stable because prepare.py and the documented raw-data layout use a hyphen.
CLBENCH_LIFE_HUB_FILENAME = "CL-bench Life.jsonl"
CLBENCH_LIFE_FILENAME = "CL-bench-Life.jsonl"


def _retrieve(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    temporary = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(dest)
    finally:
        if temporary.exists():
            temporary.unlink()


def download(output_root: Path) -> None:
    """Download public corpus files only; no upstream code is retained."""
    _retrieve(LOCOMO_REFINED_URL, output_root / "locomo-refined/locomo_refined.json")

    lme_path = output_root / "longmemeval" / LONGMEMEVAL_FILENAME
    lme_path.parent.mkdir(parents=True, exist_ok=True)
    if not lme_path.exists():
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=LONGMEMEVAL_REPO,
            filename=LONGMEMEVAL_FILENAME,
            repo_type="dataset",
        )
        shutil.copy2(cached, lme_path)

    hotpot_path = output_root / "hotpotqa-source" / "validation.parquet"
    hotpot_path.parent.mkdir(parents=True, exist_ok=True)
    if not hotpot_path.exists():
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=HOTPOTQA_REPO,
            filename=HOTPOTQA_DEV_FILENAME,
            repo_type="dataset",
        )
        shutil.copy2(cached, hotpot_path)

    cl_path = output_root / "clbench" / CLBENCH_FILENAME
    cl_path.parent.mkdir(parents=True, exist_ok=True)
    if not cl_path.exists():
        # load_dataset() on older `datasets` versions treats LICENSE/README as the
        # corpus. Copy the official JSONL from the Hub instead.
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=CLBENCH_REPO, filename=CLBENCH_FILENAME, repo_type="dataset"
        )
        shutil.copy2(cached, cl_path)

    life_path = output_root / "clbench-life" / CLBENCH_LIFE_FILENAME
    life_path.parent.mkdir(parents=True, exist_ok=True)
    if not life_path.exists():
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            repo_id=CLBENCH_LIFE_REPO,
            filename=CLBENCH_LIFE_HUB_FILENAME,
            repo_type="dataset",
        )
        shutil.copy2(cached, life_path)

    beam_path = output_root / "beam/beam.json"
    beam_path.parent.mkdir(parents=True, exist_ok=True)
    if not beam_path.exists():
        from datasets import load_dataset

        rows = []
        for split in ("100K", "500K", "1M"):
            for row in load_dataset("Mohammadta/BEAM", split=split):
                rows.append({**row, "chat_size": split})
        beam_path.write_text(
            json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download the four missing official JSON corpora")
    parser.add_argument("--output-root", type=Path, default=DATA_ROOT / "raw")
    args = parser.parse_args(argv)
    download(args.output_root)


if __name__ == "__main__":
    main()
