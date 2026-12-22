from __future__ import annotations

from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parent
DATA_ROOT = BENCH_ROOT / "data"

# Suite 1 is the frozen seven-way comparison.  The general suite extends it with
# one 300-query shared-corpus HotpotQA benchmark.
SUITE1_BENCHMARKS = (
    "longmemeval",
    "locomo-refined",
    "clbench",
    "clbench-life",
    "beam",
    "ama",
    "memora",
)
GENERAL_BENCHMARKS = (*SUITE1_BENCHMARKS, "hotpotqa-shared")
BENCHMARKS = GENERAL_BENCHMARKS

# Mixed-suite comparison reports these with rubric_micro (per-requirement /
# per-memory), not the all-or-nothing task score that stays in `score`.
CL_FAMILY = frozenset({"clbench", "clbench-life"})

FORMAT_SIZES = {"full": 300, "subset": 20}
SCHEMA_VERSION = 1
RESULT_LABEL = "mixedbench retrieval-adapted"

OFFICIAL_SOURCES = {
    "longmemeval": "https://github.com/xiaowu0162/LongMemEval",
    "locomo-refined": "https://github.com/mem-eval-suite/LoCoMo_refined",
    "clbench": "https://huggingface.co/datasets/tencent/CL-bench",
    "clbench-life": "https://huggingface.co/datasets/tencent/CL-bench-Life",
    "beam": "https://github.com/mohammadtavakoli78/BEAM",
    "ama": "https://github.com/AMA-Bench/AMA-Bench",
    "memora": "https://github.com/geniesinc/Memora",
    "hotpotqa-source": "https://github.com/hotpotqa/hotpot",
    "hotpotqa-shared": "https://github.com/hotpotqa/hotpot",
}
