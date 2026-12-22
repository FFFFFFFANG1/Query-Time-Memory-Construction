# Small benchmark rebuild indexes

This directory is the version-controlled reconstruction boundary for the benchmark.
It stores no corpus text, embeddings, runtime state, or model outputs.

- `general-suite-index.json` freezes the 300-question full selection and its
  20-question subset for each of the eight general-suite datasets.
- `revisit-suite-index.json` freezes all 505 revisit queries, gold answers,
  query orders, source episode IDs, evidence memory/text IDs, and corpus recipes.
  Ordinary LME/LoCoMo/AMA corpora are addressed by source episode and memory ID.
  Shared Hotpot corpora carry the deterministic packing parameters and selected
  native question IDs needed to recreate their distractor windows.

## 新版 revisit：固定 corpus pool

新版正式协议见 [revisit-pool-v2/EVALUATION.md](revisit-pool-v2/EVALUATION.md)，构造诊断见 [README.zh.md](revisit-pool-v2/README.zh.md)。

- 旧 `revisit-suite-index.json` 保留为原始 54-episode 重建来源；新版以 `revisit-pool-v2/manifest.json` 固定 49 个唯一 corpus、505 道候选题及九条 workload。
- Intensity 是全池 Q=49/98/196；concentration 是固定 Q 下问题在 corpus 之间的集中程度。所有条件保留完整语料池，含零查询 corpus。
- HET 按九条独立历史重新运行；无跨 query 语义状态的方法可在同一构建上回答候选题后重组。旧回答重汇总单独标记，不能冒充新版重跑。
- 每条件 accuracy 为 Q 道题的 judge 均值；tokens/query 为“全池一次构建 + 选中 query 的在线成本”除以 Q。总体默认九条件等权。

下方 materialize 命令重建的是原冻结数据；继续执行 pool-v2 的构造/物化与评测需按新版协议操作。

## Rebuild

Fetch the public data described by each index's `source`/`sources` entries. The
repository downloader handles LongMemEval, LoCoMo, CL-bench, CL-bench-Life, BEAM,
and HotpotQA:

```bash
python -m pip install datasets pyarrow
python -m bench download
```

AMA is the Hugging Face dataset `AMA-bench/AMA-bench`, file
`test/open_end_qa_set.jsonl`; place it at
`bench/data/raw/ama/open_end_qa_set.jsonl`. For Memora, copy the `data/` subtree
of `https://github.com/geniesinc/Memora` to `bench/data/raw/memora/`.

Normalize the sources, then materialize the frozen selection and revisit suite
into a separate directory:

```bash
python -m bench prepare
python bench/build_bench_rebuild_index.py materialize \
  --data-root bench/data \
  --output-root /tmp/memseeker-rebuilt-bench
```

Materialization verifies every revisit corpus's ordered memory IDs and aggregate
text hashes. A changed upstream snapshot, tokenizer, or packing implementation
fails loudly instead of silently producing a different benchmark.

Maintainers can regenerate and check the indexes from the frozen local data:

```bash
python bench/build_bench_rebuild_index.py build
python bench/build_bench_rebuild_index.py verify
```
