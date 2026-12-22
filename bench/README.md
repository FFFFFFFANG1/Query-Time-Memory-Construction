# MemSeeker mixed memory bench

This directory provides one AML-style harness for eight textual-memory datasets.
The frozen Suite 1 contains:

`longmemeval`, `locomo-refined`, `clbench`, `clbench-life`, `beam`, `ama`, and
`memora`. The general suite adds `hotpotqa-shared`.

Original LoCoMo is omitted in favor of LoCoMo-Refined. PersonaMem and ScriptMem remain outside this bundle.

## Layout

```text
bench/
├── data/
│   ├── <benchmark>.json   # normalized corpus, episodes, questions and judge metadata
│   ├── fixed.json         # only selected question idx values
│   └── manifest.json      # provenance/counts, not used as evaluation input
├── rebuild/               # small tracked indexes; no corpus text or model output
├── adapters/              # baseline participants (mem0, SimpleMem) on the bench API
├── download.py            # downloads public corpora used by the adapters
├── prepare.py             # official source -> common JSON schema
├── memory_api.py          # /add and /search participant contract
├── runner.py              # answer and evaluate interfaces
└── scoring.py             # unified [0,1] result schema and aggregation
```

All material under `bench/data` is JSON/JSONL. Upstream repositories and their scripts are not retained there.

## Prepare data

Normalized releases under `bench/data` are local and Git-ignored. The small,
version-controlled selections, source locators, frozen revisit queries, and corpus
recipes live in [`rebuild/`](rebuild/). To rebuild the local data, fetch the public
sources described there before normalization:

```bash
python -m pip install datasets pyarrow
python -m bench download
python -m bench prepare --clean-raw
python -m bench sample --write-fixed --seed 42
```

`fixed.json` contains 300 question indices per benchmark for `full`, and a
20-question prefix per benchmark for `subset`. CL-bench and CL-bench Life are
category-stratified across tasks: CL-bench has 75 questions per category, while Life
has 100 per category. Their subset prefixes remain maximally balanced (5/5/5/5 and
7/7/6). Other benchmarks retain episode-packed selection. LongMemEval is 1 question
per haystack, so its 300 items still span 300 episodes.

The resulting sizes are:

- Suite 1 `full`: 300 × 7 = 2,100 questions
- General `full`: 300 × 8 = 2,400 questions
- General `subset`: 20 × 8 = 160 questions

## Headline research protocol

The fixed 2,100-question Suite 1 remains the frozen historical comparison. The
2,400-question general suite extends it with the shared-corpus HotpotQA set.

The pre-declared headline metric is `reported_macro_score`, the mean of the seven
benchmark-level comparison scores. Every benchmark contributes 300 fixed questions.
For the CL-bench family the comparison score is requirement-level `rubric_micro`;
for the other five benchmarks it is the normalized benchmark `score`. All native,
all-or-nothing, per-benchmark, and question-micro scores remain visible as secondary
diagnostics.

CL-bench and CL-bench Life are retrieval adaptations, not the official one-shot
context-learning protocol. Their exact adapter, leakage, sampling, inference, and
judge contracts are specified in [CLBENCH_PROTOCOL.md](CLBENCH_PROTOCOL.md).
The input shape and evaluation contract of every suite member are summarized in
[BENCH_PROTOCOLS.md](BENCH_PROTOCOLS.md).

See the [controlled revisit protocol](REVISIT_POOL_V2_PROTOCOL.md) for the fixed corpus pool.

At runtime, omit `--random` to use `fixed.json`. Add `--random --seed N` to create a
reproducible fresh episode-packed selection. The default `--format all` derives the
subset directly from the full selection, guaranteeing that every subset result can be
reused in full even for random sampling.

## Memory API

Participants implement two HTTP endpoints:

`POST /add`

```json
{
  "episode_id": "beam:beam:1",
  "memories": [{"id": "...", "text": "...", "created_at": "...", "metadata": {}}],
  "metadata": {"benchmark": "beam"}
}
```

`POST /search`

```json
{"episode_id": "beam:beam:1", "query": "...", "top_k": 10}
```

The search response may be a JSON list, `{"memories": [...]}`, or `{"results": [...]}`. Each item may be a string or an object with `text`, `memory`, or `content`. Agent participants (MemR3, DCI) may also set `"answer"`; when that field is present the harness uses it as the prediction and does not run a second answer-model call. Their generation cost belongs in search `usage`.

If the participant uses an LLM while writing memory (Mem0, SimpleMem, and similar) or while searching, that cost **must** be returned as `usage`. Otherwise bench cannot count input-side tokens. For retrieval-only participants, answer-model tokens are counted by the harness, so top-10 vs top-100 retrieval shows up in `answer_prompt_tokens`.

Ready-made participants for mem0, SimpleMem, MemR3, and DCI live in [adapters/](adapters/README.md). They share this suite's models and local bge-m3 endpoint and report ingest and search cost, so their numbers are directly comparable with MemSeeker's.

`POST /add` response:

```json
{
  "ok": true,
  "usage": {
    "n_llm_calls": 8,
    "prompt_tokens": 120000,
    "completion_tokens": 15000,
    "total_tokens": 135000
  }
}
```

`POST /search` response with usage:

```json
{
  "memories": [{"text": "..."}],
  "answer": "optional: agent participants return this and skip the harness answer call",
  "usage": {
    "n_llm_calls": 1,
    "prompt_tokens": 2000,
    "completion_tokens": 80,
    "total_tokens": 2080
  }
}
```

Episode `/add` usage is amortized across the selected questions in that episode. Each answer row stores ingest, search, and answer usage separately; `n_llm_calls` / `prompt_tokens` / `total_tokens` are the sum. Missing `usage` is recorded as zero.

A participant may also serve `GET /progress` to say what each episode mid-request is working on. It is used only to draw the progress display, so it is optional and a failed poll is ignored:

```json
{"episodes": {"beam:beam:1": {"stage": "add", "unit": "block", "done": 12, "total": 37}}}
```

The benchmark controls answer generation and judging, so the participant surface is limited to Add/Search as in AML.

## Run

Copy `bench/.env.example` to `bench/.env` and fill in the judge, agent, and
embedding endpoints. `python -m bench answer`, `python -m bench evaluate`, and
MemSeeker evaluation runs all read this file. Process-level `JUDGE_*` / `MEM_*`
exports are not consulted:

```dotenv
JUDGE_LLM=glm-5.3
JUDGE_LLM_BASE=https://judge.example/v1
JUDGE_API_KEY=...

MEM_AGENT_LLM=deepseek-v4-flash
MEM_LLM_BASE=https://agent.example/v1
MEM_API_KEY=...

EMBEDDING_MODEL=bge-m3
EMBEDDING_LOCAL=true
EMBEDDING_MODEL_PATH=./models/bge-m3-base-en-v1.5.onnx
EMBEDDING_API_KEY=
EMBEDDING_BASE=
```

Then run the two common interfaces:

```bash
python -m bench answer \
  --memory-url http://127.0.0.1:8080 \
  --format all \
  --output results/answers.jsonl \
  --resume \
  --parallel 8

python -m bench evaluate \
  --format all \
  --answers results/answers.jsonl \
  --output results/scores.jsonl \
  --summary results/summary.json \
  --resume \
  --parallel 10
```

`all` runs the 140-question subset first and then continues directly to the
2,100-question full selection. Both phases use the same cumulative JSONL checkpoint.
The full phase recognizes completed work by `(benchmark, idx)`, reuses the 140 subset
rows, and performs only the remaining 1,960 answer or judge calls. The same reuse also
works after restarting the command.

Resume is enabled by default; `--resume` is retained as an explicit/documenting flag.
Use `--overwrite` to intentionally discard an existing checkpoint. Each completed row
is flushed and fsynced. If a process dies during the last write, the next launch
truncates only that malformed final record and resumes from the preceding valid row.
Judge rows containing an error are retried during the next phase or launch rather than
being treated as complete.

`answer --parallel N` keeps `N` episodes in flight, and episodes are the only thing
that runs concurrently: each one ingests its whole corpus with a single `/add`, and
only then answers its questions one at a time. A memory system decides whether an
incoming fact is new, an update, or a contradiction by consulting what it has
already stored, so ingesting one corpus concurrently would let two conflicting facts
both land as new, and answering mid-ingest would answer from a partial memory. See
`bench/adapters/README.md` for what this means per participant.

The terminal displays a live progress bar for each `answer/subset`, `answer/full`,
`evaluate/subset`, and `evaluate/full` phase, including throughput, ETA, reused
rows, and errors. During `answer` each running episode also gets its own line
showing whether it is ingesting, searching, or answering, and which extraction
block or which question it is on:

```
answer/subset [██████░░░░░░░░░░░░░░░░░░] 42/140  30.0% |  0.42/s | ETA 12:03 | episodes=6/65
  locomo-refined:conv-26   add     block 12/37
  longmemeval:q_1234       search  q  1/1
  clbench:cl:88            answer  q  3/12
```

Block counts come from the participant's optional `GET /progress`, polled once a
second; a participant that does not serve it shows the stage without a counter.
Redirected logs receive periodic progress blocks instead of carriage-return
animation.

Cascade evaluation writes:

- `summary.subset.json`: the early 140-question result;
- `summary.full.json`: the final 2,100-question result;
- the requested `summary.json`: the latest completed phase, ending as the full result.

Use `--format subset` or `--format full` only when intentionally running one phase.

Every scored row has the same `score` in `[0,1]`; the summary reports both benchmark-macro and question-micro scores. CL-bench family rows also carry per-requirement `rubric_scores`. Mixed-suite comparison uses `reported_score` = `rubric_micro` (per-memory / pooled requirement yes-rate) for `clbench` and `clbench-life`, and `score` for every other bench. All-or-nothing remains in `score` / `macro_score`; `reported_macro_score` is the comparison macro.
Answer rows, score rows, and summaries all carry
`"result_label": "mixedbench retrieval-adapted"`.

Each `evaluate` summary also carries `run_metrics`. Headline LLM-call and token numbers are the **sum of ingest + search + answer**. The table also prints ingest and answer breakdowns plus `mean_retrieved`, so Mem0-style corpus LLM processing and top-10 vs top-100 answer prompts can be compared directly. Whole-run wall time comes from the answers file's sibling `summary.json` or `*.metrics.json`, and 正常作答 is `n_answered/n_total`. To reprint or compare two runs without judging:

```bash
python -m bench report \
  --answers cache/run-a/predictions.jsonl \
  --compare cache/run-b/predictions.jsonl \
  --baseline-label Off \
  --label On
```

## Evaluation contracts

- LoCoMo-Refined and LongMemEval use AML's binary accuracy contract.
- BEAM uses AML's rubric-nugget scoring contract.
- CL-bench and CL-bench Life keep official all-or-nothing in `score`. Comparison
  tables and `reported_score` use requirement-level `rubric_micro`.
  `rubric_macro` is still recorded. The judge reasoning effort is `low` for CL-bench
  and `high` for Life.
- AMA uses the official AMA yes/no judge prompt.
- Memora uses the official FAMA evaluation-question prompt and averages its checks per task.

Prompt source/version comments live with the constants in `prompts.py`. Dataset source URLs and normalized counts are recorded in `manifest.json`.

## Controlled revisit construction

The second suite reuses normalized Suite-1 corpora and evidence. Construction is
evidence-first and does not call an LLM until corpus and evidence slots are
frozen:

```bash
python -m bench revisit quota \
  --output bench/data/revisit/quota.json

python -m bench revisit plan \
  --quota bench/data/revisit/quota.json \
  --output bench/data/revisit/plan.json \
  --seed 42

python -m bench revisit materialize \
  --plan bench/data/revisit/plan.json \
  --output bench/data/revisit/materialized-plan.json \
  --output-dir bench/data/revisit/assignments \
  --evidence-arity 1 \
  --seed 42
```

`profile` maps native evidence spans to the same approximately 1,024-token raw
nodes used by MemSeeker and to nested evaluator-only evidence atoms. `select`
chooses an original-question subset for a target regime; `assign` creates only
evidence slots for questions that still need to be generated. The current plan
contains 54 episode variants and 505 planned query executions after the one
preregistered Hotpot feasibility expansion. See the root
`bench.md` for metric definitions and the frozen allocation.

Build the nine shared HotpotQA stores after generic materialization:

```bash
python -m bench revisit hotpot-pack \
  --plan bench/data/revisit/materialized-plan.json \
  --output bench/data/revisit/hotpot-materialized-plan.json \
  --output-dir bench/data/revisit/assignments \
  --dataset-output bench/data/hotpotqa-revisit.json \
  --seed 42
```

Generated LME questions use one fixed evidence atom per question by default.
The constructor increases arity only for a mathematically infeasible target,
choosing the smallest arity that enters the frozen tolerance. Exact reuse is
created by reusing assigned atoms across questions; HotpotQA-Shared supplies the
controlled native multi-hop cases.

Only selected AMA source questions are sent through the resumable Flash-select /
Pro-verify evidence annotator:

```bash
python -m bench.annotate_evidence \
  --benchmark ama \
  --selection bench/data/revisit/assignments/ama-evidence-queue.json \
  --output bench/data/evidence/ama-revisit-selected.jsonl \
  --parallel 8
```

Generated slots use a separate resumable Flash-generate / Pro-verify stage. A
small `--limit` run should be reviewed before processing all slots:

```bash
python -m bench revisit-generate \
  --assignment-dir bench/data/revisit/assignments \
  --output bench/data/revisit/generated/lme.jsonl \
  --benchmark lme \
  --parallel 4 \
  --limit 5
```

Use `--dry-run` to count eligible tasks. Assignments outside the declared
concentration/overlap tolerance are skipped unless `--include-review` is given.
Generated items additionally pass the same LLM judging family used for final
evaluation: the independently verified oracle must be judged `CORRECT`, while
the hard negative must be `WRONG`. HotpotQA uses its dedicated semantic judge;
official normalized EM/F1 remains in the log as a diagnostic metric. Every
generated source uses episode-local semantic deduplication by default. BGE-M3
retrieves query pairs above `--dedup-threshold` (default `0.75`), then the shared
judge decides `DUPLICATE` or `DISTINCT`; embeddings never reject an item by
themselves. Rejected and unresolved slots enter another batch generation round
with the same frozen evidence. Duplicate candidates and their conflicting
queries are retained as negative few-shot examples for subsequent rounds. Use
`--no-semantic-dedup` only for diagnostics.

If repeated failures show that an evidence atom has too little information to
support another distinct query, use the constrained repair stage:

```bash
python -m bench revisit-repair-evidence \
  --assignment-dir bench/data/revisit/assignments \
  --generated bench/data/revisit/generated/lme.jsonl \
  --benchmark lme \
  --min-failures 3
```

The repair swaps in an unused information-rich atom from the same 5k window. If
the old atom is shared, its whole reuse group is replaced together. Evidence
revisions invalidate only affected checkpoints, and the constructor asserts that
concentration and exact-overlap remain numerically unchanged.

After every generated slot has a latest `verified` checkpoint, merge the
variants into the frozen scaffold without changing its evidence references:

```bash
python -m bench revisit-merge \
  --assignment-dir bench/data/revisit/assignments \
  --generated bench/data/revisit/generated/hotpot.jsonl \
  --dataset-input bench/data/hotpotqa-revisit.json \
  --output bench/data/hotpotqa-revisit.json \
  --benchmark hotpot

python -m bench revisit-build \
  --plan bench/data/revisit/suite-materialized-plan.json \
  --assignment-dir bench/data/revisit/assignments \
  --generated-dir bench/data/revisit/generated \
  --hotpot bench/data/hotpotqa-revisit.json \
  --output bench/data/controlled-revisit.json \
  --split-output-dir bench/data \
  --final-plan-output bench/data/revisit/final-plan.json
```

## Verify

```bash
python -m bench --help
python -m json.tool bench/data/manifest.json >/dev/null
```

## Running the frozen controlled-revisit release

`controlled-revisit.json` is the evaluation input for the 54 episodes / 505
queries. Its Hotpot split is `hotpotqa-revisit.json`; `hotpotqa-shared.json` is a
separate general-suite dataset and must not be used to rebuild the revisit suite.
When invoking `revisit-build`, pass `--hotpot bench/data/hotpotqa-revisit.json`.

Build or validate the reusable GPU corpus cache:

```bash
.venv/bin/python -m memseeker.src.index_bench \
  --benchmark controlled-revisit --workspace cache/revisit/index \
  --questions-output cache/revisit/primary.jsonl --parallel 2 \
  --embedding-model bge-m3 --embedding-batch-size 8 \
  --embedding-base-urls http://127.0.0.1:18080/v1,http://127.0.0.1:18081/v1
```

The cache validates corpus contents and model identity, reuses identical source
corpora across variants, and preserves separate episode identities for HET state.
`--query-order robustness_seed_43` or `robustness_seed_44` exports another frozen
order without embedding the corpus again. Use a different questions output for
each order; preserve each ordered input during resume.

```bash
.venv/bin/python -m memseeker.src.run \
  --input cache/revisit/primary.jsonl \
  --index-registry cache/revisit/index/registry.sqlite3 \
  --out_dir experiment/revisit/primary/het --het-retrieval --parallel 16 --resume \
  --embedding-model bge-m3 --embedding-batch-size 8 \
  --embedding-base-urls http://127.0.0.1:18080/v1,http://127.0.0.1:18081/v1

.venv/bin/python -m bench evaluate \
  --benchmark controlled-revisit --format full \
  --answers experiment/revisit/primary/het/predictions.jsonl \
  --output experiment/revisit/primary/het/scores.jsonl \
  --summary experiment/revisit/primary/het/scores-summary.json --parallel 16
```

For the stateless control, use a separate output directory and
`--no-het-retrieval`. Generic HTTP participants use `bench answer --benchmark
controlled-revisit --format full`. `--format subset` selects one complete episode
per source (30 queries); `--episode ID` selects explicit complete episodes.
`--format all` runs the frozen full stream directly, with no 20/300 sampling.
Evaluator-only episode metadata is excluded from participant `/add` requests.

Install `matplotlib` to generate comparison plots. Scores include `revisit` episode/source macros, source-cluster bootstrap intervals,
and the 3×3 grid. Compare paired outputs using `bench/report_revisit.py`.

The resumable MemSeeker queue waits for an already-running primary experiment,
then audits, judges, plots, and runs the two robustness orders:

```bash
.venv/bin/python -m bench.revisit_experiments \
  --orders primary robustness_seed_43 robustness_seed_44 --parallel 16
```

Queue state is saved to `experiment/revisit/queue-state.json`. API/network failures
remain resumable; ordinary agent tool-format failures remain recorded zero-score
outcomes. No completed question is selectively rerun to improve its score.

The native failure sentinel `[NO_ANSWER]` remains in the score/cost denominator,
but is not counted as a normally answered question in `run_metrics.n_answered`.

`python -m bench.revisit_one --system lightmem --parallel 8` runs one participant
through complete-episode smoke, full evaluation, and cached scoring. Its state
is `experiment/revisit/lightmem-live-queue-state.json`. Revisit answer/score files use
process locks; judges wait before reading a checkpoint that is still being
written. Shared API concurrency is controlled separately by the gate config.

Revisit score rows carry a `score_contract` covering question/gold metadata, judge
identity/endpoint, and scoring/prompt/client code. A mismatching or missing contract
requires fresh judging; matching corpus indexes remain reusable. The current frozen
run's legacy scores were explicitly backfilled after verifying their questions,
judge identity and predictions (`infrastructure/score-contract-backfill.json`).
