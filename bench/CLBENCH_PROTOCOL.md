# CL-bench family retrieval-adaptation protocol

This document freezes the mixedbench protocol for `clbench` and `clbench-life`.
It intentionally distinguishes this retrieval evaluation from Tencent's official
one-shot context-learning leaderboard protocol.

## Common invariants

- The official JSONL files are evaluation-only inputs. They are never used for
  training, fine-tuning, calibration, distillation, parameter updates, or cross-task
  harness adaptation.
- Every retained task is an independent episode. Memory state, retrieval state, and
  generated summaries must not cross episode boundaries, including tasks that share
  an upstream `context_id`.
- The system message is passed directly to answer generation as `system_prompt`; it is
  not used as the search query.
- Only messages before the terminal task become memories. Each non-system turn remains
  a separate ordered memory record with its role, turn index, source fields, and
  timestamp when present.
- Long records are split only by the downstream lossless chunker. The normalized
  adapter does not truncate context.
- Preparation fails if `<|TASK|>` remains in a question or if a question of at least
  32 characters occurs verbatim inside one of its retrieval memories.
- Search receives only the separated task text. It never receives the original
  context-bearing message.

## CL-bench

### Eligibility and normalization

The official first task for a context is normally a two-message conversation:
`system`, then one `user` message containing both context and task with no documented
boundary marker. Guessing the boundary would make the adapter lossy and
dataset-specific, so such rows are excluded from this retrieval track. The adapter
records the exact excluded count as `adaptation.skipped_unsplittable_single_turn`.

A row is retained when either:

1. its terminal message contains `<|TASK|>`, in which case it is split at the
   rightmost delimiter;
   or
2. at least one non-system turn precedes the terminal message, in which case the
   terminal message is the task and all preceding non-system turns are memories.

Each retained task gets episode ID `cl:<task_id>`. `context_id`, category, and
subcategory remain metadata. This prevents the old failure mode in which the first
context-bearing user message was simultaneously indexed as memory and used as the
retrieval query.

### Fixed sampling

- Full: 300 tasks, stratified to 75 from each of the four top-level categories.
- Subset: the first 20 full IDs, ordered round-robin, giving 5 per category.
- Seed: 42 for committed/released `fixed.json`.
- Random runs use the requested seed and the same category-round-robin algorithm.

## CL-bench Life

### Eligibility and normalization

- Single-turn rows must contain the documented boundary semantics:
  `context <|TASK|> task`. The adapter splits on the rightmost delimiter, indexes only
  `context`, and uses only `task` as the question. The rightmost rule handles two
  official rows that also contain a leading delimiter. A missing delimiter is a hard
  error.
- For multi-turn rows, the terminal message is the task. Every earlier non-system turn
  is retained in order as an individual memory record.
- Each of the 405 upstream rows is one independent episode with ID
  `cl-life:<task_id>`; category and subcategory are preserved.

### Fixed sampling

- Full: 300 tasks, exactly 100 from each of the three top-level categories.
- Subset: the first 20 full IDs. Alphabetical category round-robin gives 7 Behavioral
  Records, 7 Communication & Social Interactions, and 6 Fragmented Information &
  Revisions tasks.
- Seed: 42 for committed/released `fixed.json`.
- Random runs use the requested seed and the same category-round-robin algorithm.

## Inference contract

For the AML-style HTTP surface, the harness performs one `POST /add` per independent
episode and searches with the separated question only. The default baseline call is
one `POST /search` with `top_k=10`; systems may perform richer processing internally,
but must return only episode-scoped evidence. Answer generation receives the retrieved
memories, the separated question, and any upstream system prompt.

For MemSeeker experiments, use the prebuilt benchmark indexes and the normal
multi-search/read loop rather than treating the Life tasks as a single top-10 RAG
pass. Keep the agent defaults and retrieval budget fixed across both benchmarks and
report them with results.

## Scoring and reporting

- Judge model and endpoint: the suite-wide `JUDGE_LLM`, `JUDGE_LLM_BASE`, and
  `JUDGE_API_KEY` values from `bench/.env`.
- When `JUDGE_LLM` is `gpt-5.1`, CL-bench sends the official `low` reasoning effort
  and CL-bench Life sends `high`. Other judge models receive no reasoning-effort
  parameter.
- Per-task `score`: binary all-or-nothing. A task scores 1 only when the judge determines
  that every rubric is satisfied; otherwise it scores 0. This matches the official
  one-shot contract shape and stays in `score`. It is not comparable to the official
  leaderboard because the context is retrieved rather than supplied in full.
- Mixed-suite **reporting** for `clbench` and `clbench-life` uses per-requirement
  `rubric_micro` (`reported_score`, per-memory): the pooled yes-rate over every parsed
  requirement. All-or-nothing floors both systems and is kept only as a diagnostic.
- Requirement-level fields:
  - `rubric_micro`: pooled yes-rate over every parsed requirement (逐条).
  - `rubric_macro`: mean of per-task yes-rates, so a long rubric does not dominate.
  - `n_rubrics` / `n_scored_rubric_tasks`: how many checks and tasks entered those
    rates. Judge errors with no parseable status list are excluded from these
    denominators; they still count as 0 on the all-or-nothing `score`.
- Category breakdowns must include the same `score`, `rubric_micro`, and
  `rubric_macro` fields when a status list is available.
- Also report: top-level category, task count, judge errors, answer model, judge
  model, sampling seed/mode, retrieval configuration, and adapter version.
- Mixed-suite aggregation: `macro_score` remains the mean of all-or-nothing task
  scores. `reported_macro_score` means CL family by `rubric_micro` and every other
  bench by `score`. Never merge the two CL-bench-family datasets into one score. Do
  not fold `rubric_micro` into the suite `micro_score`; that field remains the
  question-micro of task scores.

These numbers must be labeled `mixedbench retrieval-adapted`. They are not directly
comparable to the official leaderboard because the upstream benchmark supplies the
entire context one-shot, while this protocol evaluates an external memory-access
interface over a normalized and sampled retrieval corpus.
