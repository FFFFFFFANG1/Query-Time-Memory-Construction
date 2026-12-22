# MemSeeker

MemSeeker is a strict two-phase memory-retrieval agent. Each round has two steps.

```text
search phase → ephemeral result → summary phase
```

The search phase exposes only `search` and `bash`. The summary phase exposes
`write_file` and `answer`. Up to four independent retrieval calls may
run in parallel. A successful batch costs one iteration and its summary costs one
more. Both normal and forced answers count as summary actions. The last available
summary exposes only `answer`. A budget of 30 allows at most 15 search batches.

## Memory

- L0 is the always-visible structured Markdown workspace file `l0.txt`. It contains
  `# Known` followed by `# Gaps`. Known/gap items use contiguous `1.`, `2.`, `3.`
  numbering that restarts in each section; known items carry child citations such
  as `(R1.1)`. Open gaps are numbered text items such as
  `1. missing premise`. Summary removes resolved gaps.
- L1 holds up to ten cited records in FIFO order. Only exact spans returned in
  labeled raw tool output are visible. Overlapping spans merge. `[…]` marks each
  omission. A claim citation or a transformed aggregate cannot pull in unseen text.
- L2 contains compact `search`/`bash` history. Each item records the iteration,
  tool, query or script, success status, returned-item count, and result IDs newly
  promoted into L0. It contains neither raw returns nor reasoning. Requests retain
  at most their first 100 tokens.

Summary commits use `write_file(path="l0.txt", content=...)` to replace the complete
workspace file.

Retrieval calls take only a query or script. Only L2 tracks
requests, truncation, and summary feedback. If an edit removes all gaps without
answering, the controller restores the initial gap from the question. Individual gaps never
expire. After five consecutive retrieval batches leave both Known and Gaps
unchanged, the next iteration requires an answer using the last batch. Each
batch counts once, including initial retrieval, regardless of parallelism or
retries. A change in either section resets the counter.

L1 and L2 are never model-edited. When `memory_dir` is supplied, the controller
atomically writes `l0.txt`, `l1.json`, and `l2.json` after each summary phase.

## Context isolation

Search requests contain the question, L0, L1, and L2. They never contain a current
or earlier retrieval-result block.

Summary requests contain the question, L0, L1, and only the current retrieval
result. They never contain L2. Each raw tool body has its own 20,000-character
limit, counting labels and separating newlines. The batch has no combined token
cap. The current result expires after summary. Model reasoning is retained only in trajectory logs.

Invalid tool calls receive error feedback and up to two free retries. Executed
retrieval attempts are recorded in L2. A rejected edit leaves L0 and L1 intact
and counts as one unchanged round after retries. Once the agent attempts an
`answer` call, even malformed arguments keep it in answer-only mode. If the
general suite retries that question, it uses the saved summary context and
retains the previous usage. The iteration limit still requires an answer.

## Retrieval

Each dialogue message becomes its own record. Speaker, timestamp and multiline
text stay together. Long messages may span several chunks, but a chunk never
combines messages. For custom input, put one session per line in `corpus.jsonl`.

```json
{"id":"trip","messages":[{"role":"Mia","content":"Meet at 8:30."},{"role":"Leo","content":"For the tour?"}]}
```

For ordinary documents use one `{"id":"note","contents":"..." }` per line.
The loader uses explicit message boundaries. Newlines in plain text do not
create turns. Prepared LoCoMo and LongMemEval sessions carry source offsets.
Each BEAM batch inherits the first user's time_anchor as its calendar date.
The same date applies to both speakers until the next batch. Older BEAM
and Memora data need the original files in `bench/data/raw/` to
restore offsets and BEAM dates during indexing. Freshly prepared data includes them.

Search uses reciprocal rank fusion over BM25 and dense retrieval by default.
Adjacent hits in the same session form a group, ranked by its best hit.
Within each group, every hit retains its `[Match]` label in conversation order.
For a group with a top-five hit, `[Previous]` shows the last chunk of the
preceding turn and `[Next]` shows the first chunk of the following turn.
For example, if R11 and R13 each have two chunks, a hit on R12.2 can show
R11.2, R12.2 and R13.1. Other chunks of R12 appear only if directly retrieved.
A shared chunk appears once, with the higher-ranked group. Different chunks
of a shared turn may appear on opposite sides of two groups.
Labels and blank lines count toward the 20,000-character limit. Context chunks
must fit in full under both that limit and the 20-item cap. Context does not change
the embedding. Bash sees the same child IDs in a read-only `/memory/corpus.txt`.

The first retrieval uses the question directly. It requests eight raw hits and,
when HET is enabled, eight claims from earlier questions in the same corpus.
A claim reference leaves the corresponding raw hit in place. A successful
first retrieval consumes iteration one. A failed attempt falls back to the
ordinary search phase.

The first summary shows `# Initial retrieval results`, with `## Claims` when
available, followed by `## Raw records`. Later searches retain their tool call
headers. Each search record, cited Bash line and L1 excerpt appears in its own
`<raw>...</raw>` block. The tags and XML escapes count toward each tool's
20,000-character limit. Clipping preserves closing tags and records only the
visible source prefix in L1. Indexes and saved excerpts retain the original text.

## Indexes and running the agent

Memory turns use a target of 512 tokens, a soft minimum of 384, a hard
maximum of 716 and no overlap. Turns up to 716 tokens stay intact. Longer
turns split into balanced chunks and retain the same parent ID. Each chunk
gets its own embedding. Ordinary records default to 1,024/768/1,432/0 tokens.
Use `--chunk-target 512` at build and query time for shorter ordinary records.
Vector dimensions stay unchanged. Rebuild older dialogue indexes and use a
fresh run directory when switching chunk policies.

Use the [general suite](../README.md#run-the-general-suite) for the frozen
evaluation. The lower-level commands below build and query one dataset in
a separate workspace. Configure the model and embedding endpoints in `.env`.

```bash
python -m memseeker.src.index_bench --benchmark locomo-refined --env .env \
  --workspace cache/example
python -m memseeker.src.run --input cache/example/questions.jsonl --env .env \
  --out_dir cache/example-run --limit 1 --max-iter 30 --reasoning-effort low \
  --het-retrieval --mode memory-mode
```

The runner discovers `registry.sqlite3` next to the input. For custom data,
pass `--corpus_dir` and a JSONL input with `id` and `question` fields.
Use `--search-mode bm25` for local lexical search. The standalone runner
defaults to 15 iterations and HET disabled. Traces go to
`logs/trajectories.jsonl` under the chosen output directory.

## Cross-question memory

A Hierarchical Evidence Tree (HET) stores claims grounded in at least two
distinct raw records. Two chunks from the same record count once. Only the
latest active version of each claim is eligible for retrieval. Each corpus has
its own history, and only prior questions are visible.

With `--het-retrieval --mode memory-mode`, the summary can cite a retrieved
claim as `(C4)` or correct it with `(R3.1, R9.1, C4-revise)`. A correction
takes effect only if it survives in the final committed state. The old
version remains in the history for causal replay.

A memory claim's `claim_date` is the day it was mentioned or the range from
the first to the last dated reference in its current version. A message's
`created_at` takes precedence over the session date. Missing or unrecognized
dates are skipped. The field is omitted if no dates are available, as in the
current AMA data. The date describes when the sources mentioned a
fact. The underlying event may have occurred earlier. BM25 and embedding
retrieval still rank only the original claim text.

```text
[C4] [2024-03-12 → 2024-05-18]
Alice moved from Boston to Seattle. (R3.1, R9.1)
```
