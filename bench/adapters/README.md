# Baseline participant adapters

Wraps external memory systems in the bench participant contract (`POST /add`,
`POST /search`) so they can be measured against MemSeeker on the same corpora,
with the same models, and with the same cost accounting.

| Adapter | Upstream | Port | Ingest LLM | Search LLM |
|---|---|---:|---|---|
| `mem0_server.py` | [mem0ai/mem0](https://github.com/mem0ai/mem0) 2.0.19 | 8801 | fact extraction per batch | none (embedding only) |
| `simplemem_server.py` | [aiming-lab/SimpleMem](https://github.com/aiming-lab/SimpleMem) | 8802 | extraction per 40-turn window | retrieval planning + reflection |
| `memr3_server.py` | MemR3 retrieve–reflect–answer (baselines/memr3) | 8803 | embed chunks | generation loop + final answer (returns `answer`) |
| `dci_server.py` | DCI-Agent-Lite bash+read ReAct | 8804 | write files | bash/read loop (returns `answer`) |
| `gam_server.py` | VectorSpaceLab General Agentic Memory | 8805 | MemoryAgent abstracts + independent page indices | ResearchAgent BM25/dense/page-ID loop |
| `grepseek_server.py` | GrepSeek local `rg`/`grep` protocol | 8806 | write one local JSONL corpus | grep loop (returns `answer`) |
| `search_r1_server.py` | Search-R1 local dense-search protocol | 8807 | reuse prebuilt chunk vectors | search/information loop (returns `answer`) |

Both read `bench/.env`: the chat model from `MEM_AGENT_LLM` / `MEM_LLM_BASE` /
`MEM_API_KEY`, and the local GPU bge-m3 replicas from `EMBEDDING_MODEL` /
`EMBEDDING_BASE`. No participant is allowed its own model configuration, so a
score difference is a memory-design difference rather than a model difference.

## One-time setup

Each baseline gets a uv virtualenv **inside its own clone**, so nothing lands in
MemSeeker's `.venv`:

```bash
cd baselines/mem0
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e . fastapi uvicorn
# mem0's default retrieval is dense + BM25 hybrid over lemmatized text, so these
# are required, not optional: without them mem0 silently degrades to dense-only.
uv pip install --python .venv/bin/python fastembed spacy
uv pip install --python .venv/bin/python \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

cd ../SimpleMem
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  openai pydantic lancedb pyarrow tantivy dateparser numpy fastapi uvicorn

cd ../memr3
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt fastapi uvicorn
```

`python -m spacy download` resolves against the wrong interpreter here, hence the
explicit wheel URL. fastembed fetches the `Qdrant/bm25` model from HuggingFace on
first use.

SimpleMem is imported off `PYTHONPATH` rather than installed, which lets us skip
`torch` and `sentence-transformers` entirely: its only use for them is the local
embedding model, and the adapter replaces that with the shared bge-m3 endpoint.

## Running

Start the embedding replicas first, then the adapter:

```bash
BGE_M3_GPUS="1 1" bash memseeker/scripts/launch_bge_m3_4gpu.sh start

bench/adapters/launch.sh mem0 start
bench/adapters/launch.sh simplemem start
bench/adapters/launch.sh memr3 start
bench/adapters/launch.sh dci start
bench/adapters/launch.sh gam start -- --max-iters 30
bench/adapters/launch.sh grepseek start -- --max-turns 30
bench/adapters/launch.sh search-r1 start -- \
  --index-registry cache/index/registry.sqlite3 \
  --max-turns 30 --retrieval-topk 3
bench/adapters/launch.sh mem0 status
bench/adapters/launch.sh mem0 stop
```

`launch.sh` picks the right virtualenv and `PYTHONPATH`. PID and log files default
to `cache/bench-adapters/<adapter>.{pid,log}` (under `/data2` when this repo is
checked out there). Set `BENCH_ADAPTER_RUN_DIR` to override it. Pass adapter flags
after `--`:

```bash
bench/adapters/launch.sh simplemem start -- --retrieval semantic
bench/adapters/launch.sh memr3 start -- --max-iterations 30 --episode-cache 8
bench/adapters/launch.sh dci start -- --max-turns 30 --episode-cache 8
bench/adapters/launch.sh grepseek start -- --max-turns 30 --episode-cache 8
bench/adapters/launch.sh search-r1 start -- --max-turns 30 --episode-cache 8
```

MemR3 uses `baselines/memr3/.venv` and the upstream LangGraph
retrieve–reflect–answer controller. DCI still uses MemSeeker's `.venv`.
MemR3 `/add` embeds token chunks of the flattened episode; `/search`
runs the retrieve–reflect–answer loop for `--max-iterations` generation steps
(shared evaluation default 30) and returns `answer`. DCI `/add` writes `docs/*.txt` plus
`corpus.txt`; `/search` is a bash+read ReAct loop with L3 truncation/compaction
and `--max-turns` (shared evaluation default 30; the paper used 300). Both need a large
`--memory-timeout`, and harness `--top-k` is MemR3's per-round retrieval depth.

GrepSeek reuses the upstream inference prompt, parser, safe shell executor, and
30-step budget, while replacing its served checkpoint with the suite-wide
`MEM_AGENT_LLM`. Search-R1 follows its canonical `<search>` / `<information>` /
`<answer>` loop with dense top-3 retrieval over the same prebuilt BGE-M3 chunks
used by MemSeeker. In the general-suite configuration, two BGE-M3 replicas fit
on one 24 GB RTX 3090; GrepSeek's corpus search is CPU-based.

```bash
python -m bench answer \
  --memory-url http://127.0.0.1:8803 \
  --benchmark locomo-refined --format subset \
  --top-k 5 --parallel 8 --memory-timeout 2400 \
  --output output/memr3/answers.jsonl
```

Then run the benchmark as with any other participant. Ingest and LLM-heavy
retrieval are far slower than an answer call, so raise the participant timeout:

```bash
python -m bench answer \
  --memory-url http://127.0.0.1:8801 \
  --benchmark locomo-refined --format subset \
  --top-k 10 --parallel 8 --memory-timeout 2400 \
  --output output/mem0/answers.jsonl

python -m bench evaluate \
  --answers output/mem0/answers.jsonl \
  --output output/mem0/scores.jsonl \
  --summary output/mem0/summary.json
```

## Parallelism

**Episodes are the only thing that runs concurrently.** `bench answer --parallel N`
keeps `N` episodes in flight; each one ingests its whole corpus with a single
`/add`, and only then answers its questions one at a time. Inside a participant
nothing fans out: mem0 issues its `add()` batches in order, SimpleMem extracts
its windows in order, and MemR3/DCI run their within-query loops sequentially
inside one episode.

That is not a performance choice. Every one of these designs decides what an
incoming fact *means* by looking at what it has already stored — mem0 searches
existing memories and emits ADD or UPDATE, SimpleMem hands each window the
previous window's entries as deduplication context. Ingesting one corpus
concurrently breaks exactly that: two batches that both search before either
writes each see the older store, so a later correction lands as a second,
contradictory fact instead of replacing the first. Answering waits for the whole
corpus for the same reason — a question served mid-ingest is answered from a
partial memory.

Because a participant never fans out, `--parallel` is also the whole concurrency
story: at most `N` chat completions are in flight across the run. Use the same
`--parallel` for every participant being compared, and keep `--episode-cache` at
or above it so a running episode's store is not evicted underneath it:

```bash
bench/adapters/launch.sh mem0      start -- --episode-cache 8
bench/adapters/launch.sh simplemem start -- --episode-cache 8
bench/adapters/launch.sh memr3     start -- --episode-cache 8
bench/adapters/launch.sh dci       start -- --episode-cache 8
bench/adapters/launch.sh gam       start -- --max-iters 30 --episode-cache 8
python -m bench answer --parallel 8 ...   # same for both
```

`--llm-concurrency` and `--embedding-concurrency` remain as backstops on the
shared endpoints; with no internal fan-out left they only matter if set below
`--parallel`, and they should not be, or one participant is throttled and the
other is not.

Usage stays correctly attributed under all of this because each episode owns its
own meter, and requests for one episode are serialized while different episodes
run concurrently.

## Progress

`GET /progress` reports what each episode mid-request is doing:

```json
{"episodes": {"locomo-refined:conv-26": {"stage": "add", "unit": "block", "done": 12, "total": 37}}}
```

The harness polls it once a second, purely for display, and renders one line per
running episode under the bar:

```
answer/subset [██████░░░░░░░░░░░░░░░░░░] 42/140  30.0% |  0.42/s | ETA 12:03 | episodes=6/65
  locomo-refined:conv-26   add     block 12/37
  longmemeval:q_1234       search  q  1/1
  clbench:cl:88            answer  q  3/12
```

Without it, a `/add` is one opaque call that can run for an hour, and a stall
looks the same as progress. The endpoint is advisory: a participant that does not
serve it just shows the stage with no counter, and a failed poll is ignored.

## What gets measured

Every chat completion a participant makes while serving a request is attributed
to that request and returned in its `usage` block, so the harness reports:

- **ingest** — `/add` cost, amortized across the questions selected from that
  episode. This is where mem0's extraction and SimpleMem's window compression
  show up; a system that spends nothing here reports 0.
- **search** — `/search` cost. 0 for mem0, non-trivial for SimpleMem, whose
  method plans and reflects over multiple queries.
- **answer** — the shared answer model, whose prompt size follows directly from
  how many records the participant returned (`mean_retrieved`).

Embedding calls are reported separately as `embedding_usage` and are not folded
into the LLM totals.

## Design notes

- **Episode isolation** — each episode gets its own embedded store on disk
  (Qdrant for mem0, LanceDB for SimpleMem), so no episode can retrieve another's
  memories. Only `--episode-cache` of them stay open at once; the rest are closed
  and reopened from disk on revisit, and an episode serving a request is never
  evicted.
- **Idempotent ingest** — a repeated `/add` for an episode wipes that episode's
  store first. A resumed run therefore neither stacks a second copy of the
  corpus nor under-reports ingest cost.
- **Chunking** — neither baseline chunks its own input, and one memory record can
  hold a whole session or a whole document (BEAM episodes run past 200k
  characters per record). mem0 gets records split at `--chunk-chars` and grouped
  into `add()` batches. SimpleMem gets one record *per line*, because its
  extraction window is measured in turns: 40 paragraph-sized units would make a
  single prompt tens of thousands of characters, far past what upstream tuned it
  for, and `--chunk-chars` only caps a pathologically long line.
- **Output budget** — extraction returns one JSON record per input turn, which
  overruns a typical endpoint default long before the input limit is reached. A
  truncated array is not a partial result: it fails to parse, the window retries
  and then contributes nothing. `--max-output-tokens` is applied to every call a
  participant makes, including the ones that never named a limit.
- **Same input text** — `created_at` is prefixed onto each record exactly as
  MemSeeker sees it, so temporal questions are answerable by every participant.
- **One ingest path per baseline** — SimpleMem switches to its own parallel
  extraction above two windows' worth of dialogue, and the two paths differ in
  more than speed: the sequential one feeds each window the previous window's
  entries as deduplication context. Letting corpus size pick the path would give
  small episodes a different extraction prompt from large ones, so the adapter
  disables parallel processing on the builder and always takes the sequential
  path.

## Caveats

- `top_k` is honored by mem0 exactly. SimpleMem's hybrid retrieval merges
  semantic, keyword, and structured hits, so it can return more than `top_k`;
  that extra context is visible in `mean_retrieved` and in the answer prompt
  tokens rather than being silently truncated. Use `--retrieval semantic` for a
  strict top-k, LLM-free comparison.
- SimpleMem is run with streaming disabled, since only non-streaming responses
  carry a usage block.
- SimpleMem's response parser scans for `{` before `[`, so a model that writes a
  sentence before its JSON array yields the array's first element and the window
  is discarded. The adapter makes that scan follow document order; object-shaped
  responses are unaffected.
- mem0 telemetry is disabled (`MEM0_TELEMETRY=False`).

## Controlled-revisit population caches

Mem0 now reopens a complete population when its corpus/model/configuration
fingerprint matches. `population_cache_reused` distinguishes this from a fresh
build; `actual_population_llm_calls` is zero on reuse, while the main `usage`
retains the original cold-population cost for fair lifecycle comparison.

Additional adapters are `lightmem_server.py` and `amem_server.py`, using their
clones' isolated environments and the same GPU BGE-M3 endpoint. For LME and LoCoMo,
LightMem reconstructs structured user/assistant turns from sanitized source offsets,
preserves speaker and timestamp metadata, and batches only at complete pair boundaries.
AMA and HotpotQA remain on its document path. Extracted source IDs are validated
strictly instead of being attached to the wrong turn. A-MEM uses
upstream note analysis and evolution, isolated persistent Chroma stores, and JSON
schema validation. These are declared retrieval adaptations, not claims of exact
upstream paper reproduction. Each complete population is cached with cold cost.

Run their modules with `PYTHONPATH=baselines/LightMem/src` or
`PYTHONPATH=baselines/A-mem-sys` respectively, using the corresponding clone's
`.venv/bin/python`. Set separate `--storage` paths for distinct configurations.

### Frozen revisit queue

The current revisit services use ports 18801 (Mem0), 18802 (SimpleMem), 18803 (MemR3), 18804
(DCI-30), 18807 (Search-R1-dpsk), 18808 (LightMem), 18809 (A-MEM), and 18806 (trained GrepSeek).
Use each launcher's `*_ADAPTER_PORT` override, `--episode-cache 16`,
`--llm-concurrency 16`, and `--storage experiment/revisit/population/<system>`.
Set `CUDA_VISIBLE_DEVICES=''` on adapters; BGE-M3 runs separately on GPU.
DCI, MemR3, and Search-R1 use a 30-step cap; MemR3 uses `--top-k 5` in the harness.
The two new adapters are available through `launch.sh lightmem` / `launch.sh amem`.

```bash
.venv/bin/python -m bench.revisit_baselines --parallel 16
```

This queue serializes systems, first verifies four complete episodes (30 queries),
then resumes to all 505 queries and judges them. It waits for any existing writer for the same system. Its process lock prevents duplicate
queue writers. `experiment/revisit/baseline-queue-state.json` records completion or
failure. Within-episode population and queries remain serial. Independent single-system
pipelines can overlap via `bench.revisit_one`; the shared API gate limits total
hosted requests regardless of the number of episode workers. Per-system wall times under this shared load are operational measurements,
not isolated throughput comparisons.

The trained GrepSeek track uses the local original checkpoint, its tokenizer,
six assistant turns plus the upstream forced final, no fixed per-turn output
cap, and 2048 tool-output tokens. Start its model server separately;
the adapter takes `--model grepseek-trained --llm-base http://127.0.0.1:18730/v1
--api-key EMPTY --tokenizer-path models/GrepSeek-Qwen3.5-9B-GRPO
--native-tool-roles --max-turns 6 --max-output-tokens 0`. For the launcher, set
`GREPSEEK_ADAPTER_VENV` to the absolute `baselines/grepseek/.venv` path.
This trained model is reported separately from the shared Flash-controller track.

For a shared hosted API account, set `REVISIT_API_GATE` to the same absolute
directory for every adapter. The revisit runner and judge default to
`cache/revisit/api-gate`. Its optional `config.json` controls `max_inflight`
(default 8) and `min_interval_s` (default 0.25); admission uses process-safe file
locks and shares 429 cooldowns. Local embedding and local model URLs bypass it.
A-MEM note timestamps use the source timestamp in the native `YYYYMMDDHHMM`
format, with a fixed 1970 sentinel for missing dates, rather than ingest wall time.
The trained GrepSeek track uses a 16,384-token local context. Its initial
30-turn / 2,048-token-per-turn pilot is retained separately; the native rerun
removes that per-turn cap because upstream documents a training mismatch. Its vLLM overflow retry leaves 128 tokens for chat
template drift. Exhausting the context is recorded as native `context_limit`
with no outer answer fallback; network/server failures still stop the episode.
Full native trajectories are retained under each corpus store's `trajectories/`.
Mem0, LightMem and A-MEM retry malformed extraction JSON/schema up to three
calls using the unchanged prompt. Responses from every attempt are metered.
Exhausted format failures stay explicit and never create a complete population
marker; API exceptions follow their separate transport retry policy.
SimpleMem uses LanceDB native FTS because the installed LanceDB removed the
upstream Tantivy option. Keyword retrieval is verified on both indexed rows and
newly appended rows. Existing stores can add this lexical index without another
LLM/embedding pass. A live-handle check also verifies compatibility with stores
whose population began before this adapter fix.

Failed controlled-revisit population attempts are recorded under the adapter
storage's `_population_failures/` directory, outside corpus directories rebuilt
on retry. These records retain the metered failure cost and do not mark a cache
complete. This logging applies after the updated server is loaded.

SimpleMem explicitly honors native `ENABLE_THINKING=False` on Ark through
`extra_body.thinking.type=disabled`; this setting participates in the population
fingerprint. A live check verified zero reasoning tokens. Earlier unscored
implicit-thinking stores are archived separately and are not reused by this mode.

`REVISIT_PROVIDER_FALLBACK` can point to an explicit routing JSON containing
`primary_base`, `primary_model`, `base_url`, `model`, `credentials_file`,
`api_key_name`, and `journal_dir`. Only a matching primary response with
`finish_reason=content_filter` uses it. The current revisit configuration uses
the same named Flash model on OpenRouter; both calls are metered and every
fallback is journaled with corpus context. No source text is removed.

`python -m bench.revisit_prepopulate --system lightmem --parallel 3` fills
persistent caches for the 50 non-smoke episodes, largest first. The server's
episode lock serializes overlap with harness requests; the harness then reloads
the completed store and its original cold cost. State is persisted per system.
