# ![MemSeeker — Query-time memory construction](docs/assets/memseeker.svg)

<p align="center">
  <strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#run-the-demo"><strong>Quick start</strong></a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#configure-the-agent">Configuration</a> &nbsp;·&nbsp;
  <a href="#results-from-the-paper">Paper results</a> &nbsp;·&nbsp;
  <a href="#run-the-general-suite">Evaluation</a> &nbsp;·&nbsp;
  <a href="memseeker/README.md">Agent guide</a>
</p>

**MemSeeker builds memory as it answers questions.** It searches conversations or documents,
keeps a short list of cited facts and open questions, and saves claims that later questions
can reuse. Each claim points back to the records that support it.

## Run the demo

Start with four messages and a local BM25 search. You only need Python 3.12 and the
packages below. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m memseeker.src.demo
```

> **Where and when do we meet for the lighthouse tour? What should I bring?**

Only Leo's message matches `lighthouse`. The two messages around it contain the answer.

| Retrieved turn | Source | Conversation |
| :--- | :--- | :--- |
| Previous | `R1.1` | **Mia** · Meet at the north entrance at 8:30. |
| **Match** | `R2.1` | **Leo** · For the **lighthouse** tour? |
| Next | `R3.1` | **Mia** · Yes, bring a raincoat. |

The demo stops at retrieval. It needs no API key, model weights, or benchmark data.
To generate an answer, [configure the agent](#configure-the-agent).

<details>
<summary>See the exact retrieval output</summary>

```text
<raw>
[Previous] [R1.1] Mia: Meet at the north entrance at 8:30.
</raw>
<raw>
[Match] [R2.1] Leo: For the lighthouse tour?
</raw>
<raw>
[Next] [R3.1] Mia: Yes, bring a raincoat.
</raw>
```

</details>

## How it works

<p align="center">
  <a href="docs/assets/memseeker-overview.png"><img src="docs/assets/memseeker-overview.png" width="100%" alt="MemSeeker retrieves records and prior claims, updates working notes during search, and stores supported claims in an evidence tree after answering."></a>
  <br>
  <em>MemSeeker overview from the paper. Follow a question from the first retrieval to the evidence tree.</em>
</p>

1. **Retrieve.** The general suite starts with the original question. It retrieves up to
   eight raw hits and eight claims from earlier questions in the same corpus. It presents
   claims first, followed by the raw evidence.
2. **Summarize.** The agent records supported facts under `Known` and removes resolved
   items from `Gaps`. It can answer immediately or search again using up to four parallel
   calls to `search` and `bash`.
3. **Reuse.** A claim needs citations to at least two distinct parent records. Two chunks
   of one record count once. The [Hierarchical Evidence Tree](memseeker/README.md#cross-question-memory)
   keeps these claims available to later questions in that corpus.

### What stays in context?

| Layer | What it contains | When the agent sees it |
| :--- | :--- | :--- |
| **L0** · Working notes | Cited facts and open gaps in `l0.txt` | Search and summary |
| **L1** · Evidence | Visible excerpts from up to ten cited records | Search and summary |
| **L2** · Search history | Requests, outcomes, truncation and feedback | Search only |

The full retrieval result is visible only during the current summary. Each tool call
returns up to 20,000 characters. [Read about context isolation →](memseeker/README.md#context-isolation)

### Two retrieval modes

| | Memory mode | Knowledge mode |
| :--- | :--- | :--- |
| **CLI** | `--mode memory-mode` | `--mode knowledge-mode` |
| **Retrieval unit** | One message or agent step, with neighboring context | A document chunk |
| **Chunking** | Turns up to 716 tokens stay intact. Longer turns target 512 tokens per chunk. | 1,024 tokens per chunk by default |
| **Claims** | Mention dates when available. Summary can revise a claim. | Static claims |
| **Benchmarks** | LoCoMo-Refined, LongMemEval, Memora, BEAM, AMA | CL-bench, CL-bench-Life, HotpotQA |

For your own data, see [dialogue and document formats](memseeker/README.md#retrieval)
and [how to run a single question](memseeker/README.md#indexes-and-running-the-agent).

## Configure the agent

Use Linux with Bubblewrap (`bwrap`) and ripgrep (`rg`) for the agent's read-only Bash tool.
On Debian or Ubuntu, install them with `sudo apt-get install bubblewrap ripgrep`.

Copy the [environment template](.env.example) once and fill in the sections you need.
Keep your credentials in the Git-ignored `.env` file.

```bash
cp .env.example .env
```

| Service | Settings | Required for |
| :--- | :--- | :--- |
| Agent | `MEM_AGENT_LLM`, `MEM_LLM_BASE`, `MEM_API_KEY` | Generated answers |
| Embeddings | `EMBEDDING_MODEL`, `EMBEDDING_BASE`, `EMBEDDING_API_KEY` | Hybrid search |
| Judge | `JUDGE_LLM`, `JUDGE_LLM_BASE`, `JUDGE_API_KEY` | Benchmark scoring |

For the lighthouse demo, fill in **only the agent settings**. Choose an OpenAI-compatible
Chat Completions endpoint that supports tool calling and low reasoning effort.
This command sends the example to the configured model and writes the trace to
`cache/demo/run-*/logs/trajectories.jsonl`.

```bash
python -m memseeker.src.demo --answer --env .env
```

## Results from the paper

<p align="center">
  <a href="docs/assets/general-performance-vs-cost.png"><img src="docs/assets/general-performance-vs-cost.png" width="90%" alt="Score versus tokens per query for MemSeeker and ten baseline configurations. A gold star marks MemSeeker near the upper left."></a>
  <br>
  <em>The gold star marks MemSeeker. Higher scores are better, and moving left means fewer tokens per query.</em>
</p>

## Run the general suite

**8 benchmarks · 300 questions each · 2,400 questions total**

Follow the [data preparation guide](bench/rebuild/README.md#rebuild) to populate
`bench/data/`. The repository includes the [frozen question IDs](bench/rebuild/general-suite-index.json).
The source datasets and embeddings stay local.

**Check the selection** without making model calls.

```bash
python -m memseeker.src.general_suite --prepare-only
```

**Run and score** after configuring all three services. This step makes API calls.
Repeat the same command to resume an interrupted run.

```bash
python -m memseeker.src.general_suite --env .env
```

The suite runs independent corpora in parallel and preserves question order within
each corpus. The agent and judge share a limit of 40 concurrent LLM requests and
use low reasoning effort. Each question has a budget of 30 iterations, including
summaries. Five consecutive retrieval batches with unchanged L0 trigger an answer.

<details>
<summary>Outputs, checkpoints and alternative chunk sizes</summary>

| Path | Contents |
| :--- | :--- |
| `cache/index/` | Reusable corpus indexes |
| `cache/general-suite/questions.full.jsonl` | Frozen questions in evaluation order |
| `cache/general-suite/runs/<benchmark>/logs/trajectories.jsonl` | Per-question tool calls and memory updates |
| `cache/general-suite/predictions.jsonl` | Completed answers |
| `cache/general-suite/scores.full.jsonl` | Final per-question scores |
| `cache/general-suite/summary.json` | Aggregate results |

Use a fresh output directory when changing settings. To try a 512-token target
for knowledge records, run the command below. Knowledge indexes go to
`cache/index-512/`. Memory benchmarks keep their standard indexes.

```bash
python -m memseeker.src.general_suite --chunk-target 512 --out cache/general-suite-512 --env .env
```

When upgrading an older checkout, rebuild dialogue indexes to pick up turn boundaries
and dates. The suite rebuilds older AMA indexes automatically.

</details>

---

**Explore the repository** &nbsp;·&nbsp; [Source](memseeker/src) &nbsp;·&nbsp; [Agent guide](memseeker/README.md) &nbsp;·&nbsp; [Benchmark protocols](bench/README.md) &nbsp;·&nbsp; [Tests](tests)

Run `python -m pytest -q tests` for the regression suite. Git ignores local run state
under `cache/` and research artifacts under `experiment/`.
