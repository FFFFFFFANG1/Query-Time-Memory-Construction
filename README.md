# ![MemSeeker — Query-time memory construction](docs/assets/memseeker.svg)

<p align="center">
  <strong>English</strong> &nbsp; / &nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#how-it-works"><strong>How it works</strong></a> &nbsp;·&nbsp;
  <a href="#general-suite">General suite</a> &nbsp;·&nbsp;
  <a href="#how-persistence-helps">How persistence helps</a> &nbsp;·&nbsp;
  <a href="#configure-the-agent">Setup</a> &nbsp;·&nbsp;
  <a href="#run-the-general-suite">Evaluation</a>
</p>

**MemSeeker builds memory as it answers questions.** It searches conversations or documents,
keeps a short list of cited facts and open questions, and saves claims that later questions
can reuse. Each claim points back to the records that support it.

## How it works

**When should an agent build memory, and what should it keep for the next question?**

| Approach | When it builds knowledge | What the next question can use |
| :--- | :--- | :--- |
| Memory as System (MaS) | Extracts and consolidates facts before any question arrives. | A prebuilt store. Details omitted during extraction can be hard to recover. |
| Memory as Agent (MaA, stateless) | Searches raw records and reasons over them for each question. | The raw records. The agent has to reconstruct earlier conclusions. |
| **MemSeeker** | **Uses the question to decide what to search for and record.** | **Raw records and cited claims from previous answers.** |

This is **query-time memory construction (QTMC)**. The agent starts with an empty claim
store. Its working notes guide the current search. After the answer, deterministic rules
turn supported claims and citations into persistent memory without another LLM call.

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

<details>
<summary>Inside the agent · Context layers and retrieval modes</summary>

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

For your own data, see [dialogue and document formats](memseeker/README.md#retrieval)
and [how to run a single question](memseeker/README.md#indexes-and-running-the-agent).

</details>

## General suite

**4 domains · 8 benchmarks · 300 questions each · 2,400 questions over 953 corpora**

| Domain | Benchmarks | Questions |
| :--- | :--- | ---: |
| Conversational and personalized memory | LoCoMo-Refined, LongMemEval, BEAM, Memora | 1,200 |
| Agent trajectory recall | AMA-Bench | 300 |
| Multi-document reasoning | HotpotQA-Shared | 300 |
| Context learning | CL-bench, CL-bench Life | 600 |

Memory stays within a corpus. LongMemEval and both CL benchmarks have one question
per corpus in this selection, so they test search without cross-question reuse.

<p align="center">
  <a href="docs/assets/general-performance-vs-cost.png"><img src="docs/assets/general-performance-vs-cost.png" width="90%" alt="Score versus tokens per query for MemSeeker and ten baseline configurations. A gold star marks MemSeeker near the upper left."></a>
  <br>
  <em>General suite results from the paper. The gold star marks MemSeeker. Higher scores are better, and moving left means fewer tokens per query.</em>
</p>

## How persistence helps

The **MuSiQue ablation** (paper, Table 3) holds the agent fixed and varies access to
the evidence tree. After 105 warm-up questions, the agent answered **145 new questions**
with overlapping evidence. It could reuse earlier facts and search for the missing links.

| MuSiQue B-set | Accuracy ↑ | Needed further search ↓ | Total tokens ↓ |
| :--- | ---: | ---: | ---: |
| Stateless | 71.03% | 81.38% | 3.78M |
| **With persistence** | **77.93%** | **50.34%** | **2.26M** |

Accuracy rose **6.90 percentage points** with **40.2% fewer tokens** on the new questions.
Totals exclude warm-up. Further search means any search after the initial retrieval.

## Configure the agent

Set up a Python 3.12 environment in the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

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

Choose an OpenAI-compatible Chat Completions endpoint that supports tool calling
and low reasoning effort.

## Run the general suite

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
