# ![MemSeeker — 在回答问题时构建记忆](docs/assets/memseeker.svg)

<p align="center">
  <a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#快速上手"><strong>快速上手</strong></a> &nbsp;·&nbsp;
  <a href="#工作原理">工作原理</a> &nbsp;·&nbsp;
  <a href="#配置模型">配置模型</a> &nbsp;·&nbsp;
  <a href="#论文结果">论文结果</a> &nbsp;·&nbsp;
  <a href="#运行通用评测">运行通用评测</a> &nbsp;·&nbsp;
  <a href="memseeker/README.md">Agent 指南</a>
</p>

**MemSeeker 在回答问题的过程中构建记忆。** 它从对话或文档中检索证据，记下已经确认的事实和仍需查明的问题。回答完成后，有多条原始记录支持的结论会保留下来，供后续问题复用。每条结论都可以追溯到原始证据。

## 快速上手

先用四条消息体验一次本地 BM25 检索。准备好 Python 3.12，在仓库根目录运行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m memseeker.src.demo
```

> **参加灯塔之旅，我们几点在哪里集合？我需要带什么？**

只有 Leo 的消息包含检索词 `lighthouse`，但集合时间、地点和要带的物品都在 Mia 的前后两条消息里。

| 检索位置 | 记录编号 | 对话译文 |
| :--- | :--- | :--- |
| 上一条 | `R1.1` | **Mia** · 8:30 在北入口集合。 |
| **命中** | `R2.1` | **Leo** · 是说**灯塔**之旅吗？ |
| 下一条 | `R3.1` | **Mia** · 对，带上雨衣。 |

这个示例只展示检索结果，无需 API 密钥、模型权重或评测数据。想让 Agent 根据证据作答，请继续看[配置模型](#配置模型)。

<details>
<summary>查看程序实际返回的英文原文</summary>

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

## 工作原理

<p align="center">
  <a href="docs/assets/memseeker-overview.png"><img src="docs/assets/memseeker-overview.png" width="100%" alt="MemSeeker 先检索原始记录与已有结论，再交替搜索和总结，最后将有证据支持的结论写入分层证据树。"></a>
  <br>
  <em>论文方法总览。右侧从上到下展示了首次检索、工作笔记的更新，以及回答后如何保存证据。</em>
</p>

1. **检索证据。** 在通用评测中，MemSeeker 直接用原始问题进行首轮检索，最多取回 8 条原始命中和 8 条来自同一语料先前问题的结论（claim）。Agent 先看到结论，再看到原始记录。
2. **更新笔记。** Agent 把有据可查的事实写入 `Known`，从 `Gaps` 中删去已解决的问题。证据充足时直接回答，否则继续检索。每轮最多并行调用 4 次 `search` 或 `bash`。
3. **复用结论。** 保存一条结论至少需要两条不同的原始记录作为依据。同一条记录的多个分片只算一条。[分层证据树（HET）](memseeker/README.md#cross-question-memory)保存这些结论及其来源，后续问题可以在同一语料中检索它们。

### Agent 能看到什么？

| 层级 | 保存的内容 | 可见阶段 |
| :--- | :--- | :--- |
| **L0** · 工作笔记 | `l0.txt` 中带引用的事实和待查问题 | 搜索、总结 |
| **L1** · 引用证据 | 最多 10 条已引用记录中实际展示过的片段 | 搜索、总结 |
| **L2** · 检索历史 | 请求、执行结果、截断情况和反馈 | 仅搜索 |

本轮检索的完整返回内容仅在本轮总结时可见。每次工具调用独立返回最多 20,000 个字符。[了解上下文隔离机制 →](memseeker/README.md#context-isolation)

### 两种检索模式

| | 记忆模式 | 知识模式 |
| :--- | :--- | :--- |
| **命令行参数** | `--mode memory-mode` | `--mode knowledge-mode` |
| **检索单位** | 单条消息或单步操作，附相邻上下文 | 文档分片 |
| **切片策略** | 不超过 716 tokens 的消息保持完整，更长的消息按目标 512 tokens 动态切分 | 默认目标为每片 1,024 tokens |
| **结论管理** | 有日期时标注提及时间，总结时可以修订 | 保存静态结论 |
| **评测集** | LoCoMo-Refined、LongMemEval、Memora、BEAM、AMA | CL-bench、CL-bench-Life、HotpotQA |

如果想使用自己的数据，可以查看[对话与文档格式](memseeker/README.md#retrieval)和[单题运行示例](memseeker/README.md#indexes-and-running-the-agent)。

## 配置模型

Agent 的只读 Bash 工具依赖 Linux、Bubblewrap（`bwrap`）和 ripgrep（`rg`）。在 Debian 或 Ubuntu 上可以运行 `sudo apt-get install bubblewrap ripgrep` 安装工具。

首次使用时，将[配置模板](.env.example)复制到仓库根目录的 `.env`，再按需填写。Git 会忽略这个文件。

```bash
cp .env.example .env
```

| 服务 | 配置项 | 用途 |
| :--- | :--- | :--- |
| Agent | `MEM_AGENT_LLM`、`MEM_LLM_BASE`、`MEM_API_KEY` | 生成答案 |
| Embedding | `EMBEDDING_MODEL`、`EMBEDDING_BASE`、`EMBEDDING_API_KEY` | 混合检索 |
| Judge | `JUDGE_LLM`、`JUDGE_LLM_BASE`、`JUDGE_API_KEY` | 评测打分 |

要让模型回答灯塔示例，**只需填写 Agent 配置**。接口需要兼容 OpenAI Chat Completions，支持工具调用和低推理强度。以下命令会把示例发送给配置的模型，并把轨迹写入 `cache/demo/run-*/logs/trajectories.jsonl`。

```bash
python -m memseeker.src.demo --answer --env .env
```

## 论文结果

<p align="center">
  <a href="docs/assets/general-performance-vs-cost.png"><img src="docs/assets/general-performance-vs-cost.png" width="90%" alt="论文中 MemSeeker 与十组基线配置的得分和每题 token 用量对比。金色星标位于图的左上方。"></a>
  <br>
  <em>金色星标代表 MemSeeker。位置越靠上，得分越高。越靠左，每题消耗的 token 越少。</em>
</p>

## 运行通用评测

**8 个评测集 · 每组 300 题 · 共 2,400 题**

按[数据准备指南](bench/rebuild/README.md#rebuild)将数据放入 `bench/data/`。仓库提供[固定题目清单](bench/rebuild/general-suite-index.json)，原始数据和向量索引保存在本地。

**核对题单。** 以下命令检查并导出固定题目，不调用模型。

```bash
python -m memseeker.src.general_suite --prepare-only
```

**运行并评分。** 填好三组服务配置后，执行以下命令。此步骤会调用模型 API。运行中断时可重复执行同一命令，从检查点继续。

```bash
python -m memseeker.src.general_suite --env .env
```

不同语料并行处理，同一语料内按题目顺序运行。Agent 与 Judge 共享 40 个并发请求额度，推理强度均为 `low`。每题最多 30 次迭代，搜索和总结各计一次。连续 5 轮检索后 L0 都没有变化时，Agent 会进入回答阶段。

<details>
<summary>查看输出目录、检查点和其他切片选项</summary>

| 路径 | 内容 |
| :--- | :--- |
| `cache/index/` | 可复用的语料索引 |
| `cache/general-suite/questions.full.jsonl` | 按评测顺序排列的固定题单 |
| `cache/general-suite/runs/<benchmark>/logs/trajectories.jsonl` | 每题的工具调用和记忆更新 |
| `cache/general-suite/predictions.jsonl` | 模型回答 |
| `cache/general-suite/scores.full.jsonl` | 最终逐题评分 |
| `cache/general-suite/summary.json` | 汇总结果 |

修改配置时请使用新的输出目录。例如，以下命令将知识模式的切片目标设为 512 tokens，并把对应索引单独保存在 `cache/index-512/`。记忆模式仍使用原索引。

```bash
python -m memseeker.src.general_suite --chunk-target 512 --out cache/general-suite-512 --env .env
```

从旧版本升级时，请重建对话索引以使用消息边界和日期。评测程序会自动重建旧版 AMA 索引。

</details>

---

**仓库导航** &nbsp;·&nbsp; [源码](memseeker/src) &nbsp;·&nbsp; [Agent 指南](memseeker/README.md) &nbsp;·&nbsp; [评测协议](bench/README.md) &nbsp;·&nbsp; [测试](tests)

在 Linux 环境下运行 `python -m pytest -q tests` 执行回归测试。Git 会忽略 `cache/` 中的运行状态和 `experiment/` 中的实验材料。
