# ![MemSeeker — 在回答问题时构建记忆](docs/assets/memseeker.svg)

<p align="center">
  <a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#工作原理"><strong>工作原理</strong></a> &nbsp;·&nbsp;
  <a href="#通用评测集">通用评测集</a> &nbsp;·&nbsp;
  <a href="#持久化如何帮助后续问答">持久化的作用</a> &nbsp;·&nbsp;
  <a href="#配置模型">环境配置</a> &nbsp;·&nbsp;
  <a href="#运行通用评测">运行评测</a>
</p>

**MemSeeker 在回答问题的过程中构建记忆。** 它从对话或文档中检索证据，记下已经确认的事实和仍需查明的问题。回答完成后，有多条原始记录支持的结论会保留下来，供后续问题复用。每条结论都可以追溯到原始证据。

## 工作原理

**什么时候构建记忆？答完一道题，哪些信息值得留给下一题？**

| 方法 | 何时构建知识 | 下一题能用什么 |
| :--- | :--- | :--- |
| Memory as System（MaS） | 在问题到来前，从原始记录中提取并整合事实。 | 预先构建的记忆库。只查询记忆库时，很难找回提取阶段遗漏的细节。 |
| Memory as Agent（无状态 MaA） | 每次根据问题搜索原始记录并推理。 | 原始记录。即使两题需要相同证据，Agent 也要重新推导。 |
| **MemSeeker** | **由当前问题决定查什么、记什么。** | **原始记录和先前问答中带引用的结论。** |

这就是**查询时记忆构建（QTMC）**。MemSeeker 从空的结论库开始，搜索时用工作笔记指导下一步。回答完成后，程序按规则将有证据支持的结论及其引用写入长期记忆，无需额外调用大模型。

<p align="center">
  <a href="docs/assets/memseeker-overview.png"><img src="docs/assets/memseeker-overview.png" width="100%" alt="MemSeeker 先检索原始记录与已有结论，再交替搜索和总结，最后将有证据支持的结论写入分层证据树。"></a>
  <br>
  <em>论文方法总览。右侧从上到下展示了首次检索、工作笔记的更新，以及回答后如何保存证据。</em>
</p>

1. **检索证据。** 在通用评测中，MemSeeker 直接用原始问题进行首轮检索，最多取回 8 条原始命中和 8 条来自同一语料先前问题的结论（claim）。Agent 先看到结论，再看到原始记录。
2. **更新笔记。** Agent 把有据可查的事实写入 `Known`，从 `Gaps` 中删去已解决的问题。证据充足时直接回答，否则继续检索。每轮最多并行调用 4 次 `search` 或 `bash`。
3. **复用结论。** 保存一条结论至少需要两条不同的原始记录作为依据。同一条记录的多个分片只算一条。[分层证据树（HET）](memseeker/README.md#cross-question-memory)保存这些结论及其来源，后续问题可以在同一语料中检索它们。

<details>
<summary>展开查看三层上下文与两种检索模式</summary>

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

如果想使用自己的数据，可以查看[对话与文档格式](memseeker/README.md#retrieval)和[单题运行示例](memseeker/README.md#indexes-and-running-the-agent)。

</details>

## 通用评测集

**4 个领域 · 8 个评测集 · 每组 300 题 · 共 2,400 题，覆盖 953 份语料**

| 任务领域 | 评测集 | 题数 |
| :--- | :--- | ---: |
| 对话与个性化记忆 | LoCoMo-Refined、LongMemEval、BEAM、Memora | 1,200 |
| Agent 轨迹回忆 | AMA-Bench | 300 |
| 多文档推理 | HotpotQA-Shared | 300 |
| 上下文学习 | CL-bench、CL-bench Life | 600 |

记忆按语料隔离。当前题单中，LongMemEval 和两个 CL 评测集的每份语料只对应一道题，因此可以检验搜索能力，但没有跨题复用的机会。

<p align="center">
  <a href="docs/assets/general-performance-vs-cost.png"><img src="docs/assets/general-performance-vs-cost.png" width="90%" alt="论文中 MemSeeker 与十组基线配置的得分和每题 token 用量对比。金色星标位于图的左上方。"></a>
  <br>
  <em>论文中的通用评测结果。金色星标代表 MemSeeker。位置越靠上，得分越高。越靠左，每题消耗的 token 越少。</em>
</p>

## 持久化如何帮助后续问答

**MuSiQue 消融实验**（论文表 3）固定 Agent 架构，只改变它能否使用分层证据树。先用 105 道题积累记忆，再用 **145 道证据有重叠的新题**测试。面对新问题，Agent 可以沿用已有结论，把搜索集中在缺失的证据上。

| MuSiQue B 组 | 准确率 ↑ | 需要追加搜索的题目占比 ↓ | 总 token 用量 ↓ |
| :--- | ---: | ---: | ---: |
| 无状态 | 71.03% | 81.38% | 378 万 |
| **启用持久化** | **77.93%** | **50.34%** | **226 万** |

在这 145 道新题上，准确率提高了 **6.90 个百分点**，token 用量减少了 **40.2%**。用量不含预热阶段。追加搜索指首轮检索之后继续发起的搜索。

## 配置模型

使用 Python 3.12，在仓库根目录运行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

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

请选择兼容 OpenAI Chat Completions、支持工具调用和低推理强度的接口。

## 运行通用评测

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
