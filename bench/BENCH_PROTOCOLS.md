# 七项 mixedbench 评测协议

本文描述本仓库实际执行的协议，而不是各上游项目的 one-shot leaderboard
协议。所有结果必须标记为 `mixedbench retrieval-adapted`，不可直接与上游榜单比较。

## 共同执行流程

1. 每个 episode 的全部 memory 先通过一次 `POST /add` 写入受测记忆系统。若系统在写入时调用 LLM（如 Mem0 / SimpleMem 抽取、摘要），必须在 `/add` 响应里返回 `usage`；该费用按本 episode 入选题数摊到每道题的 ingest 成本。
2. 每道题使用题目原文调用一次 `POST /search`；AML HTTP baseline 默认
   `top_k=10`。检索阶段若还有 LLM（query rewrite 等），同样通过 `/search` 的 `usage` 计入 search 成本。
3. answer model 只看到检索结果和题目并直接作答。检索条数（top-10 vs top-100）会直接反映在 `answer_prompt_tokens` / `answer_total_tokens` 上。当前公共 runner 不自动执行
   多次 search/read loop；CL-bench Life 的聚合型任务建议由 MemSeeker 自身执行多轮
   search/read。
4. 七项评测统一使用 `bench/.env` 中的 `JUDGE_LLM`、`JUDGE_LLM_BASE`、`JUDGE_API_KEY`
   以及 `MEM_AGENT_LLM`、`MEM_LLM_BASE`、`MEM_API_KEY`；不读取进程级 `JUDGE_*` /
   `MEM_*` / `ANSWER_*` 变量。`evaluate` 汇总必须附带 `run_metrics`：headline 的
   LLM calls / tokens 是 ingest + search + answer 之和，并同时汇报 ingest / answer
   分项、平均 retrieved、中位 total tokens 与耗时、整轮墙钟、正常作答。未返回
   `usage` 的输入侧成本记为 0。
5. 固定集由 seed 42 生成：每项 full 300 题、subset 20 题；subset 始终是 full
   的前 20 个 ID。冻结的 Suite 1 是 full 2,100 题、subset 140 题；general
   suite 再加入 300 题单共享 corpus 的 `hotpotqa-shared`，分别为 2,400/160 题。
6. `bench/adapters/` 提供 mem0 与 SimpleMem 的参考 participant 实现：与
   MemSeeker 共用同一套 `MEM_*` 模型和本地 GPU bge-m3，逐 episode 隔离存储，
   并按上述契约回报 ingest / search 的 `usage`。mem0 的 search 不调 LLM，
   SimpleMem 的检索规划会调，二者差异因此可以直接对比。
7. 并行只发生在 episode 之间。`answer --parallel N` 同时跑 N 个 episode，每个
   episode 先用一次 `/add` 写完全部语料，然后逐题 `/search` + 作答；participant
   内部不做 fan-out（mem0 的 add 批次按顺序、SimpleMem 的抽取窗口与检索子查询
   按顺序）。这不是性能取舍：这些系统靠「已经存了什么」来判断新事实是新增、
   更新还是矛盾，同一个 episode 并发写会让后来的纠正变成又一条并存的矛盾事实，
   ingest 未完就检索则是在半份记忆上作答。因此 `--parallel` 同时也是唯一的
   并发上限，对比时所有 participant 必须取同一个值。
8. participant 可选实现 `GET /progress`，回报每个 in-flight episode 的
   `stage` / `unit` / `done` / `total`。仅用于进度显示：不实现只是少显示计数，
   轮询失败一律忽略。

## 一览

| bench | 上游数据/本地 episode 形态 | 每个 episode 的问题 | 本地 QA 方式 | 评分 |
| --- | --- | --- | --- | --- |
| `longmemeval` | 一段跨多个 session 的长对话 haystack | 1 题 | 检索后直接 QA | AML binary：与参考答案比较，`CORRECT/WRONG` |
| `locomo-refined` | 一对说话者的多 session 长对话 | 多题 | 同一对话 memory 上逐题直接 QA | AML binary；多个候选答案取首个公开候选为 canonical reference |
| `clbench` | 一个可无损拆分的 task/history 独立成一个 episode | 1 题 | history 检索 + task 作答 | 对比汇报用逐条 `rubric_micro`（per-memory）；`score` 仍是官方 all-or-nothing |
| `clbench-life` | 一份超长生活记录或多轮历史独立成一个 episode | 1 题 | 记录检索 + 聚合/推理作答 | 与 CL-bench 相同：对比用 `rubric_micro`，all-or-nothing 保留在 `score` |
| `beam` | 一段 100K/500K/1M 长度档位的分批 chat | 20 题 | 同一 chat memory 上逐题直接 QA | 每个 rubric nugget 独立给 0/0.5/1，题分为 nugget 平均值 |
| `ama` | 一条 agent trajectory；每步为 action + observation | 12 题 | 同一 trajectory 上逐题直接 QA | 官方 yes/no judge；正确为 1，否则 0 |
| `memora` | 一个 persona 在 weekly/monthly/quarterly 时间线中的大量会话 session | 15 或 30 题 | 同一 persona 时间线 memory 上逐题直接 QA | 官方 FAMA evaluation questions 逐条 yes/no，题分为通过比例 |

## 各 bench 细则

### Suite 2: `hotpotqa-shared`

- General suite 固定选择 300 个原生 HotpotQA validation query，将每题完整的
  supporting 与 distractor paragraphs 合并、按全文去重到一个共享 corpus；这是
  300-query 条件下最少的 corpus 数。原生 supporting sentence spans 会重映射到
  共享 memory IDs。
- 主评分使用项目定义的 semantic LLM judge：比较 question、reference answer 与
  prediction，输出 `CORRECT/WRONG`。它与 Suite 1 的 AML binary judge 使用同一
  `JUDGE_LLM` endpoint，但为短实体、别名、yes/no 和 multi-hop 简答做了专门约束。
- 官方 normalized EM/precision/recall/F1 同时落盘，仅作为诊断指标，不决定主分。
- 生成题发布前，Pro evidence oracle、LLM judge 正例以及 hard-negative 反例必须全部
  通过；同义改写会在 novelty verification 阶段被拒绝。

### `longmemeval`

- 规范化数据为 500 episodes、23,867 memories、500 questions。
- 每条上游样本的 `haystack_sessions` 保持 session 边界、session ID 和日期；问题日期
  保留在 question metadata。
- 每个 episode 恰好一题，因此 fixed full 是 300 个不同长对话 episode。
- 类别沿用上游 `question_type`：single-session、multi-session、temporal reasoning、
  knowledge update 等。
- Judge 同时看到 question、canonical gold answer、prediction，按 inclusion、
  non-contradiction、时间粒度和列表完整性规则输出二元分数。

### `locomo-refined`

- 规范化数据为 10 episodes、272 个 session memories、1,382 questions。
- 一个 episode 是一对说话者的完整多 session 对话；同一 episode 挂多道 QA，而不是
  为每道题重复一遍长对话。
- fixed full 使用 episode-packed 采样：seed 42 的 300 题来自 2 个 episodes
  （179 + 121），subset 是该顺序的前 20 题。
- 原始证据位置、时间戳和多模态标志保留在 metadata；当前 answer 流程仍是文本检索 QA。
- Judge 使用与 LongMemEval 相同的 AML binary contract。

### `clbench`

- 官方 JSONL 共 1,899 tasks。1,278 个 `system + context/task` 两消息单轮样本没有可靠
  delimiter，无法无损区分 context 与 question，明确排除并记录；其余 621 tasks
  物化为 621 独立 episodes/621 questions。
- 多轮样本取最后一条 message 为 question；此前所有非-system turns 分别成为 memory，
  保留 role、source、timestamp、turn index 等字段。system 内容保留给 answer prompt。
- 每个 task 独立 episode，禁止共享 `context_id` 的 task 互相检索，并校验 question
  不得泄漏进 memories。
- full 按四类各 75 题分层采样；subset 按四类各 5 题。
- Judge 检查所有 rubrics；任一格式、内容、数量或顺序要求不满足即为 0。该
  all-or-nothing 题分仍写入 `score`。混合套件对比时 CL 系列统一用逐条
  `rubric_micro`（`reported_score` / per-memory）。同时汇报 `rubric_macro`
  （每题 yes 比例的均值）。无法解析检查表的 judge error 不进入 micro 分母，但题分仍记 0。
- 当 `JUDGE_LLM` 是 GPT-5.1 时发送官方 `reasoning_effort=low`；其他 judge 不发送该参数。

### `clbench-life`

- 官方 405 tasks 全部物化为 405 独立 episodes/405 questions。
- delimiter 形式使用终端 message 最右侧的 `<|TASK|>` 切开 context 与 task；这覆盖了
  官方数据中两条以额外 delimiter 开头的样本。无 delimiter 的多轮形式取最终
  message 为 question，此前非-system turns 为 memories。
- turn、role、source、timestamp 和边界均保留，并执行与 CL-bench 相同的 episode
  隔离和 question 泄漏校验。
- full 按三类各 100 题分层采样；subset 为 7/7/6。
- Judge 与 CL-bench 相同：`score` 仍是 all-or-nothing；对比汇报用逐条
  `rubric_micro`。当 `JUDGE_LLM` 是 GPT-5.1 时发送官方
  `reasoning_effort=high`，其他 judge 不发送该参数。

### `beam`

- 规范化数据为 90 episodes、790 chat-batch memories、1,800 questions；每个
  episode 固定 20 题。
- chat 保留 batch 边界，覆盖 100K、500K、1M 三个长度 split。
- fixed full 采用 episode-packed 采样，为 15 episodes × 20 questions；十个 probing
  categories 在 full 中各 30 题、subset 中各 2 题。
- Judge 对题目的每个 rubric nugget 独立评估，要求响应题目并按语义而非字面匹配；
  nugget 只能取 0、0.5、1，题分是所有 nugget 的算术平均。

### `ama`

- 规范化数据为 208 episodes、14,944 trajectory-step memories、2,496 questions；
  每个 episode 固定 12 题。
- 每个 memory 对应一步 `Action` + `Observation`，保留 turn index；task、task type、
  domain、success 放在 episode metadata。
- fixed full 为 25 episodes × 12 questions。
- 官方 judge 同时接收 episode metadata、question、reference answer、prediction，按
  factual correctness、completeness、relevance 输出单个 `yes/no`，映射为 1/0。

### `memora`

- 规范化数据为 30 persona-timeline episodes、27,614 session memories、600 questions；
  weekly/monthly episode 各 15 题，quarterly episode 各 30 题。
- 一个 episode 是一个 persona 在一个时间尺度上的完整会话历史；保留 session date、
  session type 以及 operation metadata。
- fixed full 优先完整 episode，实际为 10 个 30 题 episodes；remembering、reasoning、
  recommending 三类各 100，subset 为 7/7/6。
- 每道题携带一组官方 evaluation questions 和期望 yes/no。Judge 不使用单一 gold
  answer，而是逐项检查 prediction；题分为通过项数除以检查项总数，因此允许 `[0,1]`
  内的非二元分数。
