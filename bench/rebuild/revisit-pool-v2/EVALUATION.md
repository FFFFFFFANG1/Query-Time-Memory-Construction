# Revisit suite v2：固定 corpus pool 评测协议

更新日期：2026-09-14。本文件是新版 revisit 的正式评测协议；[README.zh.md](README.zh.md) 记录构造诊断，模型结果与运行状态另存于 `experiment/`。

## 1. 研究问题与实验单位

固定整个语料池，研究查询量和查询在 corpus 之间的集中程度如何影响成本与准确率：

1. **Intensity / 查询量：** 查询总数增加时，MaS 的全池预构建成本是否被摊薄？
2. **Concentration / 需求集中：** 同样多的问题集中在少数 corpus 时，有多少全池预构建成本没有服务于本批查询？MaS 与 MaA 的相对成本如何变化？
3. 在上述条件下，各方法的准确率与成本权衡如何？

一个条件的实验单位是“完整固定语料池 + 一段全局查询序列”。每个 query 仍对应一个 corpus，记忆状态按 corpus 隔离。

新版 concentration 描述 **corpus 之间的查询分配**，不再是旧版单个 corpus 内 5k 窗口的证据集中度。两者不得混用或直接比较数值。

## 2. 固定语料池与候选题

从旧版全部 low/mid/high intensity 的 54 个 episodes 合并，不限于原来的 high-intensity 行。

- 以 `corpus_sha256` 识别相同的有序原文 corpus，合并为 **49 个唯一 corpus**。
- 保留四个来源：LongMemEval、LoCoMo、AMA、HotpotQA-Shared。
- 共 **505 道候选题、542 个 5k 窗口**。窗口总数是各 corpus 独立切窗后的求和，不等同于精确 token 总数除以 5000。
- 同 corpus 内按标准化题面（casefold、空白合并）去重；当前未删去题目。不做语义去重，不新生成题目，不修改 gold。
- 同题面如果出现不同 gold，构造程序报错，不自动选取版本。
- 每个 corpus 的候选题数为其容量 `capacity`，分配不得超过容量，同一条件内每道题最多使用一次。
- **所有条件均保留同样的 49 个 corpus，包括分配为零题的 corpus。** 不允许按条件临时增删语料池。

题库、原始身份与重建配方见 [manifest.json](manifest.json)，完整分配见 [allocations.csv](allocations.csv)。

## 3. Intensity 定义与取值

令 M=49，Q 为一个条件的查询总数，q_i 为第 i 个 corpus 的查询数。

```text
Q = Σ_i q_i
I_corpus = Q / M
I_5k = Q / 542
```

主要用具体 Q 标记条件：**49、98、196**，对应每 corpus 平均 **1、2、4** 道题。I_5k 仅作辅助尺度。不得套用旧版 I_5k=0.25/1/4 的档位名称。

这些预算是当前选定的构造参数，不是通过模型表现选择出来的最优参数。

## 4. Concentration 定义与构造

给定 Q，p_i=q_i/Q，包含零查询 corpus：

```text
HHI = Σ_i p_i²
C_raw = (M × HHI − 1) / (M − 1)
S = Σ_i q_i²
C_capacity = (S − S_min) / (S_max − S_min)
```

`S_min`、`S_max` 是在以下约束内的最小与最大值：

1. 总题数固定为 Q；
2. 每个 corpus 的题数为整数且不超过候选题容量；
3. **每个来源 benchmark 的题数固定**，同 Q 下三个 concentration 条件完全一致。

benchmark 题数按原 505 道候选题的来源比例，用最大余数法分配：

| Q | AMA | Hotpot | LME | LoCoMo |
|---:|---:|---:|---:|---:|
| 49 | 9 | 12 | 10 | 18 |
| 98 | 18 | 23 | 21 | 36 |
| 196 | 36 | 47 | 42 | 71 |

- **Low C：** 各来源内尽可能均匀分配，实现 S_min。
- **High C：** 各来源内按容量由大到小填充，实现 S_max。
- **Mid C：** 在相同来源内转移题数，用整数局部搜索逼近 C_capacity=0.5；报告实际误差。

**C_capacity=1 不意味着所有题来自同一个 corpus。不同 Q 下相同的相对档位不表示相同 C_raw。** 同时报告 C_raw、C_capacity、活跃 corpus 数、最大 corpus 查询份额和 effective_corpora=1/HHI。

| Q | Low C 活跃 corpus | Mid C | High C |
|---:|---:|---:|---:|
| 49 | 38 | 22 | 5 |
| 98 | 49 | 27 | 8 |
| 196 | 49 | 41 | 14 |

## 5. 选题、顺序与诊断

每个 corpus 的候选题按固定种子、corpus 身份、query ID 的确定性 hash 排序，各条件取所分配数量的题目。选择不读取正确率、token 或任何模型输出。

选定 query 集合后，使用种子 **42** 生成主全局序列；43、44 是可选顺序重复。不同条件及不同顺序各自初始化演化状态。跨 Q 的分配不保证嵌套，更不保证是旧运行的连续前缀。

题型、生成题比例、exact evidence overlap、被查询 corpus 长度未被严格匹配。它们必须随结果一起报告，见 [构造诊断](README.zh.md)。

其中辅助 evidence overlap 使用 corpus 命名空间隔离 atom：

```text
overlap = 1 − 唯一 (corpus_id, atom_id) 数 / 证据 atom 总出现次数
```

每题内部 atom 去重；这是所选题集的标注复用率，不是实测 HET 命中率，也不是主 concentration 指标。

## 6. 公平执行与记忆范围

- 每题向所有方法提供相同的目标 corpus ID，检索和演化记忆都在该 corpus 内。当前协议不研究无路由的全池搜索。
- 全池预构建方法在问题到来前处理全部唯一 corpus，不能提前获知选题、分配或顺序。
- 按需处理方法按自身机制访问 corpus；不强制它们进行语义预构建。
- 同 corpus 的历史 query 可影响 HET；不同 corpus 的状态不得混用。
- 每个条件独立核算全池构建一次。重复顺序也是独立运行口径；即使复用磁盘缓存，冷构建成本仍须保留。
- 原 runner 若只构建有题的 episodes，不能直接用于此协议。必须先加载完整 pool，后执行选定 queries。
- 这比较的是全池提前构建与按需处理；不代表所有 MaS 都必须全池提前构建。首次访问才构建整个 corpus 的 lazy-MaS 是不同的执行策略，应单列。

## 7. 准确率口径及旧记录复用

主准确率为一个条件所选 Q 道题的 judge score 算术平均，另报各 benchmark 的分数。不是旧版的 source-corpus macro。

### 7.1 三种结果来源必须分开标注

| 系统/执行版本 | 实际执行方式 | 九条件的分数来源 | 并行单位 |
|---|---|---|---|
| MemSeeker HET，新版 | 每条件清空演化记忆，按该条件历史重新回答 | 9 条独立 workload，共 1,029 次回答 | corpus；同 corpus 内严格串行 |
| MemR3，新版 30 iterations | 全部 49 corpus 构建一次，回答 505 道候选题一次 | 按各条件的 query ID 选出分数；每条件独立计全池构建成本 | query，当前 8 路 |
| LightMem，新版修正协议 | 全部 49 corpus 完成 extraction/offline update 后，回答候选题一次 | 同一份 canonical corpus memory 上的逐题分数重组 | corpus，当前 8 路；同 corpus 内串行 |
| Stateless、DCI30、Search-R1-dpsk、GrepSeek-trained、Mem0、SimpleMem、A-Mem，以及待替换的旧 MemR3/LightMem | 使用旧 primary 预测与评分 | **旧回答重汇总**，不是新版独立重跑 | 沿用原记录，不能由重汇总推断新并行性能 |

一次回答候选题再重组，仅适用于先前 query 不改变后续回答所用语义状态的方法；不能把这个复用规则推广到所有 MaA/MaS。九条件重用同一题的回答，不等于执行了九次独立随机采样。

旧记录复用必须检查：505 个唯一 query ID、题面一致、合法分数及 judge error；完全相同的重复行只计一次，冲突重复行报错，不选择高分。模型本身的错误回答保留在分母中。API、构建或评分故障必须单独标记并处理，存在缺题或故障的任务不能报告为完成，也不能只对成功子集取平均。

历史重汇总仍有同 corpus 多个预构建版本与查询副作用未完全审计的限制。尤其旧 LightMem/旧 MemR3 不能替代正在补跑的新版本；它们的旧结果只作历史记录。

### 7.2 HET：跨 query 持久化与历史审计

- 当前已完成版本使用 `deepseek-v4-flash`、显式 `max_budget=15`、BGE-M3、seed=42；**不能因为服务器默认值后来改成 30，就把本轮 HET 写成 30。** DCI30 与新版 MemR3 的上限为 30，各方法的 step/iteration 含义也不同；这不是等步数预算对照。
- 复用全部 49 个已经核验原文、chunk 和 embedding 身份的原始索引；复用原始索引不等于继承旧 HET claims。
- 每个条件使用独立 HET root；只可访问同 corpus 中、在该序列里已经完成的前序 query 所沉淀的 claims。使用当前实现的 active claim peaks，不将历史 revision 的保存解释成历史版本检索实验。
- 不同 corpus 可以并行，全局序列在每个 corpus 上的相对顺序必须保留。无跨 corpus 状态，因此不要求把不同 corpus 也串行化。
- 逐条核验 claim provenance：producer trajectory 存在、corpus 相同、producer order 小于当前 order；另检查缺题、重复、检索错误和运行故障。
- 43/44 仅已定义为可选顺序种子，不代表新版已经跑完这些重复；换顺序需要新的独立 HET 历史。

**不能从旧 HET 完整运行任意删题后重组分数。** 被删除的问题可能已影响后续记忆；只有历史完全相同的情形才允许复用。

### 7.3 Scoring 与完成判定

沿用 manifest 中的原始 gold、题型及对应来源的 judge/scoring 规则，不统一换成 exact match，也不修改 gold 来适配模型结果。本轮 HET 使用 `deepseek-v4-pro` judge；复现时记录 judge 模型、endpoint/config 身份和 score contract，改 judge 后不能直接混用旧缓存。查询次数、合法 score、无未解决 judge error 与执行审计均通过后才发布完成结果；judge 开销不计入被测系统的 query cost。

未重新计算新版统计区间；旧版 CI 不可搬用。后续区间应保持同一个原 corpus 的题目及其跨条件出现的相关性，不把 query 执行次数当成独立 corpus 数。

## 8. Cost 口径与当前重构限制

主成本单位为 **LLM input + output tokens**：

```text
B_system = Σ_{全部49个唯一corpus} B_system,corpus
Online_system,condition = Σ_{选中query} (search_tokens + answer_tokens)
Total_system,condition = B_system + Online_system,condition
Tokens/query = Total_system,condition / Q
```

HET 和 Stateless 的在线成本直接取各自逐题 total_tokens；若某格式已混入 ingest 摊销，应先拆分阶段。新版 MemR3/LightMem 从 build-ledger.json 读取 49 个完整构建费用，在线部分取 search_total_tokens + answer_total_tokens；同一个 build 在每个条件独立计一次。失败尝试和诊断调用另记 operational overhead，不将残缺尝试当作有效构建。

MaA 的零 LLM 构建成本不代表索引、embedding 或硬件成本为零。本文不把 token 等同于货币成本或 wall-clock，尤其 GrepSeek 属于不同模型轨道。

不能累加旧记录中已按旧 Q 摊销的 `ingest_total_tokens`。使用 `ingest_episode_total_tokens` 恢复整个 corpus 的构建费用，然后按唯一 corpus 核算。

**以下构建版本限制只针对旧记录的 accounting reconstruction，不适用于新版已固定单一构建的重跑。** 旧四个 MaS 在五个被合并的 LoCoMo corpus 上均有不同的历史构建成本。重构固定选用旧索引中第一个 episode 的构建成本，在线记录仍来自其各自旧版本。因此是 **accounting reconstruction**，不是已验证的单一记忆版本执行。

同时报告各 corpus 可用历史构建版本取最小/最大时的成本范围。该范围仅反映构建费用选择，不覆盖在线回答随记忆版本变化的影响，也不是置信区间。

另报告零查询 corpus 的构建费用及其占全池构建比例。它表示没有服务于当前查询批次的成本，不表示未来永久无用，也不意味着任何替代算法都能直接省下全部这笔费用。

## 9. 对 concentration 求平均的 intensity 曲线

同一 Q 的 low/mid/high C 各自有 Q 次查询执行。当前使用：

```text
Mean_tokens_per_query(Q)
  = Σ_{三个C条件} Total(Q,C) / (3Q)
  = 三个条件 tokens/query 的算术平均
```

每个条件各计一次全池构建。相同题目出现在多个条件时，作为多次实验执行计数；**不是合并去重成一条长序列，也不是将一次构建摊销到 3Q 道题**。如平均准确率，采用同样的执行次数加权口径。

### 跨 intensity 的 concentration 汇总与整体排名

同一 concentration 跨 Q 比较时，同时标明以下两个口径，不能混称为“平均”：

```text
Equal-intensity mean(C) = mean_{Q=49,98,196} metric(Q,C)
Pooled accuracy(C) = Σ_Q correct-score-sum(Q,C) / 343
Pooled tokens/query(C) = Σ_Q Total(Q,C) / 343
```

正文若给出单个总体分数，默认采用 **九个条件等权平均**，使三个 intensity 及三个 concentration 权重相同。另可给出 pooled score，分母为 **1,029 次 workload 中的问题出现**，Q 的权重为 49:98:196；对于候选回答重组，这是带重复权重的统计量，不是 1,029 次新模型调用。必须标明口径，不能为改善排名切换权重。

accuracy 与 tokens/query 都按相同的九条件定义汇总；不继承旧 source-corpus macro 排名，不将案例成功率当成 benchmark 准确率，也不把普通 query 均值的差异当成统计显著性。

## 10. 理论预期与解释边界

设 MaS 固定构建成本为 B，平均在线成本为 s；无跨题状态的 MaA 平均在线成本为 a：

```text
C_MaS(Q) = B/Q + s
C_MaA(Q) = a
Q_cross = B/(a−s), 仅当 a>s
```

- **预期是 intensity 增大使 MaS 每题成本降低**，不是相反。
- 无跨 query 状态的 MaA 在相同查询分布下的期望每题成本近似不变；不同有限选题集不必完全水平。HET 会累积历史记忆，不满足这里的无状态假设，不能预设其每题成本恒定。
- MaS 是否反超取决于在线成本和 Q 范围，不保证对所有 MaA 都存在交点。
- 固定 pool、固定来源题数并未消除具体问题难度、overlap、活跃 corpus 大小等变化。当前结果不能当成 concentration 的纯因果效应，HET 对 stateless 的增量效果需另报逐条件差值和不确定性，不能仅凭总体排名或成功案例认定。
- 旧 gold 的人工校准尚未完成。候选题选择不根据已见到的性能结果调整；如后续改变参数，必须保存新 manifest 版本并披露变化。

## 11. 文件、校验与复现

当前 manifest 内嵌的 `manifest_sha256`：删除该字段后，按 `sort_keys=True, ensure_ascii=False, separators=(",", ":")` 序列化并计算 SHA-256。它不是文件字节 hash，也不是对含 hash 字段的整个 JSON 再求 hash：

```text
6fe101d7650fb5001d6622890bba5e193851ad0abb35bb7d1a20d6b84a9915cc
```

- [构造程序](../../build_revisit_pool.py)
- [构造测试](../../../tests/test_revisit_pool.py)

在仓库根目录运行以下命令，先生成固定清单，再用本地语料构建各条件的输入。

```bash
python -m bench.build_revisit_pool
python -m bench.build_revisit_pool --materialize-from bench/data/controlled-revisit.json
```
