# Revisit pool v2 构造报告

正式评测协议见 [EVALUATION.md](EVALUATION.md)。本文件由构造程序生成，仅报告构造与诊断；执行版本、评分和成本汇总以正式协议为准。

固定 49 个 corpus，505 道候选题，542 个 5k 窗口。
主实验 9 个条件；本构造程序不执行模型。每个条件均包含完整语料池，零查询 corpus 也计入全库预构建成本。

## 指标与构造

Intensity 直接报告总题数 Q，另报 Q/49 和 Q/总窗口数；不沿用旧版 intensity 标签。默认 Q=49/98/196 对应每 corpus 平均 1/2/4 题，是可修改的构造预算，不是实验测得的最佳档位。
Concentration 在 corpus 题数上定义。原始 C=(M·Σ(qᵢ/Q)²−1)/(M−1)。
容量归一化 C*=(Σqᵢ²−Smin)/(Smax−Smin)，Smin/Smax 在固定 Q、每 corpus 容量及 benchmark 题数约束下求得。
Low/high 为可行端点；mid 用整数局部搜索逼近两端中点。C*=1 不表示所有题来自一个 corpus，不同 Q 的 C* 不能等同于相同绝对集中度。
各 Q 的 benchmark 题数按候选题比例用最大余数法确定；同 Q 的三个 C 条件严格一致。
候选题按 corpus 内标准化题面去重；不做语义去重，不修改题目或 gold。题目排序只依赖固定随机种子和身份。

| 条件 | Q | 活跃 corpus | 零查询 corpus | 原始 C | C* | 最大份额 | overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| q49-clow | 49 | 38 | 11 | 0.0094 | 0.0000 | 0.041 | 0.000 |
| q49-cmid | 49 | 22 | 27 | 0.1284 | 0.4982 | 0.265 | 0.108 |
| q49-chigh | 49 | 5 | 44 | 0.2483 | 1.0000 | 0.367 | 0.349 |
| q98-clow | 98 | 49 | 0 | 0.0057 | 0.0000 | 0.041 | 0.041 |
| q98-cmid | 98 | 27 | 22 | 0.0789 | 0.5007 | 0.204 | 0.151 |
| q98-chigh | 98 | 8 | 41 | 0.1518 | 1.0000 | 0.255 | 0.300 |
| q196-clow | 196 | 49 | 0 | 0.0055 | 0.0000 | 0.041 | 0.103 |
| q196-cmid | 196 | 41 | 8 | 0.0395 | 0.4996 | 0.128 | 0.161 |
| q196-chigh | 196 | 14 | 35 | 0.0737 | 1.0000 | 0.128 | 0.234 |

## 选题构成诊断

| 条件 | AMA / Hotpot / LME / LoCoMo 题数 | 生成题比例 | 题型 TV 距离（相对同 Q 的 low C） |
|---|---|---:|---:|
| q49-clow | 9 / 12 / 10 / 18 | 0.633 | 0.000 |
| q49-cmid | 9 / 12 / 10 / 18 | 0.633 | 0.143 |
| q49-chigh | 9 / 12 / 10 / 18 | 0.878 | 0.327 |
| q98-clow | 18 / 23 / 21 / 36 | 0.673 | 0.000 |
| q98-cmid | 18 / 23 / 21 / 36 | 0.684 | 0.122 |
| q98-chigh | 18 / 23 / 21 / 36 | 0.867 | 0.245 |
| q196-clow | 36 / 47 / 42 / 71 | 0.658 | 0.000 |
| q196-cmid | 36 / 47 / 42 / 71 | 0.699 | 0.066 |
| q196-chigh | 36 / 47 / 42 / 71 | 0.673 | 0.117 |

类别标签为原始数据集类别，不是经过人工校准的难度。TV=0 表示题型计数完全一致；当前未约束它为零。

## 固定语料池

| Corpus | 来源 | 窗口数 | 候选题容量 |
|---|---|---:|---:|
| 100 | ama | 2 | 8 |
| 101 | ama | 2 | 8 |
| 102 | ama | 2 | 8 |
| 142 | ama | 18 | 4 |
| 149 | ama | 17 | 4 |
| 150 | ama | 14 | 4 |
| 155 | ama | 16 | 4 |
| 158 | ama | 16 | 4 |
| 159 | ama | 16 | 4 |
| 16 | ama | 5 | 5 |
| 180 | ama | 5 | 5 |
| 181 | ama | 5 | 5 |
| 201 | ama | 5 | 5 |
| 21 | ama | 5 | 5 |
| 22 | ama | 5 | 5 |
| 66 | ama | 21 | 5 |
| 67 | ama | 21 | 5 |
| 80 | ama | 21 | 5 |
| hotpot-shared-023 | hotpot | 16 | 16 |
| hotpot-shared-029 | hotpot | 4 | 4 |
| hotpot-shared-035 | hotpot | 4 | 4 |
| hotpot-shared-040 | hotpot | 4 | 16 |
| hotpot-shared-041 | hotpot | 4 | 16 |
| hotpot-shared-046 | hotpot | 4 | 16 |
| hotpot-shared-047 | hotpot | 4 | 16 |
| hotpot-shared-052 | hotpot | 4 | 16 |
| hotpot-shared-053 | hotpot | 4 | 16 |
| 001be529 | lme | 21 | 5 |
| 01493427 | lme | 21 | 5 |
| 06878be2 | lme | 21 | 5 |
| 06f04340 | lme | 21 | 5 |
| 07741c44 | lme | 21 | 5 |
| 07741c45 | lme | 21 | 5 |
| 078150f1 | lme | 21 | 5 |
| 07b6f563 | lme | 21 | 5 |
| 0862e8bf | lme | 21 | 5 |
| 0862e8bf_abs | lme | 21 | 21 |
| 08e075c7 | lme | 21 | 21 |
| 08f4fc43 | lme | 21 | 21 |
| conv-26 | locomo | 4 | 20 |
| conv-30 | locomo | 3 | 24 |
| conv-41 | locomo | 5 | 25 |
| conv-42 | locomo | 5 | 25 |
| conv-43 | locomo | 5 | 5 |
| conv-44 | locomo | 5 | 5 |
| conv-47 | locomo | 5 | 20 |
| conv-48 | locomo | 5 | 20 |
| conv-49 | locomo | 4 | 20 |
| conv-50 | locomo | 5 | 20 |

## 解释边界及执行

- 这是固定全库上的查询需求集中实验，不是旧版 corpus 内证据窗口实验。
- 固定 benchmark 题数减少来源混杂，但具体题目难度、题型、生成题比例、证据 overlap 和被访问 corpus 长度仍会变化；manifest 保留诊断统计，不能宣称纯因果效应。
- 高集中度优先填满容量较大的 corpus，容量和内容存在关联；不代表所有潜在热点的平均效果。
- Corpus ID 路由对所有方法一致。不同 corpus 的 HET 隔离；各条件/顺序从空演化状态开始。
- 预构建无权知道后续题目和分配。全池唯一 corpus 的构建成本每个条件计一次；磁盘缓存复用不能将冷启动成本归零。
- 物化需原冻结 controlled-revisit.json。HET 按各条件独立历史执行；MemR3/LightMem 的候选题运行先构建全部 49 个 corpus，再回答并重组。旧 runner 若只遍历有题 episode，会漏算空闲 corpus，不能直接使用。
- 构造验证不等于模型性能验证；结果状态与表格见正式协议链接，旧 gold 的校准问题仍然保留。

## 复现与物化

```bash
python bench/build_revisit_pool.py
python bench/build_revisit_pool.py --materialize-from /path/to/controlled-revisit.json
```

物化会在输出目录下的 materialized/ 生成完整 corpus-pool.json 和九个条件文件。先全池构建，再按条件 query_orders 执行；不能把未查询 corpus 过滤掉。
三个顺序种子为 42/43/44，42 为主顺序，其余可选。分配在顺序重复间不变。
不同 Q 的候选排序一致，但分配不保证嵌套，不能任意复用先前有状态执行结果。
