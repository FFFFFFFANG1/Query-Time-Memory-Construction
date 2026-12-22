#!/usr/bin/env python3
"""Build a fixed-pool workload manifest without model calls or corpus text.

Concentration is over corpus query counts, NOT the old evidence-window metric.
All selection uses input metadata only, never scores or execution cost.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def write(path, x):
    path.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def ss(a):
    return sum(v * v for v in a)


def endpoints(caps, n):
    if not 0 <= n <= sum(caps):
        raise ValueError("query budget exceeds capacity")
    low = [0] * len(caps)
    for _ in range(n):
        j = min((j for j in range(len(caps)) if low[j] < caps[j]),
                key=lambda j: (low[j], j))
        low[j] += 1
    high = [0] * len(caps)
    remain = n
    for j in sorted(range(len(caps)), key=lambda j: (-caps[j], j)):
        high[j] = min(remain, caps[j])
        remain -= high[j]
    return low, high


def source_budgets(capacities, n):
    total = sum(capacities.values())
    result = {s: n * c // total for s, c in capacities.items()}
    for s in sorted(capacities, key=lambda s: (-(n * capacities[s] % total), s))[:n - sum(result.values())]:
        result[s] += 1
    return result


def midpoint(low, high, caps, sources):
    """Greedy integer search, with exact endpoints and explicit residual error."""
    target = (ss(low) + ss(high)) / 2
    candidates = []
    for initial in (low, high):
        a = initial[:]
        while True:
            current = ss(a)
            best = (abs(current - target), None)
            for i in range(len(a)):
                if not a[i]:
                    continue
                for j in range(len(a)):
                    if i == j or sources[i] != sources[j] or a[j] == caps[j]:
                        continue
                    error = abs(current + 2 * (a[j] - a[i] + 1) - target)
                    if error < best[0]:
                        best = (error, (i, j))
            if best[1] is None:
                break
            i, j = best[1]
            a[i] -= 1
            a[j] += 1
        candidates.append(a)
    return min(candidates, key=lambda a: abs(ss(a) - target))


def build(index, mapping, budgets, seed):
    if index['index_sha256'] != mapping['source_index_sha256']:
        raise ValueError('source index hash mismatch')
    maps = {e['episode_id']: e for e in mapping['episodes']}
    groups = collections.defaultdict(list)
    for e in index['episode_index']:
        groups[e['corpus_sha256']].append(e)
    pool = []
    duplicates = []
    for fingerprint, episodes in sorted(groups.items()):
        e = episodes[0]
        windows = e['metadata']['realized']['windows']
        atoms, queries, seen = {}, [], {}
        for old in episodes:
            m = maps[old['episode_id']]
            if m['corpus_sha256'] != fingerprint or m['num_windows'] != windows or m['window_tokens'] != 5000:
                raise ValueError('corpus mapping mismatch')
            for atom, window in m['atom_to_window'].items():
                if atom in atoms and atoms[atom] != window:
                    raise ValueError('inconsistent atom identity across corpus variants')
                if not isinstance(window, int) or not 0 <= window < windows:
                    raise ValueError('invalid window')
                atoms[atom] = window
            for q in old['queries']:
                if not set(q['metadata']['evidence_atom_ids']) <= m['atom_to_window'].keys():
                    raise ValueError('missing query evidence mapping')
                key = ' '.join(q['question'].casefold().split())
                if key in seen:
                    if seen[key]['gold_answers'] != q['gold_answers']:
                        raise ValueError('duplicate question has conflicting gold')
                    duplicates.append({'kept': seen[key]['id'], 'removed': q['id']})
                else:
                    seen[key] = q
                    queries.append(q)
        # One reproducible candidate order per corpus, independent of condition.
        queries.sort(key=lambda q: digest([seed, fingerprint, q['id']]))
        pool.append({'corpus_id': 'pool-' + fingerprint[:16],
                     'corpus_sha256': fingerprint, 'source_benchmark': e['metadata']['source_benchmark'],
                     'source_episode_id': e['source_episode_id'], 'source_dataset': e['source_dataset'],
                     'source_episode_ids': [x['episode_id'] for x in episodes],
                     'corpus_recipe': e['corpus_recipe'], 'corpus_memory_ids': e['corpus_memory_ids'],
                     'num_windows': windows, 'atom_to_window': atoms, 'queries': queries,
                     'capacity': len(queries)})
    pool.sort(key=lambda c: digest([seed, c['corpus_id']]))
    sources = [c['source_benchmark'] for c in pool]
    caps = [c['capacity'] for c in pool]
    totals = {s: sum(c['capacity'] for c in pool if c['source_benchmark'] == s)
              for s in sorted(set(sources))}
    settings = []
    for n in budgets:
        quotas = source_budgets(totals, n)
        low, high = [0] * len(pool), [0] * len(pool)
        for source, count in quotas.items():
            positions = [i for i, s in enumerate(sources) if s == source]
            lo, hi = endpoints([caps[i] for i in positions], count)
            for j, i in enumerate(positions):
                low[i], high[i] = lo[j], hi[j]
        denom = ss(high) - ss(low)
        if denom == 0:
            raise ValueError(f'no concentration variation possible for Q={n}')
        mid = midpoint(low, high, caps, sources)
        for label, allocation in [('low', low), ('mid', mid), ('high', high)]:
            selected = []
            for c, count in zip(pool, allocation):
                selected.extend({'corpus_id': c['corpus_id'], 'query_id': q['id']}
                                for q in c['queries'][:count])
            orders = {}
            for order_seed in (seed, seed + 1, seed + 2):
                order = selected[:]
                random.Random(order_seed).shuffle(order)
                orders[str(order_seed)] = order
            hhi = ss(allocation) / n ** 2
            qs = [q for c, count in zip(pool, allocation) for q in c['queries'][:count]]
            atom_keys = [(c['corpus_id'], a) for c, count in zip(pool, allocation)
                         for q in c['queries'][:count] for a in set(q['metadata']['evidence_atom_ids'])]
            settings.append({'condition_id': f'q{n}-c{label}', 'query_count': n,
                'concentration_level': label, 'target_capacity_concentration': {'low': 0, 'mid': .5, 'high': 1}[label],
                'capacity_concentration': (ss(allocation) - ss(low)) / denom,
                'corpus_concentration': (len(pool) * hhi - 1) / (len(pool) - 1),
                'hhi': hhi, 'effective_corpora': 1 / hhi,
                'max_corpus_share': max(allocation) / n,
                'active_corpora': sum(v > 0 for v in allocation),
                'queries_per_corpus': n / len(pool),
                'queries_per_5k': n / sum(c['num_windows'] for c in pool),
                'source_query_counts': quotas,
                'category_counts': dict(collections.Counter(str(q['category']) for q in qs)),
                'generated_queries': sum(bool(q['metadata'].get('generated_variant')) for q in qs),
                'evidence_overlap': 1 - len(set(atom_keys)) / len(atom_keys),
                'allocation': {c['corpus_id']: count for c, count in zip(pool, allocation)},
                'query_orders': orders})
    result = {'schema_version': 2, 'suite': 'revisit-pool-v2', 'status': 'constructed_not_executed',
              'source_index_sha256': index['index_sha256'], 'mapping_sha256': digest(mapping),
              'seed': seed, 'sources': index['sources'], 'corpus_count': len(pool),
              'candidate_queries': sum(caps), 'total_windows_5k': sum(c['num_windows'] for c in pool),
              'exact_duplicate_questions': duplicates,
              'concentration_definition': 'Corpus query-count HHI; normalized to feasible extrema conditional on query count, capacities and fixed benchmark quotas. Also report raw normalized HHI.',
              'execution_contract': {
                  'corpus_pool': 'All corpora present in every condition, including zero-query corpora.',
                  'routing': 'Every selected query supplies its corpus_id to every method. Retrieval and evolving memory are corpus scoped.',
                  'prebuild': 'Prebuilding methods receive the full pool before queries, without future allocations. Count all unique-corpus cold builds once per condition.',
                  'state': 'Independent empty evolving state per condition and order. No reuse of old HET answers after arbitrary subsetting.',
                  'cost': 'Full-pool build + all online answer/retrieval/update tokens; include failures. Report build and online separately.',
                  'accuracy': 'Primary query mean with source-stratified reporting; comparisons within a Q have identical source counts. Cluster uncertainty by original corpus, never by individual query.',
                  'orders': 'Seed 42 primary; other listed orders optional repeats, not completed runs.',
                  'limitations': 'Question difficulty, category, overlap and corpus size among accessed corpora are not exactly matched. This is corpus-demand concentration, not pure evidence reuse.'},
              'corpora': pool, 'conditions': settings}
    result['manifest_sha256'] = digest(result)
    return result


def validate(result):
    expected = result['manifest_sha256']
    if digest({k: v for k, v in result.items() if k != 'manifest_sha256'}) != expected:
        raise ValueError('manifest hash mismatch')
    corpora = {c['corpus_id']: c for c in result['corpora']}
    for setting in result['conditions']:
        alloc = setting['allocation']
        assert set(alloc) == set(corpora)
        assert sum(alloc.values()) == setting['query_count']
        expected_pairs = {(cid, q['id']) for cid, n in alloc.items()
                          for q in corpora[cid]['queries'][:n]}
        assert len(expected_pairs) == setting['query_count']
        assert all(0 <= n <= corpora[cid]['capacity'] for cid, n in alloc.items())
        for order in setting['query_orders'].values():
            assert len(order) == len(expected_pairs)
            assert {(r['corpus_id'], r['query_id']) for r in order} == expected_pairs
        actual = collections.Counter()
        for cid, n in alloc.items():
            actual[corpora[cid]['source_benchmark']] += n
        assert dict(actual) == setting['source_query_counts']
    for n in {s['query_count'] for s in result['conditions']}:
        rows = [s for s in result['conditions'] if s['query_count'] == n]
        assert rows[0]['hhi'] < rows[1]['hhi'] < rows[2]['hhi']
        assert abs(rows[1]['capacity_concentration'] - .5) <= .05


def materialize(result, original, target):
    """Export a separate shared pool, including zero-query corpora, and workloads."""
    original = {e['episode_id']: e for e in original['episodes']}
    materialized = []
    for c in result['corpora']:
        memories = original[c['source_episode_ids'][0]]['memories']
        fingerprint = digest([{'id': str(m.get('id') or ''),
                               'text_sha256': hashlib.sha256(str(m.get('text') or '').encode()).hexdigest()}
                              for m in memories])
        if fingerprint != c['corpus_sha256']:
            raise ValueError('materialized corpus hash mismatch')
        materialized.append({'corpus_id': c['corpus_id'], 'corpus_sha256': fingerprint, 'memories': memories})
    write(target / 'corpus-pool.json', {'suite': result['suite'], 'corpora': materialized})
    queries = {(c['corpus_id'], q['id']): q for c in result['corpora'] for q in c['queries']}
    for s in result['conditions']:
        write(target / (s['condition_id'] + '.json'), {
            'suite': result['suite'], 'corpus_pool_file': 'corpus-pool.json',
            'execution_contract': result['execution_contract'], 'condition': s,
            'queries': [dict(queries[(r['corpus_id'], r['query_id'])], corpus_id=r['corpus_id'])
                        for r in s['query_orders'][str(result['seed'])]]})


def report(r):
    lines = ['# Revisit pool v2 构造报告', '',
             '正式评测协议见 [EVALUATION.md](EVALUATION.md)。本文件由构造程序生成，仅报告构造与诊断；执行版本、评分和成本汇总以正式协议为准。', '',
             f"固定 {r['corpus_count']} 个 corpus，{r['candidate_queries']} 道候选题，{r['total_windows_5k']} 个 5k 窗口。",
             '主实验 9 个条件；本构造程序不执行模型。每个条件均包含完整语料池，零查询 corpus 也计入全库预构建成本。', '',
             '## 指标与构造', '',
             f"Intensity 直接报告总题数 Q，另报 Q/{r['corpus_count']} 和 Q/总窗口数；不沿用旧版 intensity 标签。默认 Q=49/98/196 对应每 corpus 平均 1/2/4 题，是可修改的构造预算，不是实验测得的最佳档位。",
             'Concentration 在 corpus 题数上定义。原始 C=(M·Σ(qᵢ/Q)²−1)/(M−1)。',
             '容量归一化 C*=(Σqᵢ²−Smin)/(Smax−Smin)，Smin/Smax 在固定 Q、每 corpus 容量及 benchmark 题数约束下求得。',
             'Low/high 为可行端点；mid 用整数局部搜索逼近两端中点。C*=1 不表示所有题来自一个 corpus，不同 Q 的 C* 不能等同于相同绝对集中度。',
             '各 Q 的 benchmark 题数按候选题比例用最大余数法确定；同 Q 的三个 C 条件严格一致。',
             '候选题按 corpus 内标准化题面去重；不做语义去重，不修改题目或 gold。题目排序只依赖固定随机种子和身份。', '',
             '| 条件 | Q | 活跃 corpus | 零查询 corpus | 原始 C | C* | 最大份额 | overlap |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in r['conditions']:
        lines.append(f"| {s['condition_id']} | {s['query_count']} | {s['active_corpora']} | {r['corpus_count']-s['active_corpora']} | {s['corpus_concentration']:.4f} | {s['capacity_concentration']:.4f} | {s['max_corpus_share']:.3f} | {s['evidence_overlap']:.3f} |")
    lines += ['', '## 选题构成诊断', '',
              '| 条件 | AMA / Hotpot / LME / LoCoMo 题数 | 生成题比例 | 题型 TV 距离（相对同 Q 的 low C） |',
              '|---|---|---:|---:|']
    for s in r['conditions']:
        baseline = next(x for x in r['conditions'] if x['query_count'] == s['query_count'] and x['concentration_level'] == 'low')
        keys = set(baseline['category_counts']) | set(s['category_counts'])
        tv = sum(abs(baseline['category_counts'].get(k, 0) - s['category_counts'].get(k, 0)) for k in keys) / (2*s['query_count'])
        composition = ' / '.join(str(s['source_query_counts'][k]) for k in ['ama', 'hotpot', 'lme', 'locomo'])
        lines.append(f"| {s['condition_id']} | {composition} | {s['generated_queries']/s['query_count']:.3f} | {tv:.3f} |")
    lines += ['', '类别标签为原始数据集类别，不是经过人工校准的难度。TV=0 表示题型计数完全一致；当前未约束它为零。',
              '', '## 固定语料池', '', '| Corpus | 来源 | 窗口数 | 候选题容量 |', '|---|---|---:|---:|']
    for c in sorted(r['corpora'], key=lambda c: (c['source_benchmark'], c['source_episode_id'])):
        lines.append(f"| {c['source_episode_id']} | {c['source_benchmark']} | {c['num_windows']} | {c['capacity']} |")
    lines += ['', '## 解释边界及执行', '',
              '- 这是固定全库上的查询需求集中实验，不是旧版 corpus 内证据窗口实验。',
              '- 固定 benchmark 题数减少来源混杂，但具体题目难度、题型、生成题比例、证据 overlap 和被访问 corpus 长度仍会变化；manifest 保留诊断统计，不能宣称纯因果效应。',
              '- 高集中度优先填满容量较大的 corpus，容量和内容存在关联；不代表所有潜在热点的平均效果。',
              '- Corpus ID 路由对所有方法一致。不同 corpus 的 HET 隔离；各条件/顺序从空演化状态开始。',
              '- 预构建无权知道后续题目和分配。全池唯一 corpus 的构建成本每个条件计一次；磁盘缓存复用不能将冷启动成本归零。',
              '- 物化需原冻结 controlled-revisit.json。HET 按各条件独立历史执行；MemR3/LightMem 的候选题运行先构建全部 49 个 corpus，再回答并重组。旧 runner 若只遍历有题 episode，会漏算空闲 corpus，不能直接使用。',
              '- 构造验证不等于模型性能验证；结果状态与表格见正式协议链接，旧 gold 的校准问题仍然保留。', '',
              '## 复现与物化', '', '```bash',
              'python bench/build_revisit_pool.py',
              'python bench/build_revisit_pool.py --materialize-from /path/to/controlled-revisit.json',
              '```', '',
              '物化会在输出目录下的 materialized/ 生成完整 corpus-pool.json 和九个条件文件。先全池构建，再按条件 query_orders 执行；不能把未查询 corpus 过滤掉。',
              f"三个顺序种子为 {r['seed']}/{r['seed']+1}/{r['seed']+2}，{r['seed']} 为主顺序，其余可选。分配在顺序重复间不变。",
              '不同 Q 的候选排序一致，但分配不保证嵌套，不能任意复用先前有状态执行结果。', '']
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, default=ROOT / 'bench/rebuild/revisit-suite-index.json')
    p.add_argument('--mapping', type=Path, default=ROOT / 'bench/rebuild/revisit-pool-v2/atom-window-map.json')
    p.add_argument('--output', type=Path, default=ROOT / 'bench/rebuild/revisit-pool-v2')
    p.add_argument('--budgets', type=int, nargs='+', default=[49, 98, 196])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--materialize-from', type=Path)
    args = p.parse_args()
    if len(set(args.budgets)) != len(args.budgets) or any(n <= 0 for n in args.budgets):
        p.error('budgets must be distinct positive integers')
    r = build(json.loads(args.index.read_text()), json.loads(args.mapping.read_text()), args.budgets, args.seed)
    validate(r)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / 'manifest.json', r)
    (args.output / 'README.zh.md').write_text(report(r))
    with (args.output / 'allocations.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['corpus_id', 'source', 'source_episode_id', 'windows', 'capacity'] + [s['condition_id'] for s in r['conditions']])
        for c in r['corpora']:
            writer.writerow([c['corpus_id'], c['source_benchmark'], c['source_episode_id'], c['num_windows'], c['capacity']] + [s['allocation'][c['corpus_id']] for s in r['conditions']])
    if args.materialize_from:
        target = args.output / 'materialized'
        target.mkdir(exist_ok=True)
        materialize(r, json.loads(args.materialize_from.read_text()), target)
    print(json.dumps({'corpora': r['corpus_count'], 'candidates': r['candidate_queries'],
                      'conditions': len(r['conditions']), 'primary_query_executions': sum(s['query_count'] for s in r['conditions']),
                      'sha256': r['manifest_sha256']}, indent=2))


if __name__ == '__main__':
    main()
