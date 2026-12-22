"""Construction invariants; no model, tokenizer, or server dependencies."""
import copy
import importlib.util
import itertools
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pool_builder', ROOT / 'bench/build_revisit_pool.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class PoolTests(unittest.TestCase):
    def test_capacity_extrema_against_exhaustive_allocations(self):
        for caps in ([1, 2, 3], [2, 2, 2], [1, 4, 2, 3]):
            allocations = list(itertools.product(*(range(c + 1) for c in caps)))
            for n in range(sum(caps) + 1):
                feasible = [builder.ss(a) for a in allocations if sum(a) == n]
                low, high = builder.endpoints(caps, n)
                self.assertEqual(builder.ss(low), min(feasible))
                self.assertEqual(builder.ss(high), max(feasible))

    def test_frozen_manifest_reproduces_and_preserves_all_corpora(self):
        folder = ROOT / 'bench/rebuild/revisit-pool-v2'
        r = builder.build(json.loads((ROOT / 'bench/rebuild/revisit-suite-index.json').read_text()),
                          json.loads((folder / 'atom-window-map.json').read_text()), [49, 98, 196], 42)
        self.assertEqual(r, json.loads((folder / 'manifest.json').read_text()))
        builder.validate(r)
        self.assertEqual(len({c['corpus_sha256'] for c in r['corpora']}), 49)
        self.assertTrue(any(0 in s['allocation'].values() for s in r['conditions']))
        for s in r['conditions']:
            self.assertEqual(len(s['allocation']), 49)

    def test_materialization_keeps_idle_corpus_and_rejects_changed_text(self):
        memories = [{'id': 'm1', 'text': 'original evidence'}]
        fingerprint = builder.digest([{'id': 'm1', 'text_sha256': builder.hashlib.sha256(b'original evidence').hexdigest()}])
        r = {'suite': 'test', 'seed': 42, 'execution_contract': {},
             'corpora': [{'corpus_id': 'idle', 'source_episode_ids': ['old'],
                          'corpus_sha256': fingerprint, 'queries': []}],
             'conditions': [{'condition_id': 'zero', 'query_orders': {'42': []}}]}
        original = {'episodes': [{'episode_id': 'old', 'memories': memories}]}
        with tempfile.TemporaryDirectory() as d:
            builder.materialize(r, original, Path(d))
            self.assertEqual(len(json.loads((Path(d) / 'corpus-pool.json').read_text())['corpora']), 1)
            broken = copy.deepcopy(original)
            broken['episodes'][0]['memories'][0]['text'] = 'changed'
            with self.assertRaises(ValueError):
                builder.materialize(r, broken, Path(d))


if __name__ == '__main__':
    unittest.main()
