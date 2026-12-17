"""python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ndnit                                                    # noqa: F401  (thread limits)
import numpy as np
from ndnit import cuda, models, noninferiority as ni, ranking


def direct(x, y, r):
    """Rankings written straight from the definitions, with full neighborhood matrices."""
    same = y[:, None] == y
    masks = [abs(v[:, None]-v) <= r for v in x.T]

    def entropy(a):
        return np.mean(np.log2(a.sum(1)/(a & same).sum(1)))

    def dependency(a):
        return np.mean(np.all(~a | same, axis=1))
    h = [entropy(a) for a in masks]
    info = [np.mean(-np.log2(same.mean(1)))-v for v in h]
    result = {}
    for mode in ranking.NEIGHBORHOOD:
        chosen, current = [], np.ones_like(same)
        while len(chosen) < len(h):
            scores = {}
            for i, a in enumerate(masks):
                if i in chosen:
                    continue
                if not chosen:
                    scores[i] = info[i] if mode == 'CI' else dependency(a)
                    continue
                nsr = np.mean([entropy(a & masks[j])/h[j] if h[j] >= 1e-12 else 1 for j in chosen])
                gain = dependency(current & a)-dependency(current)
                scores[i] = dict(ND=gain-nsr, FARNRS=gain, CI=-nsr)[mode]
            tied = [i for i in scores if scores[i] >= max(scores.values())-1e-12]
            best = max(info[i] for i in tied)
            pick = min(i for i in tied if info[i] >= best-1e-12)
            chosen.append(pick)
            current = current & masks[pick]
        result[mode] = chosen
    return result


class Tests(unittest.TestCase):
    def data(self):
        rng = np.random.default_rng(1)
        x, y = rng.random((120, 8)), rng.integers(2, size=120)
        yield x.copy(), y
        x[:, 1], x[:, 2], x[:, 3] = x[:, 0], y, rng.random(120) < .05    # copy, label, 0/1 column
        yield x, y

    def test_neighborhood(self):
        for x, y in self.data():
            self.assertEqual(direct(x, y, .15), ranking.neighborhood(x, y, .15))

    @unittest.skipUnless(cuda.available(), 'no suitable NVIDIA card')
    def test_cuda(self):
        rng = np.random.default_rng(2)
        x, y = rng.random((700, 12)), (rng.random(700) < .2).astype(int)
        groups = [x[y == k] for k in (0, 1)]
        (c, m), (c2, m2) = ranking.blocks(groups, .15), cuda.blocks(groups, .15)
        for k in (0, 1):
            self.assertTrue(np.array_equal(m[k], m2[k]))
            for j in (0, 1):
                self.assertTrue(np.array_equal(c[k][j], c2[k][j]))

    def test_rare_flag_keeps_two_groups(self):
        v = np.zeros((1000, 1))
        v[:40] = 1
        self.assertEqual(np.bincount(ranking.bins(v)[0]).tolist(), [960, 40])

    def test_constant_columns_are_last(self):
        rng = np.random.default_rng(3)
        a, y = rng.normal(size=(200, 5)), rng.integers(2, size=200)
        a[:, 1] = 0
        orders = ranking.rank(a, a, y, .15, 0, ranking.INFORMATION)
        self.assertEqual({o[-1] for o in orders.values()}, {1})

    def test_prepare_uses_training_part_only(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(100, 4))
        x[::9, 0] = np.nan
        train, test = np.arange(80), np.arange(80, 100)
        first = models.prepare(x, train, test)
        x[test] += 50
        second = models.prepare(x, train, test)
        self.assertTrue(np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1]))

    def test_non_inferiority(self):
        base, diff = np.full(10, .8), np.array([-.01, .01]*5)
        s = ni.bound(diff, 1/4)
        se = (.35*.001/9)**.5
        self.assertAlmostEqual(s['se'], se)
        self.assertAlmostEqual(s['lower'], -1.83311293265*se)

        def chosen(aucs):
            stats = {k: ni.bound(np.subtract(v, base), 1/4) for k, v in aucs.items()}
            return {n: r['k'] for n, r in ni.rules(aucs, stats, True).items()}
        aucs = {94: base, 50: base-.025, 30: base+.01, 20: base-.03, 15: base+.01, 10: base}
        self.assertEqual(chosen(aucs)['NIT02'], 94)         # stops at 50 although 30 would pass
        aucs[50] = base+diff
        self.assertEqual([chosen(aucs)[n] for n in ('NIT01', 'NIT02', 'MAX')], [94, 30, 15])


if __name__ == '__main__':
    unittest.main(verbosity=2)
