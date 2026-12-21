"""Checks for training-only ranking, calibration and fitted losses."""
import sys
import unittest
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import simulate_ranked as sim


class Ranked(unittest.TestCase):
    def test_ties(self):
        y = np.array([1, 0, 0, 1, 1, 0])
        a = np.array([1, 1, 0, 2, 2, 0])
        x = np.column_stack([a, -a, y, np.ones(6), a])
        np.testing.assert_array_equal(sim.ranking(x, y), [2, 0, 1, 4, 3])

    def test_population(self):
        mu = sim.means(.4)
        x, y = sim.draw(sim.rng(77), 800, .1, mu)
        score = [abs(roc_auc_score(y, col)-.5) for col in x.T]
        order = np.argsort(-np.array(score), kind='stable')
        np.testing.assert_array_equal(sim.ranking(x, y), order)
        auc = sim.population(x, y, mu, (60, 20))
        fixed = sim.population(x, y, mu, (60,), False)
        self.assertAlmostEqual(auc[60], fixed[60], places=12)
        z, _, sd = sim.standardize(x[:, order[:20]])
        w = np.zeros(60)
        w[order[:20]] = sim.fit(z, y)[1:]/sd
        expected = sim.ndtr(w@mu/np.sqrt(2*w@sim.COV@w))
        self.assertAlmostEqual(auc[20], expected, places=12)

    def test_inner(self):
        x, y = sim.draw(sim.rng(2, 3), 1000, .1, sim.means(.4))
        folds = sim.RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=3)
        auc = {k: [] for k in sim.SIZES}
        for a, b in folds.split(x, y):
            cols = sim.ranking(x[a], y[a])
            for k in sim.SIZES:
                train, m, s = sim.standardize(x[a][:, cols[:k]])
                test = (x[b][:, cols[:k]]-m)/s
                auc[k].append(roc_auc_score(y[b], test@sim.fit(train, y[a])[1:]))
        choices, single, diff = sim.inner(x, y, 3)
        self.assertEqual((choices, single), sim.rules(auc))
        np.testing.assert_allclose(diff, np.subtract(auc[20], auc[60]), atol=1e-14)

    def test_inversion(self):
        grid = [0, .1, .2, .3, .4]
        curve = [-.01, -.02, .01, .03, .02]
        tail = sim.invert(grid, curve, .02)
        self.assertTrue(.2 < tail < .3)
        with self.assertRaisesRegex(ValueError, 'no increasing bracket'):
            sim.invert(grid, curve, .031)

    def test_cutoffs_and_counts(self):
        self.assertEqual(sim.errors(np.array([.0195, .02, .0205, 0.])),
                         {'0.0195': .75, '0.0200': .5, '0.0205': .25})
        row = dict(n=1000, target=.02, rules={'proposed': {'counts': {60: 2}}})
        with self.assertRaisesRegex(ValueError, 'counts differ'):
            sim.check_counts(row, dict(rules={'proposed': {'counts': {'60': 1}}}))


if __name__ == '__main__':
    unittest.main()
