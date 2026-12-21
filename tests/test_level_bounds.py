"""Numerical checks for the bounds under joint normality."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import t
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from level_bounds import bounds, level, probability


class Bounds(unittest.TestCase):
    def test_two_correlations(self):
        g = np.random.default_rng(417)
        for i in range(480):
            r, v = int(g.choice([1, 2, 3, 5, 10])), int(g.choice([2, 3, 5, 10]))
            j, m = r*v, r*(v-1)
            c, alpha = g.choice([0, .1, .25, 1/(v-1)]), g.choice([.01, .025, .05, .1, .25])
            cap = c/(1+c) if i % 2 else .85
            rho = g.uniform(-.95/(j-1), cap)
            b = (1-rho)*g.random()
            a = ((j-1)*(1-rho)-(r-1)*b)/m
            w, h = 1-a, 1-a+(a-b)/v
            args = r, v, c, alpha
            low, high = bounds(rho, *args)
            exact = level(w, h, *args)
            self.assertLessEqual(low-2e-12, exact)
            self.assertLessEqual(exact, high+2e-12)
            self.assertAlmostEqual(level(rho, rho, *args), low, delta=2e-12)
            if rho <= c/(1+c):
                self.assertLessEqual(level(w, h, *args, adjusted=True), alpha+2e-12)

    def test_constant_row_sums(self):
        g = np.random.default_rng(917)
        for _ in range(240):
            j = int(g.integers(4, 19))
            # A symmetric circulant covariance with arbitrary positive Fourier eigenvalues.
            s = g.uniform(.1, 3, j//2+1)
            row = np.fft.irfft(s, n=j)
            cov = np.array([np.roll(row, i) for i in range(j)])/row[0]
            mean_var = cov[0].mean()
            rho = (j*mean_var-1)/(j-1)
            eig = np.linalg.eigvalsh(cov-mean_var)[1:]
            exact = probability([(x, 1) for x in eig], mean_var, j, .25, t.isf(.05, j-1))
            self.assertGreater(exact, bounds(rho, 1, j)[0])

    def test_limits(self):
        low, high = bounds(.2)
        self.assertAlmostEqual(level(.1, .28), high, places=12)
        self.assertAlmostEqual(level(.1, .28, adjusted=True), .05, places=12)
        self.assertAlmostEqual(level(.2, .2), low, places=12)
        self.assertAlmostEqual(level(.11, .27, alpha=.5), .5, places=12)
        self.assertLess(level(.11, .272, alpha=.95), 1-low)
        with self.assertRaises(ValueError):
            level(.1, .29)

    def test_direction_matters(self):
        # Both pairs have average correlation .2.
        low, high = bounds(.2)
        self.assertTrue(low < level(.11, .272) < high)
        self.assertGreater(level(.9, -.36), high)
        self.assertGreater(level(.9, -.36, adjusted=True), .05)
        self.assertGreater(level(0, 0, alpha=.95, adjusted=True), .95)

    def test_million_draws(self):
        g = np.random.default_rng(2701)
        group = np.arange(10)//5
        cov = np.where(group[:, None] == group, .11, .27)
        np.fill_diagonal(cov, 1)
        root = np.linalg.cholesky(cov)
        cutoff = t.isf(.05, 9)*np.sqrt(.35)
        count = 0
        for _ in range(50):
            d = g.standard_normal((20000, 10))@root.T-.02
            count += np.count_nonzero(d.mean(1)-cutoff*d.std(1, ddof=1) > -.02)
        exact = level(.11, .27)
        print(f'Normal draws: {count}/1000000, integral {exact:.10f}')
        self.assertAlmostEqual(count/1e6, exact, delta=5*np.sqrt(exact*(1-exact)/1e6))


if __name__ == '__main__':
    unittest.main()
