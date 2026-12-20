"""The fast logistic regression of simulate.py equals the one of scikit-learn."""
import sys
import unittest
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import simulate as sim          # noqa: E402


class Fit(unittest.TestCase):
    def test_same_model(self):
        for n, share in ((800, .1), (4000, .05)):
            x, y = sim.draw(sim.rng(9, n), n, share, sim.means(.1))
            for k in (60, 20, 1):
                z, m, s = sim.standardize(x[:, :k])
                np.testing.assert_allclose(z, StandardScaler().fit_transform(x[:, :k]), atol=1e-12)
                lr = LogisticRegression(C=1, class_weight='balanced', tol=1e-10, max_iter=5000).fit(z, y)
                w = sim.fit(z, y)
                np.testing.assert_allclose(w, np.r_[lr.intercept_, lr.coef_[0]], atol=1e-5)

    def test_exact_auc(self):
        """The closed form agrees with a large test set."""
        mu = sim.means(.1)
        x, y = sim.draw(sim.rng(8), 800, .1, mu)
        z, m, s = sim.standardize(x)
        w = sim.fit(z, y)[1:]/s
        xt, yt = sim.draw(sim.rng(7), 400000, .5, mu)
        exact = sim.norm.cdf(w@mu/np.sqrt(2*w@sim.COV@w))
        self.assertAlmostEqual(roc_auc_score(yt, xt@w), exact, delta=.003)

    def test_tail_adds_nothing(self):
        """With tail 0, the best linear score does not use the last 40 columns."""
        w = np.linalg.solve(sim.COV, sim.means(0.))
        self.assertLess(abs(w[sim.K0:]).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
