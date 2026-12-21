"""Simulation of Step 2: how often is a list shortened although the loss is too large?

    python simulate.py                 all three sample sizes (about an hour on 6 processes)
    python simulate.py --quick         few repetitions, for a test

Sixty normal columns with a fixed order. The first 20 carry the main signal, the other 40 a weak one
of adjustable strength, so the true loss in AUC from keeping 20 columns can be set. The classifier
is the logistic regression of the paper. For a linear score and normal data the AUC has a closed
form, so no test set is needed for the true loss. Writes paper_results/simulation.json.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import expit
from scipy.stats import norm, rankdata, t as student
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits
from ndnit import SEED
from ndnit.noninferiority import GRID, bound, choose

D, K0, RHO, DELTA = 60, 20, .3, .02
TOL = 5e-4          # for the simulation error of the true losses when they are compared with DELTA
SIZES = [D]+[k for k in GRID if k < D]
SETTINGS = ((1000, .10), (2000, .10), (5000, .05))
TARGETS = (None, .005, .010, .015, .020, .025, .030, .040)      # true loss; None: nothing added
COV = np.full((D, D), RHO)+(1-RHO)*np.eye(D)
ROOT = np.linalg.cholesky(COV)
# difference in means of the first 20 columns: the best AUC with these columns is 0.85
MAIN = norm.ppf(.85)*np.sqrt(2)/np.sqrt(np.linalg.solve(COV[:K0, :K0], np.ones(K0)).sum())
# difference in means of the other 40 columns at which they add nothing to the first 20
BASE = float(COV[K0, :K0]@np.linalg.solve(COV[:K0, :K0], np.full(K0, MAIN)))


def rng(*ids):
    return np.random.default_rng(np.random.SeedSequence([SEED, 7, *ids]))


def means(tail):
    return np.r_[np.full(K0, MAIN), np.full(D-K0, BASE+tail)]


def draw(g, n, share, mu):
    y = np.zeros(n, dtype=int)
    y[:round(n*share)] = 1
    return g.standard_normal((n, D))@ROOT.T+np.outer(y, mu), y


def fit(z, y):
    """Coefficients (intercept first) of LogisticRegression(C=1, class_weight='balanced').

    Newton's method without the overhead of scikit-learn; see tests/test_simulate.py.
    """
    a = np.column_stack([np.ones(len(z)), z])
    c = len(y)/(2*np.bincount(y))[y]
    w, penalty = np.zeros(a.shape[1]), np.r_[0., np.ones(z.shape[1])]
    for _ in range(100):
        p = expit(a@w)
        h = (a*(c*p*(1-p))[:, None]).T@a
        h[np.diag_indices_from(h)] += penalty
        step = np.linalg.solve(h, a.T@(c*(p-y))+penalty*w)
        w -= step
        if abs(step).max() < 1e-9:
            return w
    raise RuntimeError('no convergence')


def standardize(x):
    m, s = x.mean(0), x.std(0)
    return (x-m)/s, m, s


def true_job(n, share, tail, ks, chunk):
    """Mean true AUC for the numbers ks over 100 independent training sets."""
    threadpool_limits(1)
    g, mu, out = rng(1, chunk), means(tail), []
    for _ in range(100):
        x, y = draw(g, n, share, mu)
        z, _, s = standardize(x)
        row = []
        for k in ks:                    # true AUC of the model with the first k columns
            w = fit(z[:, :k], y)[1:]/s[:k]
            row.append(norm.cdf(w@mu[:k]/np.sqrt(2*w@COV[:k, :k]@w)))
        out.append(row)
    return np.mean(out, axis=0)


def truth(pool, n, share, tail, ks, chunks, error=False):
    """Mean true AUC; with error=True also the standard errors of the losses against ks[0]."""
    a = np.array(list(pool.map(partial(true_job, n, share, tail, ks), range(chunks))))
    if error:
        return a.mean(0), (a[:, :1]-a).std(0, ddof=1)/np.sqrt(chunks)
    return a.mean(0)


def tails(pool, n, share, chunks):
    """Strengths of the weak columns at which keeping 20 of 60 columns costs the target losses."""
    grid = np.linspace(0, .36, 13)
    curve = []
    for v in grid:
        full, kept = truth(pool, n, share, v, (D, K0), chunks)
        curve.append(full-kept)
    curve = np.maximum.accumulate(curve)
    if curve[-1] < TARGETS[-1]:
        raise ValueError(f'largest loss on the grid is {curve[-1]:.4f}')
    keep = np.r_[True, np.diff(curve) > 0]
    inverse = PchipInterpolator(curve[keep], grid[keep])
    return [0. if v is None or v <= curve[0] else float(inverse(v)) for v in TARGETS]


def rules(auc):
    """Numbers chosen by five rules from a dict number -> ten inner AUC values."""
    diff = {k: np.subtract(auc[k], auc[D]) for k in SIZES}
    corrected = {k: bound(diff[k], 1/4) for k in SIZES}
    plain = {k: bound(diff[k], 0) for k in SIZES}
    equal = D
    for k in SIZES[1:]:             # go on until the loss is significant at the two-sided 5% level
        s = corrected[k]
        if s['diff']+student.ppf(.975, len(diff[k])-1)*s['se'] < 0:
            break
        equal = k
    mean = {k: np.mean(v) for k, v in auc.items()}
    best = max(SIZES[::-1], key=mean.get)
    limit = mean[best]-np.std(auc[best], ddof=1)
    single = {n: [v[k]['lower'] > -DELTA for k in SIZES]        # each test on its own
              for n, v in (('proposed', corrected), ('uncorrected', plain))}
    return dict(proposed=choose(corrected, D, DELTA), uncorrected=choose(plain, D, DELTA),
                not_significant=equal, highest=best,
                one_sd=min(k for k in SIZES if mean[k] >= limit)), single


def run_job(n, share, tail, i):
    """One data set: choices of all rules, single tests, ten inner differences at 20 columns."""
    threadpool_limits(1)
    x, y = draw(rng(2, i), n, share, means(tail))
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=i)
    auc = {k: [] for k in SIZES}
    for a, b in folds.split(x, y):
        z, m, s = standardize(x[a])
        test = (x[b]-m)/s
        for k in SIZES:
            rank = rankdata(test[:, :k]@fit(z[:, :k], y[a])[1:])
            n1 = y[b].sum()
            auc[k].append((rank[y[b] == 1].sum()-n1*(n1+1)/2)/(n1*(len(b)-n1)))
    return *rules(auc), np.subtract(auc[K0], auc[D]).tolist()


def correlations(d):
    """Correlation of the fold differences within and between the two repetitions."""
    c = np.cov(np.asarray(d).T)
    within = np.mean([c[i, j] for i in range(10) for j in range(10) if i != j and i//5 == j//5])
    between = np.mean([c[i, j] for i in range(10) for j in range(10) if i//5 != j//5])
    v = np.trace(c)/10
    return dict(within=within/v, between=between/v, mean=(4*within+5*between)/9/v, sd=v**.5)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--quick', action='store_true')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'paper_results')
    args = p.parse_args()
    out = []
    file = args.out/('simulation_quick.json' if args.quick else 'simulation.json')
    with ProcessPoolExecutor(args.workers) as pool:
        for n, share in SETTINGS[:1] if args.quick else SETTINGS:
            m = round(.8*n)                             # size of the inner training sets
            reps = 60 if args.quick else 2000 if n < 5000 else 1000
            final = 4 if args.quick else 40
            cases = list(zip(TARGETS, tails(pool, m, share, final)))
            for target, tail in cases[::4] if args.quick else cases:
                inner, se = truth(pool, m, share, tail, SIZES, final, error=True)
                whole = truth(pool, n, share, tail, SIZES, final)
                got = list(pool.map(partial(run_job, n, share, tail), range(reps), chunksize=4))
                loss = dict(zip(SIZES, (inner[0]-inner).tolist()))
                loss_n = dict(zip(SIZES, (whole[0]-whole).tolist()))
                row = dict(n=n, share=share, target=target, tail=tail, auc_all=float(inner[0]),
                           loss=loss, loss_se=dict(zip(SIZES, se.tolist())),
                           loss_full_sample=loss_n, reps=reps,
                           correlation=correlations([d for *_, d in got]), rules={},
                           single={a: dict(zip(SIZES, np.mean([q[a] for _, q, _ in got], 0).tolist()))
                                   for a in got[0][1]})
                for name in got[0][0]:
                    k = np.array([r[name] for r, *_ in got])
                    row['rules'][name] = dict(
                        shortened=float(np.mean(k <= K0)),          # 20 columns or fewer
                        error=float(np.mean([loss[i] >= DELTA-TOL for i in k])),    # Proposition 5
                        counts={i: int((k == i).sum()) for i in SIZES},
                        mean_loss=float(np.mean([loss[i] for i in k])),
                        median=float(np.median(k)), mean_kept=float(np.mean(k)))
                out.append(row)
                file.write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')
                print(n, share, 'target', target, 'loss at 20: %.4f' % loss[K0],
                      {a: round(b['shortened'], 3) for a, b in row['rules'].items()},
                      'error %.4f' % row['rules']['proposed']['error'],
                      'single %.4f' % row['single']['proposed'][K0], flush=True)


if __name__ == '__main__':
    main()
