"""Shape sensitivity with independent signals and paired monotone controls."""
from time import perf_counter
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow import DEST, RADIUS, BACKEND, singleton, neighborhood, prepare
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

GROUPS = ('normal_signal', 'skew_signal', 'noise')


def measure(x, y, columns):
    order = neighborhood(x[:, columns], y, RADIUS, ('ND',), BACKEND)['ND']
    order = columns[order].tolist()
    ranks = np.argsort(order)+1
    return dict(order_zero_based=order,
                mean_rank=dict(zip(GROUPS, ranks.reshape(3, 4).mean(1).tolist())),
                singleton_fraction=singleton(x, order, range(1, 13)))


def average(records):
    return {key: {col: float(np.mean([r[key][col] for r in records]))
                  for col in records[0][key]} for key in ('mean_rank', 'singleton_fraction')}


def simulate(seed, n=2000, beta=.6, independent=False):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 4))
    w = rng.standard_normal((n, 4)) if independent else z
    noise = rng.standard_normal((n, 4))
    eta = beta*(z.sum(1) + w.sum(1)) if independent else beta*z.sum(1)
    intercept = brentq(lambda b: expit(b+eta).mean()-.1, -100, 100)
    p = expit(intercept+eta)
    # Condition independent Bernoulli draws on the target event count.
    while True:
        y = rng.binomial(1, p).astype(int)
        if y.sum() == n//10:
            break
    runs = {}
    legacy = not independent and (n, beta) == (2000, .6)
    for power in ((1.5, .5, 2.5) if legacy else (1.5,)):
        x = np.column_stack((z, np.exp(power*w), noise))
        u = prepare(x, np.arange(n), np.arange(n))[0]
        runs[f'minmax_exp_{power}'] = measure(u, y, np.arange(12))
        if power == 1.5:
            r = rankdata(x, axis=0)/n
            runs['rank_over_n'] = measure(r, y, np.arange(12))
            if not independent:
                assert np.array_equal(r[:, :4], r[:, 4:8])
                runs['rank_over_n_skew_first'] = measure(r, y, np.r_[4:8, 0:4, 8:12])
    return dict(seed=seed, intercept=intercept, events=int(y.sum()),
                normal_auc=[float(roc_auc_score(y, v)) for v in z.T], runs=runs)


def sensitivity(n, beta, independent=False):
    records = [simulate(20261221+i, n, beta, independent) for i in range(12)]
    balanced = [r['runs']['rank_over_n_skew_first' if not independent and i%2 else 'rank_over_n']
                for i, r in enumerate(records)]
    rank_key = 'rank_over_n' if independent else 'rank_alternating_group_order'
    return dict(n=n, beta=beta, events=n//10, replicates=records,
                mean_single_signal_auc=float(np.mean([r['normal_auc'] for r in records])),
                minmax=average([r['runs']['minmax_exp_1.5'] for r in records]),
                **{rank_key: average(balanced)})


def comparison():
    # Fixed coefficients calibrated on the mean of the four z AUCs over 12 seeds.
    # At infinite slope, cases occupy the upper decile of S = sum(z,w)/sqrt(8).
    # E[Phi(z1) | S=s] = Phi(s/sqrt(15)). Subtract within-case pairs for AUC.
    from scipy.integrate import quad
    from scipy.stats import norm
    integral = quad(lambda s: norm.pdf(s)*norm.cdf(s/np.sqrt(15)),
                    norm.ppf(.9), np.inf)[0]
    limit = (integral - .1**2/2)/(.1*.9)
    return dict(
        primary='independent', target_auc=dict(weak=.65, strong=.76),
        sampling='12 seeds starting at 20261221, mean probability 0.1, conditional on 200 events',
        auc='Mean over four z columns and all replicates',
        independent=dict(
            design='Independent standard normal z, w and noise blocks of four. Observe z, exp(1.5*w), noise.',
            logit='intercept + beta * (sum(z) + sum(w))',
            population_auc_limit=limit,
            strong_note='Target 0.76 exceeds the population limit. Beta 20 approximates the limiting regime.',
            weak=sensitivity(2000, .85, True), strong=sensitivity(2000, 20., True)),
        redundant=dict(
            design='Observe z, exp(1.5*z), noise. Only z enters the logit.',
            logit='intercept + beta * sum(z)',
            rank_note='Identical paired ranks. Alternate normal first and skew first, starting with normal.',
            weak=sensitivity(2000, .63), strong=sensitivity(2000, 3.2)))


if __name__ == '__main__':
    start = perf_counter()
    results = comparison()
    # Keep the original redundant baseline and exploratory fields at their old paths.
    records = [simulate(20261221+i) for i in range(12)]
    out = dict(comparison=results, n=2000, repeats=12, radius=RADIUS, backend=BACKEND,
               design='Four iid normal z, exp(power*z), four independent normal noise columns',
               logit='intercept + 0.6 * sum(z); expected rate 0.1, conditioned on 200 events',
               preprocessing='prepare with 1% and 99% clipping or raw ranks/n; main power 1.5',
               column_groups=GROUPS, replicates=records,
               mean_single_signal_auc=float(np.mean([r['normal_auc'] for r in records])),
               means={k: average([r['runs'][k] for r in records]) for k in records[0]['runs']},
               exploratory=[sensitivity(1200, .6), sensitivity(2000, 4.)],
               seconds=perf_counter()-start)
    DEST.mkdir(parents=True, exist_ok=True)
    tmp = DEST/'shape_check.tmp'
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(DEST/'shape_check.json')
    print(out['seconds'], out['mean_single_signal_auc'], out['means']['minmax_exp_1.5']['mean_rank'])
