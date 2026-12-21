"""Why the share of passed tests at the margin differs from the normal model of Theorem 6.

    python simulate_margin.py          about five minutes on 5 processes, after simulate.py

Draws the simulated data sets with a true loss of 0.02 again (same seeds as simulate.py) and keeps
the ten inner AUC differences at 20 columns. The share of data sets in which the test is passed is
compared with four values:

  equation_14       normal differences with one correlation, the average over all pairs of folds
  two_correlations  normal differences with one correlation within and one between the repetitions
  normal            normal differences with the estimated covariance matrix of the ten folds
  independent       the same data, with means and standard deviations paired at random between data sets

Under normality the mean and the standard deviation of the ten differences are independent.
Needs paper_results/simulation.json. Writes paper_results/simulation_margin.json.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
from scipy.stats import norm, skew, spearmanr, t as student
from ndnit import SEED
from simulate import DELTA, run_job

J = 10


def passed(mean, sd, c):
    """Is the one-sided 95% lower bound above the margin?"""
    return (mean+DELTA)/(sd*np.sqrt(1/J+c)) > student.ppf(.95, J-1)


def level(within, between, c, g, draws=2000000):
    """Share passed at the margin for 2 x 5 folds with correlations within and between repetitions."""
    s2 = ((1-within)*g.chisquare(8, draws)+(1+4*within-5*between)*g.chisquare(1, draws))/(J-1)
    return float(norm.sf(student.ppf(.95, J-1)*np.sqrt((1/J+c)*s2*J/(1+4*within+5*between))).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'paper_results')
    args = p.parse_args()
    g = np.random.default_rng([SEED, 8])
    out = []
    with ProcessPoolExecutor(args.workers) as pool:
        for v in json.loads((args.out/'simulation.json').read_text(encoding='utf8')):
            if v['target'] != DELTA:
                continue
            job = partial(run_job, v['n'], v['share'], v['tail'])
            d = np.array([r[-1] for r in pool.map(job, range(v['reps']), chunksize=4)])
            mean, sd = d.mean(1), d.std(1, ddof=1)
            z = g.multivariate_normal(np.full(J, -DELTA), np.cov(d.T), 400000)
            row = dict(n=v['n'], share=v['share'], reps=len(d),
                       rank_correlation=float(spearmanr(mean, sd)[0]), skewness_of_mean=float(skew(mean)))
            r = v['correlation']
            for name, c in (('proposed', 1/4), ('uncorrected', 0)):
                row[name] = dict(
                    observed=float(passed(mean, sd, c).mean()),
                    equation_14=level(r['mean'], r['mean'], c, g),
                    two_correlations=level(r['within'], r['between'], c, g),
                    normal=float(passed(z.mean(1), z.std(1, ddof=1), c).mean()),
                    independent=float(np.mean([passed(g.permutation(mean), sd, c).mean()
                                               for _ in range(500)])))
            out.append(row)
            print(row, flush=True)
    (args.out/'simulation_margin.json').write_text(json.dumps(out, indent=1), encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
