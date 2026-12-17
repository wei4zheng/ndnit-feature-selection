"""Choosing the number of columns from inner cross-validation results."""
import numpy as np
from scipy.stats import t

GRID = (50, 30, 20, 15, 10, 8, 5, 3, 2, 1)      # candidate numbers, tested from large to small


def bound(diff, ratio):
    """Mean difference, corrected standard error (Nadeau and Bengio) and one-sided 95% lower bound.

    ratio: size of the test part divided by the size of the training part.
    """
    n = len(diff)
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1)*np.sqrt(1/n+ratio))
    return dict(diff=mean, se=se, lower=float(mean-t.ppf(.95, n-1)*se))


def choose(stats, d, margin):
    """Smallest number that passed before the first failure; d (all columns) if none passed."""
    chosen = d
    for k in sorted(stats, reverse=True)[1:]:
        if stats[k]['lower'] <= -margin:
            break
        chosen = k
    return chosen


def rules(aucs, stats, complete):
    """Numbers chosen by the test (margins 0.01, 0.02, 0.03) and, if complete, by the other rules."""
    d = max(aucs)
    picks = {f'NIT0{i}': choose(stats, d, i/100) for i in (1, 2, 3)}
    if complete:
        mean = {k: np.mean(v) for k, v in aucs.items()}
        best = max(sorted(aucs), key=mean.get)
        limit = mean[best]-np.std(aucs[best], ddof=1)
        picks.update(MAX=best, SD1=min(k for k in aucs if mean[k] >= limit), FIX10=min(10, d))
    return {name: dict(k=k, **stats[k]) for name, k in picks.items()}
