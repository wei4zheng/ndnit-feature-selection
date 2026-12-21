"""One outer fold of the nested cross-validation."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
import numpy as np
from threadpoolctl import threadpool_limits
from .data import LATER, load, out_of_time, slovakia, splits
from .models import CLASSIFIERS, make_model, metrics, prepare, seed, varying
from .noninferiority import GRID, bound, rules
from .ranking import INFORMATION, NEIGHBORHOOD, rank

OUTER = 10          # splits 0-9 are the inner ones, split 10 is the outer one


# --- worker processes ------------------------------------------------------------------------

def init(task, flags, radius, clip, backend, data):
    global X, Y, YEAR, RADIUS, CLIP, BACKEND, LIMIT
    LIMIT = threadpool_limits(1)
    X, Y, _, _ = load(task, flags, data)
    YEAR = slovakia(Path(data)/'slovakia')['year'].to_numpy() if task == 'S' else None
    RADIUS, CLIP, BACKEND = radius, clip, backend


@lru_cache(2)
def partitions(f):
    return out_of_time(Y, YEAR) if f == LATER else splits(Y, f)


@lru_cache(12)
def arrays(f, j):
    return prepare(X, *partitions(f)[j], CLIP)


def rank_job(f, j, methods):
    u, a, _ = arrays(f, j)
    return rank(u, a, Y[partitions(f)[j][0]], RADIUS, seed(2, f, j), methods, BACKEND)


def fit_job(f, j, c, cols):
    train, test = partitions(f)[j]
    _, a, b = arrays(f, j)
    clf = make_model(c, seed(2, f, j)).fit(a[:, list(cols)], Y[train])
    b = b[:, list(cols)]
    return metrics(Y[test], clf.decision_function(b) if c == 'SVM' else clf.predict_proba(b)[:, 1])


def varying_job(f):
    return varying(arrays(f, OUTER)[1]).tolist()


# --- main process ----------------------------------------------------------------------------

def flags_fold(f, d, cpu):
    """All missing-value indicators, without the financial indicators and without a selection."""
    tasks = {c: cpu.submit(fit_job, f, OUTER, c, tuple(range(d))) for c in CLASSIFIERS}
    return dict(fold=f, metrics={'Flags': {c: {d: t.result()} for c, t in tasks.items()}})


def fold(f, d, altman, cpu, ranker, methods, classifiers=CLASSIFIERS,
         fit=fit_job, ranking=rank_job, expected_nd=None):
    """Rank the columns, choose their number and evaluate on the outer test part.

    Every model is fitted once, even if several rankings lead to the same columns. For the
    proposed ranking (ND) all candidate numbers are computed. For the others the inner loop stops
    when the lower bound reaches -0.03: smaller numbers cannot be chosen by any of the margins.
    """
    near = tuple(m for m in methods if m in NEIGHBORHOOD)
    info = tuple(m for m in methods if m not in NEIGHBORHOOD)
    tasks = [[pool.submit(ranking, f, j, g) for pool, g in ((ranker, near), (cpu, info)) if g]
             for j in range(OUTER+1)]
    varies = cpu.submit(varying_job, f).result()
    orders = []
    for pair in tasks:
        found = {}
        for task in pair:
            found.update(task.result())
        orders.append({m: found[m] for m in methods})
    outer = orders[OUTER]
    if expected_nd is not None and outer['ND'] != expected_nd:
        raise ValueError(f'Fold {f}: ND order differs from the paper')
    outer.update(ALL=list(range(d)), Altman5=altman)
    for i in range(5):          # random controls use columns that vary on the training data
        p = np.random.default_rng(seed(3, f, i)).permutation(len(varies))
        outer[f'Random{i}'] = [varies[k] for k in p]

    cache, lock = {}, Lock()

    def get(j, c, name, k):
        cols = tuple(sorted(orders[j][name][:k]))
        with lock:
            if (j, c, cols) not in cache:
                cache[j, c, cols] = cpu.submit(fit, f, j, c, cols)
            return cache[j, c, cols]

    sizes = [d]+[k for k in GRID if k < d]

    def chain(job):
        name, c = job
        full = name == 'ND'
        if full:
            for k in sizes:
                for j in range(OUTER+1):
                    get(j, c, name, k)
        aucs, stats = {}, {}
        for k in sizes:
            aucs[k] = [get(j, c, name, k).result()[0] for j in range(OUTER)]
            stats[k] = bound(np.subtract(aucs[k], aucs[d]), 1/4)
            if not full and k != d and stats[k]['lower'] <= -.03:
                break
        picks = rules(aucs, stats, full)
        wanted = sizes if full else {r['k'] for r in picks.values()}
        return name, c, picks, stats, {k: get(OUTER, c, name, k).result() for k in wanted}

    out = dict(fold=f, varies=varies, rules={m: {} for m in methods},
               stats={m: {} for m in methods}, metrics={m: {} for m in methods})
    with ThreadPoolExecutor(36) as threads:
        for name, c, picks, stats, values in threads.map(
                chain, [(m, c) for m in methods for c in classifiers]):
            out['rules'][name][c], out['stats'][name][c] = picks, stats
            out['metrics'][name][c] = values
    for name, k in [('ALL', d)]+([('Altman5', len(altman))] if altman else []):
        out['metrics'][name] = {c: {k: get(OUTER, c, name, k).result()} for c in classifiers}
    if 'ND' in methods:
        out['metrics']['Random'] = {}
        for c in classifiers:
            k = out['rules']['ND'][c]['NIT02']['k']
            runs = [get(OUTER, c, f'Random{i}', k) for i in range(5)]
            out['metrics']['Random'][c] = {k: np.mean([t.result() for t in runs], axis=0).tolist()}
    out['orders'] = {m: outer[m] for m in methods}
    return out
