"""Permutation shadows for the outer training partitions."""
import sys
import json
import hashlib
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault('rich', None)  # Optional console formatting
from ndnit import cuda, SEED
from ndnit.data import load, splits
from ndnit.models import CLASSIFIERS, prepare
from ndnit.ranking import neighborhood
from summarize import read
import numpy as np
from numba import njit

DEST = ROOT / 'supplement_results' / 'diagnostics'
RADIUS = .15
BACKEND = 'cuda' if cuda.available() else 'cpu'


@njit
def longest(x, radius):
    # Longest prefix shared with at least one other row under the radius test.
    n, d = x.shape
    best = np.zeros(n, np.int32)
    for i in range(n):
        for j in range(i):
            k = 0
            while k < d and abs(x[i, k] - x[j, k]) <= radius:
                k += 1
            best[i] = max(best[i], k)
            best[j] = max(best[j], k)
    return best


def singleton(x, order, steps):
    best = longest(np.ascontiguousarray(x[:, order[:max(steps)]]), RADIUS)
    return {str(k): float(np.mean(best < k)) for k in steps}


def summary(rows):
    if isinstance(rows[0], dict):
        return {k: summary([r[k] for r in rows]) for k in rows[0]}
    return dict(median=float(np.median(rows)), minimum=min(rows), maximum=max(rows))


def run(task, index):
    flags = 'none' if task == 'T1' else 'add'
    x, y, names, _ = load(task, flags)
    digest = hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()
    d = len(names)
    rows = []
    for z in read(ROOT/'paper_results', flags, task):
        f = z['fold']
        cfg = z['config']
        assert cfg['columns'] == names and cfg['data_hash'] == digest
        assert cfg['clip'] and cfg['radius'] == RADIUS and cfg['seed'] == SEED
        assert cfg['flags'] == flags and cfg['task'] == task
        train, test = splits(y, f)[-1]
        u = prepare(x, train, test)[0]
        original = z['orders']['ND']
        assert sorted(original) == list(range(d))
        rng = np.random.default_rng([20261221, index, f])
        # Column-wise preprocessing commutes with permutation on the training set.
        a = np.column_stack([u]+[rng.permutation(v) for v in u.T])
        order = neighborhood(a, y[train], RADIUS, ('ND',), BACKEND)['ND']
        assert sorted(order) == list(range(2*d))
        mask = np.array(order) >= d
        ranks = np.arange(1, 2*d+1)
        sizes = {c: z['rules']['ND'][c]['NIT02']['k'] for c in CLASSIFIERS}
        steps = (10, 20, 30)
        stats = dict(first_shadow_rank=int(ranks[mask][0]),
                     shadow_count_top_k={str(k): int(mask[:k].sum()) for k in (10,15,20,30,50)},
                     paper_k=sizes,
                     shadow_count_at_paper_k={c: int(mask[:k].sum()) for c,k in sizes.items()},
                     mean_real_rank=float(ranks[~mask].mean()),
                     mean_shadow_rank=float(ranks[mask].mean()),
                     singleton_with_shadows=singleton(a, order, steps),
                     singleton_without_shadows=singleton(u, original, steps))
        rows.append(dict(fold=f, train_n=len(train), metrics=stats,
                         augmented_order=order, paper_order=original))
        print(task, f, round(perf_counter()-start, 2), flush=True)
    return dict(flags=flags, data_hash=digest, columns=names, d=d, folds=rows,
                summary=summary([r['metrics'] for r in rows]))


if __name__ == '__main__':
    start = perf_counter()
    result = dict(radius=RADIUS, backend=BACKEND, source='paper_results ND NIT02',
                  permutation_seed='default_rng([20261221, zero_based_task_index, fold])',
                  order_indices='0..d-1 real, d..2d-1 corresponding shadows; ranks start at 1',
                  singleton_units='fraction of training rows', tasks={})
    DEST.mkdir(parents=True, exist_ok=True)
    for i, task in enumerate(('S','T1','P1','P2','P3','P4','P5')):
        result['tasks'][task] = run(task, i)
        result['seconds'] = perf_counter()-start
        tmp = DEST/'shadow.tmp'
        tmp.write_text(json.dumps(result, allow_nan=False, indent=2), encoding='utf8')
        tmp.replace(DEST/'shadow.json')
