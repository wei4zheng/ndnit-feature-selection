"""ND ranking, random forests and sequential non-inferiority tests.

Run --stage calibrate, then --stage run [--n 1000], then --stage summarize.
--quick alone exercises all three stages with separate files.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import perf_counter

import ndnit                         # set thread limits before importing NumPy
import numpy as np
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from scipy.stats import spearmanr, t as student

from checks_simulation import CUTS, rate
from level_bounds import bounds, level
from ndnit import SEED
from ndnit.models import make_model, prepare, seed
from ndnit.noninferiority import bound, choose
from ndnit.ranking import neighborhood
from simulate import D, K0, DELTA, TOL, SIZES, correlations, draw, means, rng
from simulate_margin import passed
from simulate_ranked import save

SETTINGS = ((2000, .10),)
EDGE = 10
RADIUS = .15
REPS = 1000
GRID_TAILS = [i/10 for i in range(4, 10)]
OUT = Path(__file__).resolve().parent/'supplement_results'


def fold(x, y, train, test, stream, n, i, j):
    """Prepare and rank once, returning a scorer for any prefix of this fold's order."""
    u, a, b = prepare(x, train, test)
    labels = y[train]
    order = neighborhood(u, labels, RADIUS, methods=('ND',))['ND']

    def score(k):
        cols = order[:k]
        model = make_model('RF', seed(stream, n, i, j, k)).fit(a[:, cols], labels)
        return float(roc_auc_score(y[test], model.predict_proba(b[:, cols])[:, 1]))
    return score


def true_job(n, share, tail, ks, stream, c):
    m = round(.8*n)
    g, mu = rng(stream, m, c), means(tail)
    x, y = draw(g, m, share, mu)
    test, labels = draw(g, 20000, .5, mu)
    score = fold(np.vstack((x, test)), np.r_[y, labels], slice(m), slice(m, None),
                 stream, n, c, 0)
    return [score(k) for k in ks]


def truth(pool, n, share, tail, ks, stream, count, offset=0):
    job = partial(true_job, n, share, tail, ks, stream)
    auc = np.array(list(pool.map(job, range(offset, offset+count))))
    losses = auc[:, :1]-auc
    se = losses.std(0, ddof=1)/np.sqrt(count)
    return dict(tail=tail, auc_all=float(auc[:, 0].mean()),
                loss=dict(zip(ks, losses.mean(0).tolist())), loss_se=dict(zip(ks, se.tolist())))


def invert(grid, curve):
    """Last downward crossing and the secant slope of its grid interval."""
    if not np.isfinite(curve).all():
        raise ValueError('nonfinite loss on calibration grid')
    for i in range(len(grid)-2, -1, -1):
        a, b = curve[i:i+2]
        if a >= DELTA >= b and a > b:
            lo, hi = i, i+1
            while lo and curve[lo-1] > curve[lo]:
                lo -= 1
            while hi+1 < len(grid) and curve[hi+1] < curve[hi]:
                hi += 1
            f = PchipInterpolator(curve[lo:hi+1][::-1], grid[lo:hi+1][::-1], extrapolate=False)
            return float(f(DELTA)), (b-a)/(grid[i+1]-grid[i])
    return None


def calibrate(pool, n, share, file, quick):
    grid = [.2, .7, 1.2] if quick else GRID_TAILS
    ks = (D, 15, EDGE, 8)
    curves = {k: [] for k in ks[1:]}
    for tail in grid:
        row = truth(pool, n, share, tail, ks, 31, 4 if quick else 96)
        for k in curves:
            curves[k].append(row['loss'][k])
    result = dict(n=n, share=share, grid=grid, curves=curves, attempts=[])
    save(file, result)
    crossing = invert(grid, curves[EDGE])
    if crossing is None:
        if not quick:
            raise ValueError(f'n={n}: no downward crossing at {EDGE} columns. '
                             f'grid={grid}, curves={curves}')
        result['fallback'] = True
        tail, slope = .55, None
    else:
        tail, slope = crossing
    for offset in (0, 1000):
        row = truth(pool, n, share, tail, SIZES, 32, 6 if quick else 400, offset)
        result['attempts'].append(row)
        gap = row['loss'][EDGE]-DELTA
        if offset or slope is None or abs(gap) <= TOL:
            break
        save(file, result)
        tail -= gap/slope
    result.update(row)
    save(file, result)


def sequential(auc):
    """Evaluate only through the first failure. Keep paired differences for reuse."""
    full = np.asarray(auc(D))
    diffs = {D: full-full}
    stats = {D: bound(diffs[D], 1/4)}
    for k in SIZES[1:]:
        diffs[k] = np.subtract(auc(k), full)
        stats[k] = bound(diffs[k], 1/4)
        if stats[k]['lower'] <= -DELTA:
            break
    return choose(stats, D, DELTA), stats, diffs, full


def run_job(n, share, tail, i):
    x, y = draw(rng(33, n, i), n, share, means(tail))
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=i)
    scores = [fold(x, y, a, b, 33, n, i, j) for j, (a, b) in enumerate(folds.split(x, y))]

    def auc(k):
        return [score(k) for score in scores]

    chosen, stats, diffs, full = sequential(auc)
    if EDGE not in diffs:
        diffs[EDGE] = np.subtract(auc(EDGE), full)
        stats[EDGE] = bound(diffs[EDGE], 1/4)
    return dict(i=i, tail=tail, chosen=chosen, stats=stats, edge_diff=diffs[EDGE].tolist(),
                single=stats[EDGE]['lower'] > -DELTA)


def read_runs(file, tail, reps):
    rows = {}
    if file.exists():
        with file.open(encoding='utf8') as src:
            for line in src:
                row = json.loads(line)
                i = row['i']
                if row['tail'] != tail:
                    raise ValueError(f'{file}: tail mismatch at i={i}')
                if i in rows or i not in range(reps):
                    raise ValueError(f'{file}: duplicate or invalid i={i}')
                rows[i] = row
    return rows


def run(pool, cal, file, reps):
    start = perf_counter()
    rows = read_runs(file, cal['tail'], reps)
    job = partial(run_job, cal['n'], cal['share'], cal['tail'])
    done = len(rows)
    pending = [pool.submit(job, i) for i in range(reps) if i not in rows]
    with file.open('a', encoding='utf8', newline='\n') as dst:
        for future in as_completed(pending):
            dst.write(json.dumps(future.result(), allow_nan=False)+'\n')
            dst.flush()
            done += 1
            if done % 50 == 0 or done == reps:
                print(f'{done}/{reps}  {perf_counter()-start:.1f}s', flush=True)


def stricter(stats, critical):
    """Number chosen from the stored tests if a larger critical value is used.

    A larger critical value fails no later than the stored sequence did, so the stored tests suffice.
    """
    chosen = D
    for k in SIZES[1:]:
        s = stats[str(k)]
        if s['diff']-critical*s['se'] <= -DELTA:
            break
        chosen = k
    return chosen


def summarize(cal, file, reps=REPS):
    rows = read_runs(file, cal['tail'], reps)
    total = len(rows)
    out = {key: cal[key] for key in ('n', 'share', 'tail', 'auc_all', 'loss', 'loss_se')}
    chosen = np.array([r['chosen'] for r in rows.values()])
    loss = np.array([cal['loss'][str(k)] for k in chosen])
    d = [r['edge_diff'] for r in rows.values()]

    def proportion(events):
        return rate(int(np.count_nonzero(events)), total) if total else None

    out.update(reps=total, complete=total == reps,
               counts={k: int((chosen == k).sum()) for k in SIZES},
               median=float(np.median(chosen)) if total else None,
               mean_kept=float(chosen.mean()) if total else None,
               mean_loss=float(loss.mean()) if total else None,
               shortened=proportion(chosen <= EDGE),
               error={cut: proportion(loss >= float(cut)) for cut in CUTS},
               single=proportion([r['single'] for r in rows.values()]),
               correlation=correlations(d) if total > 1 and np.any(np.ptp(d, axis=0)) else None)
    # Descriptions that were not part of the plan: the conservative critical value of Theorem 7,
    # the level under the normal model, and the dependence between mean and standard deviation.
    if total and all('stats' in r for r in rows.values()):
        critical = float(student.isf(.05, 8))                   # r(v-1) = 8 degrees of freedom
        strict = np.array([stricter(r['stats'], critical) for r in rows.values()])
        out['strict'] = dict(critical=critical, shortened=proportion(strict <= EDGE),
                             median=float(np.median(strict)))
    c = out['correlation']
    mean, sd = (np.mean(d, axis=1), np.std(d, axis=1, ddof=1)) if c else (None, None)
    if c and c['within'] < 1 and np.all(sd > 0):
        g = np.random.default_rng([SEED, 9])
        out['normal'] = dict(two_correlations=level(c['within'], c['between']),
                             bounds=list(bounds(c['mean'])))
        out['rank_correlation'] = float(spearmanr(mean, sd)[0])
        out['independent'] = float(np.mean([passed(g.permutation(mean), sd, 1/4).mean()
                                            for _ in range(500)]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--stage', choices=('calibrate', 'run', 'summarize'))
    p.add_argument('--n', type=int, choices=[n for n, _ in SETTINGS])
    p.add_argument('--workers', type=int, default=6, choices=range(1, 21))
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    if not args.quick and not args.stage:
        p.error('specify --stage or --quick')
    if args.n and (args.stage != 'run' or (args.quick and args.n != SETTINGS[0][0])):
        p.error('--n is for --stage run only, and --quick uses the first setting')
    settings = SETTINGS[:1] if args.quick else SETTINGS
    suffix = '_quick' if args.quick else ''
    reps = 6 if args.quick else REPS
    folder = OUT/'pipeline'
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    summary = []
    with ProcessPoolExecutor(args.workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        for n, share in settings:
            if args.n and args.n != n:
                continue
            file = folder/f'calibration_n{n}{suffix}.json'
            runs = folder/f'runs_n{n}{suffix}.jsonl'
            if args.stage in (None, 'calibrate'):
                calibrate(pool, n, share, file, args.quick)
                if args.stage == 'calibrate':
                    continue
            cal = json.loads(file.read_text('utf8'))
            if (cal['n'], cal['share']) != (n, share) or 'tail' not in cal:
                raise ValueError(f'incomplete or inconsistent calibration: {file}')
            if args.stage in (None, 'run'):
                run(pool, cal, runs, reps)
            if args.stage in (None, 'summarize'):
                summary.append(summarize(cal, runs, reps))
    if summary:
        save(OUT/f'simulation_pipeline{suffix}.json', summary)
    print(f'{perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
