"""Loss of the selected and refitted models, with a fixed or estimated column order.

    python simulate_ranked.py --order estimated
    python simulate_ranked.py --order fixed

--quick uses the first setting at .020. It replays all its seeds for the fixed
order and uses smaller samples for the estimated order. Quick files are separate.
Calibration stays on the nonnegative tail grid. If a target is out of reach,
save the other results before raising an error.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import ndnit                         # set thread limits before importing NumPy
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits
from simulate import (COV, D, DELTA, K0, SETTINGS, SIZES, TOL, correlations, draw,
                      fit, means, rng, rules, run_job, standardize)

HERE = Path(__file__).resolve().parent
ESTIMATED = SETTINGS+((2000, .025),)
TARGETS = (.010, .020, .025)
FIXED = (.015, .020, .025)
QUANTILES = (5, 25, 50, 75, 95)


def ranking(x, y):
    """Absolute departures from chance, in units of the positive rank sum."""
    ranks = rankdata(x, axis=0)
    score = ranks[y == 1].sum(0)-y.sum()*(len(y)+1)/2
    return np.argsort(-abs(score), kind='stable')


def population(x, y, mu, ks, estimated=True):
    """Population AUC for each fitted model, in the training set's column order."""
    if estimated:
        order = ranking(x, y)
        x, mu = x[:, order], mu[order]
    z, _, s = standardize(x)
    auc = {}
    for k in ks:
        w = fit(z[:, :k], y)[1:]/s[:k]
        # Equicorrelation makes every k-column covariance the same.
        auc[k] = float(ndtr(w@mu[:k]/np.sqrt(2*w@COV[:k, :k]@w)))
    return auc


def true_job(n, share, tail, ks, batch, chunk):
    """Use common draws across strengths, separate streams for the two sample sizes."""
    g, mu = rng(1, n, chunk), means(tail)
    rows = []
    for _ in range(batch):
        x, y = draw(g, n, share, mu)
        rows.append(list(population(x, y, mu, ks).values()))
    return np.mean(rows, axis=0)


def truth(pool, n, share, tail, ks, chunks, batch=100):
    job = partial(true_job, n, share, tail, ks, batch)
    auc = np.array(list(pool.map(job, range(chunks))))
    losses = auc[:, :1]-auc
    se = losses.std(0, ddof=1)/np.sqrt(chunks)
    return float(auc[:, 0].mean()), dict(zip(ks, losses.mean(0).tolist())), dict(zip(ks, se.tolist()))


def invert(grid, curve, target):
    """Interpolate only on the increasing run containing the first upward crossing."""
    if not np.isfinite(curve).all():
        raise ValueError('nonfinite calibration loss')
    for i, (a, b) in enumerate(zip(curve, curve[1:])):
        if a <= target <= b and a < b:
            lo, hi = i, i+1
            while lo and curve[lo-1] < curve[lo]:
                lo -= 1
            while hi+1 < len(curve) and curve[hi+1] > curve[hi]:
                hi += 1
            f = PchipInterpolator(curve[lo:hi+1], grid[lo:hi+1], extrapolate=False)
            return float(f(target))
    raise ValueError(f'no increasing bracket for {target:.4f} on [{grid[0]}, {grid[-1]}], '
                     f'peak loss {max(curve):.6f} at tail {grid[np.argmax(curve)]}')


def calibrate(pool, n, share, targets, quick):
    """Extend the positive grid, then check a finer grid around a missed peak."""
    points = {}

    def add(tail):
        _, loss, _ = truth(pool, n, share, tail, (D, K0), 6 if quick else 40, 10 if quick else 100)
        points[tail] = loss[K0]

    step = 6 if quick else 3
    for i in range(0, 121, step):
        add(i/100)
        if points[i/100] >= max(targets):
            if i < 120:
                add((i+step)/100)
            break
        if i >= 60 and max(points.values())-points[i/100] > .003:
            break
    if max(points.values()) < max(targets):
        peak = max(points, key=points.get)
        for i in range(1, 2*step):
            for sign in (-1, 1):
                tail = round(peak+sign*i*.005, 3)
                if tail >= 0:
                    add(tail)
    grid = sorted(points)
    curve = [points[v] for v in grid]
    print('tail, loss at 20:', [(v, round(a, 6)) for v, a in zip(grid, curve)], flush=True)
    return dict(grid=grid, loss=curve, increasing=bool(np.all(np.diff(curve) > 0)))


def inner(x, y, i):
    """Rank within each fold before fitting the eleven candidates."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=i)
    auc = {k: [] for k in SIZES}
    for a, b in folds.split(x, y):
        train, labels = x[a], y[a]
        order = ranking(train, labels)
        z, m, s = standardize(train[:, order])
        test = (x[b][:, order]-m)/s
        positive = y[b] == 1
        n1 = positive.sum()
        for k in SIZES:
            rank = rankdata(test[:, :k]@fit(z[:, :k], labels)[1:])
            auc[k].append((rank[positive].sum()-n1*(n1+1)/2)/(n1*(len(b)-n1)))
    return *rules(auc), np.subtract(auc[K0], auc[D]).tolist()


def job(n, share, tail, estimated, i):
    mu = means(tail)
    x, y = draw(rng(2, i), n, share, mu)
    choices, single, diff = inner(x, y, i) if estimated else run_job(n, share, tail, i)
    ks = sorted({D, *choices.values()}, reverse=True)
    auc = population(x, y, mu, ks, estimated)
    return choices, single, diff, {name: auc[D]-auc[k] for name, k in choices.items()}


def errors(values):
    return {f'{cut:.4f}': float(np.mean(values >= cut)) for cut in (DELTA-TOL, DELTA, DELTA+TOL)}


def summarize(row, got, name):
    chosen = np.array([p[name] for p, *_ in got])
    inner_loss = np.array([row['loss'][k] for k in chosen])
    whole_loss = np.array([row['loss_full_sample'][k] for k in chosen])
    realized = np.array([loss[name] for *_, loss in got])
    q = np.percentile(realized, QUANTILES)
    return dict(counts={k: int((chosen == k).sum()) for k in SIZES},
                shortened=float(np.mean(chosen <= K0)), error=errors(inner_loss),
                error_full_sample=errors(whole_loss), mean_loss=float(inner_loss.mean()),
                mean_loss_full_sample=float(whole_loss.mean()),
                realized=dict(error=float(np.mean(realized >= DELTA)), mean=float(realized.mean()),
                              quantiles=dict(zip(QUANTILES, q.tolist()))))


def check_counts(row, reference):
    for name, rule in reference['rules'].items():
        actual = {str(k): v for k, v in row['rules'][name]['counts'].items()}
        if actual != rule['counts']:
            raise ValueError(f"n={row['n']} target={row['target']} {name} counts differ: "
                             f"{actual} vs {rule['counts']}")


def evaluate(pool, row, reference=None):
    start = perf_counter()
    run = partial(job, row['n'], row['share'], row['tail'], reference is None)
    got = list(pool.map(run, range(row['reps']), chunksize=4))
    row['correlation'] = correlations([d for _, _, d, _ in got])
    row['single'] = {name: dict(zip(SIZES, np.mean([q[name] for _, q, _, _ in got], 0).tolist()))
                     for name in got[0][1]}
    row['rules'] = {name: summarize(row, got, name) for name in got[0][0]}
    if reference is not None:
        check_counts(row, reference)
    print('choices and refits: %.1fs' % (perf_counter()-start), flush=True)


def estimated_row(pool, n, share, target, tail, quick):
    start = perf_counter()
    chunks = 6 if quick else 40
    auc, loss, se = truth(pool, round(.8*n), share, tail, SIZES, chunks)
    whole, loss_n, se_n = truth(pool, n, share, tail, SIZES, chunks)
    print('true losses: %.1fs' % (perf_counter()-start), flush=True)
    return dict(n=n, share=share, target=target, tail=tail, auc_all=auc, auc_all_full_sample=whole,
                loss=loss, loss_se=se, loss_full_sample=loss_n, loss_full_sample_se=se_n,
                chunks=chunks, reps=60 if quick else 2000 if n < 5000 else 1000)


def fixed_row(ref):
    row = {key: ref[key] for key in ('n', 'share', 'target', 'tail', 'auc_all', 'reps')}
    for key in ('loss', 'loss_se', 'loss_full_sample'):
        row[key] = {k: ref[key][str(k)] for k in SIZES}
    return row


def save(file, out):
    temp = file.with_suffix('.tmp')
    temp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding='utf8', newline='\n')
    temp.replace(file)


def calibration(pool, n, share, targets, quick, out):
    """Reuse the grid when resuming a partially completed setting."""
    for row in out:
        if (row['n'], row['share']) == (n, share) and 'calibration' in row:
            return row['calibration']
    start = perf_counter()
    result = calibrate(pool, round(.8*n), share, targets, quick)
    print('calibration: %.1fs' % (perf_counter()-start), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--order', choices=('estimated', 'fixed'), required=True)
    p.add_argument('--workers', type=int, default=6, choices=range(1, 7))
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    estimated = args.order == 'estimated'
    settings, targets = (ESTIMATED, TARGETS) if estimated else (SETTINGS, FIXED)
    if args.quick:
        settings, targets = settings[:1], (DELTA,)
    refs = {}
    if not estimated:
        source = HERE/'paper_results'/'simulation.json'
        refs = {(r['n'], r['share'], r['target']): r for r in json.loads(source.read_text('utf8'))}
    folder = HERE/'supplement_results'
    folder.mkdir(exist_ok=True)
    suffix = '_quick' if args.quick else ''
    file = folder/f'simulation_{args.order}{suffix}.json'
    out = json.loads(file.read_text('utf8')) if file.exists() else []
    done = {(r['n'], r['share'], r['target']) for r in out}
    if not estimated:
        for row in out:
            check_counts(row, refs[row['n'], row['share'], row['target']])
    failures = []
    with ProcessPoolExecutor(args.workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        for n, share in settings:
            pending = [t for t in targets if (n, share, t) not in done]
            if not pending:
                continue
            if estimated:
                curve = calibration(pool, n, share, targets, args.quick, out)
            for target in pending:
                ref = None
                if estimated:
                    try:
                        tail = invert(curve['grid'], curve['loss'], target)
                    except ValueError as exc:
                        failures.append(f'n={n}, share={share}: {exc}')
                        print(failures[-1], flush=True)
                        continue
                    row = estimated_row(pool, n, share, target, tail, args.quick)
                    row['calibration'] = curve
                else:
                    ref = refs[n, share, target]
                    row = fixed_row(ref)
                evaluate(pool, row, ref)
                out.append(row)
                save(file, out)
                print(n, share, 'target', target, 'loss at 20: %.6f' % row['loss'][K0],
                      'realized >= .02:', {a: v['realized']['error'] for a, v in row['rules'].items()},
                      flush=True)
    if failures:
        raise ValueError('\n'.join(failures))


if __name__ == '__main__':
    main()
