"""Supplementary analyses of time splits, constant columns, links and ties."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from ndnit import SEED, cuda, experiment as ex
from ndnit.data import (DATA, LATER, PER_BANKRUPT, RATIOS, TASKS, links, load, paper_ids,
                        records, slovakia, splits)
from ndnit.models import CLASSIFIERS, make_model, metrics, prepare, seed, varying
from ndnit.noninferiority import GRID, bound, choose
from ndnit.ranking import rank
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import read
from temporal import auc

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'supplement_results'
PAPER = ROOT/'paper_results'
S = DATA/'slovakia'


def save(file, result):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False), encoding='utf8')
    tmp.replace(file)
    print('written', file.name, flush=True)


def draw(df, firm, years, rng, used):
    year, bad = df.year.to_numpy(), df.bankrupt.to_numpy()
    chosen = []

    def eligible(label):
        ids = np.flatnonzero((year == t) & (bad == label))
        ids = ids[np.unique(firm[ids], return_index=True)[1]]
        return ids[~np.isin(firm[ids], list(used))]

    for t in years:
        cases = eligible(1)
        used.update(firm[(year <= t) & (bad == 1)])
        controls = rng.choice(eligible(0), PER_BANKRUPT*len(cases), replace=False)
        used.update(firm[controls])
        chosen.extend([cases, controls])
    return np.sort(np.concatenate(chosen))


def sequential(folder, seed):
    """Draw each year using the labels available by that year."""
    df, _ = records(folder)
    rng = np.random.default_rng(seed)
    early = df[df.year <= 2014].reset_index()
    ids = draw(early, links(early, 2014), (2013, 2014), rng, set())
    train = early['index'].to_numpy()[ids]
    firm = links(df)
    test = draw(df, firm, (2015, 2016), rng, set(firm[train]))
    controls = train[df.bankrupt.to_numpy()[train] == 0]
    later = set(firm[(df.year >= 2015) & (df.bankrupt == 1)])
    lost = later.intersection(firm[controls])
    out = df.loc[np.r_[train, test]].copy()
    out['part'] = np.where(out.year <= 2014, 'train', 'test')
    out.attrs.update(training_selections_merged=len(train)-len(set(firm[train])),
                     training_controls_later_bankrupt=len(lost),
                     test_bankrupt_firms_lost=len(lost))
    return out


def indicators(df, scope):
    x = df[RATIOS]
    ref = x[df.year <= 2014] if scope == 'train' else x
    keep = (ref.nunique() > 1) & (ref.isna().mean() <= .3)
    flags = x.loc[:, keep & ref.isna().any()].isna().astype(float).add_suffix('_missing')
    return (pd.concat([x.loc[:, keep], flags], axis=1).to_numpy(float),
            list(x.columns[~keep]), list(flags))


def predict(c, s, a, b, y, cols, keep=False):
    use = sorted(cols if keep else set(cols).intersection(varying(a)))
    model = make_model(c, s).fit(a[:, use], y)
    if c == 'SVM':
        return model.decision_function(b[:, use])
    return model.predict_proba(b[:, use])[:, 1]


def init(x, y, year, backend):
    ex.LIMIT = threadpool_limits(1)
    ex.X, ex.Y, ex.YEAR = x, y, year
    ex.RADIUS, ex.CLIP, ex.BACKEND = .15, True, backend
    ex.partitions.cache_clear()
    ex.arrays.cache_clear()


def scores(j, c, cols, keep):
    train, test = ex.partitions(LATER)[j]
    _, a, b = ex.arrays(LATER, j)
    p = predict(c, seed(2, LATER, j), a, b, ex.Y[train], cols, keep)
    return p if j == ex.OUTER else metrics(ex.Y[test], p)[0]


def select(cpu, orders, keep):
    d = len(orders[-1])
    sizes = [d]+[k for k in GRID if k < d]
    jobs = {(c, k): [cpu.submit(scores, j, c, order[:k], keep)
                     for j, order in enumerate(orders[:-1])]
            for k in sizes for c in CLASSIFIERS}
    stats, picks, fits = {}, {}, []
    for c in CLASSIFIERS:
        values = {k: [job.result() for job in jobs[c, k]] for k in sizes}
        stats[c] = {k: bound(np.subtract(v, values[d]), 1/4) for k, v in values.items()}
        picks[c] = choose(stats[c], d, .02)
        for k in (picks[c], d):
            fits.append(cpu.submit(scores, ex.OUTER, c, orders[-1][:k], keep))
    return stats, picks, np.column_stack([job.result() for job in fits])


def bootstrap(y, scores, rng, reduced):
    groups = [np.flatnonzero(y == i) for i in (0, 1)]
    boot = []
    for _ in range(2000):
        i = np.concatenate([rng.choice(q, len(q)) for q in groups])
        boot.append(auc(y[i], scores[i]))
    point, boot = auc(y, scores), np.array(boot)
    diff = boot[:, ::2]-boot[:, 1::2]
    kept, full = point[::2], point[1::2]

    def means(ids):
        return dict(mean_kept=kept[ids].mean(), mean_all=full[ids].mean(),
                    diff=(kept[ids]-full[ids]).mean(),
                    lower=np.quantile(diff[:, ids].mean(1), .05))

    return dict(firms=len(y), bankrupt=int(y.sum()), kept=kept.tolist(), all=full.tolist(),
                diff_by_classifier=(kept-full).tolist(),
                lower_by_classifier=np.quantile(diff, .05, axis=0).tolist(),
                reduced=means(reduced) if any(reduced) else None, **means(slice(None)))


def temporal(args):
    for s in args.seeds:
        suffix = '_keep_constant' if args.keep_constant else ''
        file = OUT/f'temporal_{args.sample}_{args.columns}_{s}{suffix}.json'
        if file.exists():
            previous = json.loads(file.read_text())['keep_constant']
            print('skip', file.name, 'existing keep_constant =', previous)
            continue
        df = sequential(S, s) if args.sample == 'sequential' else slovakia(S)
        x, dropped, flags = indicators(df, args.columns)
        y, year = df.bankrupt.to_numpy(int), df.year.to_numpy()
        backend = 'cuda' if cuda.available() else 'cpu'
        print(s, x.shape, backend, flush=True)
        data = x, y, year, backend
        init(*data)
        train, test = ex.partitions(LATER)[-1]
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=data) as cpu:
            orders = [ex.rank_job(LATER, j, ('ND',))['ND'] for j in range(ex.OUTER+1)]
            stats, picks, pred = select(cpu, orders, args.keep_constant)
        usable = set(ex.varying_job(LATER))
        kept = {c: len(usable.intersection(orders[-1][:k])) for c, k in picks.items()}
        reduced = [kept[c] < len(usable) for c in CLASSIFIERS]
        out = dict(train=[len(train), int(y[train].sum())], in_use=len(usable), kept=kept,
                   classifiers=CLASSIFIERS, stats=stats, k=picks, dropped=dropped, missing=flags,
                   keep_constant=args.keep_constant, **df.attrs)
        rng = np.random.default_rng(seed(4))
        for name, mask in [('2015-2016', year[test] >= 2015), ('2015', year[test] == 2015),
                           ('2016', year[test] == 2016)]:
            out[name] = bootstrap(y[test][mask], pred[mask], rng, reduced)
        save(file, out)


def forest_rank(f, j, methods):
    if 'RF' not in methods:
        return ex.rank_job(f, j, methods)
    u, a, _ = ex.arrays(f, j)
    v = varying(a)
    rest = np.setdiff1d(np.arange(a.shape[1]), v)
    order = rank(u[:, v], a[:, v], ex.Y[ex.partitions(f)[j][0]], .15,
                 seed(2, f, j), methods)['RF']
    return dict(RF=np.r_[v[order], rest].tolist())


def forest_fit(f, j, c, cols):
    train, test = ex.partitions(f)[j]
    _, a, b = ex.arrays(f, j)
    p = predict(c, seed(2, f, j), a, b, ex.Y[train], cols)
    return metrics(ex.Y[test], p)


def forest(args):
    task = args.task
    flags = 'none' if task == 'T1' else 'add'
    saved = read(PAPER, flags, task)
    x, y, names, altman = load(task, flags)
    methods = tuple(args.methods)
    data = x, y, None, 'cuda' if cuda.available() else 'cpu'
    init(*data)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=data) as cpu, \
         ThreadPoolExecutor(1) as ranker:
        for f in args.folds:
            file = OUT/'forest'/f'{task}_{f:02}.json'
            if file.exists():
                continue
            start = perf_counter()
            z = ex.fold(f, len(names), altman, cpu, ranker, methods, ('RF',),
                        forest_fit, forest_rank, saved[f]['orders']['ND'])
            z.update(seconds=perf_counter()-start, config=dict(task=task, flags=flags,
                     columns=names, methods=methods, seed=SEED, clip=True, radius=.15, altman=altman))
            save(file, z)


def check():
    x, y, _, _ = load('P3', 'add')
    saved = read(PAPER, 'add', 'P3')
    backend = 'cuda' if cuda.available() else 'cpu'
    for f in (4, 6):
        train, test = splits(y, f)[-1]
        u, a, b = prepare(x, train, test)
        s = seed(2, f, ex.OUTER)
        order = rank(u, a, y[train], .15, s, ('ND',), backend)['ND']
        if order != saved[f]['orders']['ND']:
            raise ValueError(f'P3 fold {f}: ND order differs')
        cols = list(range(x.shape[1]))
        v = varying(a)
        print('P3 fold', f, 'ND matches, usable', len(v), 'of', len(cols), flush=True)
        for c in CLASSIFIERS:
            p = predict(c, s, a, b, y[train], cols)
            if c == 'RF':
                random = np.random.default_rng(seed(3, f, 0)).permutation(v)
                q = predict(c, s, a, b, y[train], random)
            else:
                q = predict(c, s, a, b, y[train], cols, True)
            left, right = auc(y[test], np.column_stack([p, q]))
            print(c, 'AUC', left, right, 'absolute difference', abs(left-right),
                  'max prediction difference', abs(p-q).max(), flush=True)


def link_audit():
    df, total = records(S)
    pairs = {}
    firm = links(df, audit=pairs)
    ids = paper_ids(df, firm)
    sample = df.loc[ids]
    groups = pd.DataFrame(dict(firm=firm, year=df.year))
    ambiguous = set(firm[groups.duplicated()])
    healthy = set(firm[ids][sample.bankrupt.to_numpy() == 0])
    cases = set(firm[df.bankrupt == 1])
    n = len(set(firm))

    def counts(frame, keys):
        return frame.groupby(keys).size().reset_index(name='records').to_dict('records')

    missing = sample[RATIOS].isna()
    first = missing.iloc[:, :42].sum(axis=1) > 21
    last = missing.iloc[:, 21:].sum(axis=1) > 21
    return dict(read=total, duplicates=total-len(df), records=counts(df, ['year', 'bankrupt']),
                pairs=pairs, repeated_year_groups=len(ambiguous), firms=n,
                eligible_bankrupt=len(cases), eligible_healthy=n-len(cases),
                sample=counts(sample, ['year', 'sector', 'bankrupt']),
                missing_first42=int(first.sum()), missing_last42=int(last.sum()),
                missing_either=int((first | last).sum()),
                healthy_in_repeated_year_groups=len(healthy & ambiguous))


def expected_recall(y, p):
    n = (len(y)+9)//10
    cut = np.sort(p)[-n]
    above = p > cut
    return (y[above].sum()+(n-above.sum())*y[p == cut].mean())/y.sum()


def tie_fold(z):
    f = z['fold']
    train, test = ex.partitions(f)[-1]
    _, a, b = ex.arrays(f, ex.OUTER)
    result = []
    for c in CLASSIFIERS:
        k = z['rules']['ND'][c]['NIT02']['k']
        for name, n in [('ND', k), ('ALL', a.shape[1])]:
            p = predict(c, seed(2, f, ex.OUTER), a, b, ex.Y[train], z['orders']['ND'][:n], True)
            score, _, stable = metrics(ex.Y[test], p)
            saved = z['metrics'][name][c][str(n)]
            error = abs(score-saved[0])
            if error > 1e-9 or abs(stable-saved[2]) > 1e-9:
                raise ValueError(f'{f} {c} {name}: stored AUC or recall differs')
            result.append([stable, expected_recall(ex.Y[test], p), error])
    return result


def audit(args):
    info = link_audit()
    print('S:', info['read'], 'records,', info['duplicates'], 'duplicates,', info['firms'],
          'firms,', info['repeated_year_groups'], 'groups with repeated years', flush=True)
    x, y, _, _ = load('S', 'add')
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(x, y, None, 'cpu')) as cpu:
        results = np.array(list(cpu.map(tie_fold, read(PAPER, 'add', 'S'))))
    means = results.mean(0)
    ties = dict(max_auc_error=results[:, :, 2].max(),
                max_fold_difference=abs(results[:, :, 0]-results[:, :, 1]).max(),
                max_mean_difference=abs(means[:, 0]-means[:, 1]).max())
    print('Recall at 10%: stable, expected')
    for i, c in enumerate(CLASSIFIERS):
        ties[c] = {}
        for j, name in enumerate(('kept', 'all')):
            stable, expected, _ = means[2*i+j]
            ties[c][name] = dict(stable=stable, expected=expected)
            print(c, name, f'{stable:.6f} {expected:.6f}')
    print('Largest mean difference', ties['max_mean_difference'])
    save(OUT/'audit.json', dict(links=info, ties=ties))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    t = commands.add_parser('temporal')
    t.set_defaults(run=temporal)
    t.add_argument('--seeds', type=int, nargs='+', default=[SEED])
    t.add_argument('--sample', choices=('sequential', 'paper'), default='sequential')
    t.add_argument('--columns', choices=('train', 'all'), default='train')
    t.add_argument('--keep-constant', action='store_true')
    f = commands.add_parser('forest')
    f.set_defaults(run=forest)
    group = f.add_mutually_exclusive_group(required=True)
    group.add_argument('--task', choices=TASKS)
    group.add_argument('--check', action='store_const', dest='run', const=check)
    f.add_argument('--methods', nargs='+', choices=('ND', 'RF'), default=('ND', 'RF'))
    f.add_argument('--folds', nargs='+', type=int, choices=range(20), default=range(20))
    a = commands.add_parser('audit')
    a.set_defaults(run=audit)
    for p in (t, f, a):
        p.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.run == check:
            check()
        else:
            args.run(args)


if __name__ == '__main__':
    main()
