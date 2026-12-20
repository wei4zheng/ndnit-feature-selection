"""Out-of-time test on the Slovak firms, after  python run.py --task S --flags add --out-of-time

The ranking, the numbers of columns and the models use firms evaluated in 2013-2014 only. The models
are then applied to other firms evaluated in 2015-2016. The lower bound comes from 2000 bootstrap
samples of the test firms, drawn separately for bankrupt and healthy firms.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from ndnit.data import DATA, LATER, load, out_of_time, slovakia
from ndnit.models import CLASSIFIERS, make_model, prepare, seed

ROOT = Path(__file__).resolve().parent


def auc(y, s):
    """AUC for every column of s."""
    r, n1 = rankdata(s, axis=0), y.sum()
    return (r[y == 1].sum(0)-n1*(n1+1)/2)/(n1*(len(y)-n1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--results', type=Path, default=ROOT/'paper_results')
    p.add_argument('--flags', default='add', choices=('none', 'add'))
    p.add_argument('--data', type=Path, default=DATA)
    args = p.parse_args()
    folder = args.results/f'{args.flags}_time'
    z = json.loads((folder/f'S_{LATER}.json').read_text(encoding='utf8'))
    x, y, cols, _ = load('S', args.flags, args.data)
    year = slovakia(args.data/'slovakia')['year'].to_numpy()
    train, test = out_of_time(y, year)[-1]
    _, a, b = prepare(x, train, test)
    order, full, scores, kept = z['orders']['ND'], len(cols), [], {}
    with threadpool_limits(1):       # as in run.py: with more threads the logistic regression differs in the fifth digit
        for c in CLASSIFIERS:
            k = z['rules']['ND'][c]['NIT02']['k']
            kept[c] = len(set(order[:k]) & set(z['varies']))
            for name, n in (('ND', k), ('ALL', full)):
                use = sorted(order[:n])
                clf = make_model(c, seed(2, LATER, 10)).fit(a[:, use], y[train])
                s = clf.decision_function(b[:, use]) if c == 'SVM' else clf.predict_proba(b[:, use])[:, 1]
                scores.append(s)
                saved = z['metrics'][name][c][str(n)][0]
                if abs(auc(y[test], s[:, None])[0]-saved) > 1e-9:
                    raise ValueError(f'{c}, {name}: AUC differs from the stored fold')
    s, t, yt = np.array(scores).T, year[test], y[test]
    g = np.random.default_rng(seed(4))
    out = dict(train=[len(train), int(y[train].sum())], in_use=len(z['varies']), kept=kept)
    for name, use in (('2015-2016', t >= 2015), ('2015', t == 2015), ('2016', t == 2016)):
        v, w = s[use], yt[use]
        groups = [np.flatnonzero(w == i) for i in (0, 1)]
        boot = []
        for _ in range(2000):
            i = np.concatenate([g.choice(q, len(q)) for q in groups])
            boot.append(auc(w[i], v[i]))
        point, boot = auc(w, v), np.array(boot)
        diff = boot[:, ::2]-boot[:, 1::2]
        out[name] = dict(firms=len(w), bankrupt=int(w.sum()), kept=point[::2].tolist(), all=point[1::2].tolist(),
                         mean_kept=point[::2].mean(), mean_all=point[1::2].mean(),
                         diff=(point[::2]-point[1::2]).mean(),
                         lower=float(np.quantile(diff.mean(1), .05)),
                         lower_by_classifier=np.quantile(diff, .05, axis=0).tolist())
    (folder/'summary.json').write_text(json.dumps(out, indent=1, default=float), encoding='utf8', newline='\n')
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
