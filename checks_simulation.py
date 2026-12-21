"""Compute simulation rates and Theorem 7 levels (the result key 'theorem6' is kept for compatibility). Run python checks_simulation.py from the repository root."""

import json
import math
from pathlib import Path
from statistics import NormalDist
from level_bounds import bounds, level

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'supplement_results'
CUTS = ['0.0195', '0.0200', '0.0205']
Z = NormalDist().inv_cdf(0.975)


def rate(x, n):
    assert 0 <= x <= n and abs(round(x) - x) < 1e-8
    x = round(x)
    p = x / n
    mid = (x + Z * Z / 2) / (n + Z * Z)
    h = Z * math.sqrt(x * (1 - p) + Z * Z / 4) / (n + Z * Z)
    return dict(count=x, total=n, p=p, wilson95=[max(0, mid - h), min(1, mid + h)])


def load(name):
    return json.loads((ROOT / (name + '.json')).read_text('utf8'))


def key(r):
    return r['n'], r['share'], r['target']


def scenario(r):
    n = r['reps']
    a = {
        k: v
        for k, v in r.items()
        if k
        in (
            'n',
            'share',
            'target',
            'loss',
            'loss_se',
            'loss_full_sample',
            'loss_full_sample_se',
            'chunks',
            'reps',
        )
    }
    if 'chunks' in a:
        a['mc_sets_per_size'] = 100 * a['chunks']
    a['single'] = {k: rate(v * n, n) for k, v in r['single']['proposed'].items()}
    k0 = str(max(int(k) for k, v in r['loss'].items() if v >= 0.02))
    a.update(k0=int(k0), at_k0=a['single'][k0], rules={})
    for name, q in r['rules'].items():
        cnt = q['counts']
        assert sum(cnt.values()) == n
        b = a['rules'][name] = dict(counts=cnt)
        for size, field, check in [
            ('inner', 'loss', 'error'),
            ('full', 'loss_full_sample', 'error_full_sample'),
        ]:
            b[size] = {}
            for c in CUTS:
                s = b[size][c] = rate(sum(x for k, x in cnt.items() if r[field][k] >= float(c)), n)
                if isinstance(q.get(check), dict):
                    assert q[check][c] == s['p']
                elif check in q and c == CUTS[0]:
                    assert q[check] == s['p']
        if 'realized' in q:
            b['realized'] = rate(n * q['realized']['error'], n)
    return a


def metric(r, size='inner', c=CUTS[0], name='proposed'):
    v = r['rules'][name][size]
    return v if size == 'realized' else v[c]


def maxima(rows):
    ans = {}
    for size in ['inner', 'full', 'realized']:
        if size not in rows[0]['rules']['proposed']:
            continue
        for c in (CUTS if size != 'realized' else [CUTS[1]]):
            v = max(metric(r, size, c)['p'] for r in rows)
            ans[size + c] = [
                dict(scenario=key(r), **metric(r, size, c))
                for r in rows
                if metric(r, size, c)['p'] == v
            ]
    return ans


def pair(w, b):
    return [level(w, b, adjusted=j) for j in (False, True)]


def grid():
    best = (-1, 0, 0)
    count = 0
    # Integer constraints for strict positive definiteness and average <= .2
    for i in range(-249, 201):
        lo = max(i, (-1000 - 4 * i) // 5 + 1)
        hi = min((999 + 4 * i) // 5, (1800 - 4 * i) // 5)
        for j in range(lo, hi + 1):
            count += 1
            best = max(best, (level(i / 1000, j / 1000, adjusted=True), i, j))
    assert best[0] < 0.05
    return dict(
        step=0.001,
        points=count,
        max_t8=best[0],
        w=best[1] / 1000,
        b=best[2] / 1000,
        limit_w=0.1,
        limit_b=0.28,
        limit_levels=pair(0.1, 0.28),
    )


def main():
    estimated, fixed, original = map(
        load,
        [
            'supplement_results/simulation_estimated',
            'supplement_results/simulation_fixed',
            'paper_results/simulation',
        ],
    )
    assert [len(x) for x in (estimated, fixed, original)] == [12, 9, 24]
    for r in fixed:
        a = next(t for t in original if key(t) == key(r))
        assert all(a[k] == r[k] for k in ('loss', 'loss_se', 'loss_full_sample', 'single', 'reps'))
        assert all(a['rules'][k]['counts'] == v['counts'] for k, v in r['rules'].items())
    estimated, fixed, original = [
        [scenario(r) for r in rows] for rows in (estimated, fixed, original)
    ]
    target020 = [r for r in estimated if r['target'] == 0.02]
    peaks = {
        k: maxima(v)
        for k, v in zip(
            ['estimated', 'target020', 'fixed', 'original'], [estimated, target020, fixed, original]
        )
    }
    examples = [
        dict(w=w, b=b, average=(4 * w + 5 * b) / 9, levels=pair(w, b))
        for w, b in [(0.2, 0.2), (0.15, 0.24), (0.45, 0)]
    ]
    limits = [bounds(0.2, adjusted=j) for j in (False, True)]
    maximum = grid()
    data = dict(
        estimated=estimated,
        fixed=fixed,
        original=original,
        maxima=peaks,
        scenario_order=['n', 'share', 'target'],
        theorem6=dict(
            r=2,
            v=5,
            c=0.25,
            alpha=0.05,
            level_order=['t9', 't8'],
            examples=examples,
            bounds=limits,
            grid=maximum,
        ),
    )

    file = OUT / 'checks_simulation.json'
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False), encoding='utf8')
    tmp.replace(file)
    print('Estimated, fixed and original scenarios:', len(estimated), len(fixed), len(original))
    print('Grid points:', maximum['points'], 'Maximum t8 level:', maximum['max_t8'])
    print('Written', file.name)


if __name__ == '__main__':
    main()
