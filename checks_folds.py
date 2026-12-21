"""Compute fold and time-split statistics. Run python checks_folds.py from the repository root."""

import json
import numpy as np
from scipy.stats import t
from ndnit.data import records, links
from ndnit.models import CLASSIFIERS as C
from ndnit.noninferiority import bound, choose
from ndnit.ranking import blocks
from summarize import read, values, sizes, TASKS
from supplement import draw, save, OUT, PAPER, S


def lower_bound(x):
    return bound(x, 1 / 9)


def median(x):
    return float(np.median(x))


def span(x):
    return [min(x), max(x)]


def fold_results():
    h2, fixed, intervals, performance, columns = {}, {}, {}, {}, {}
    fixed50 = {}
    total = over30 = all_columns = effective_sum = 0
    for task in TASKS:
        folds = read(PAPER, 'none' if task == 'T1' else 'add', task)
        d = len(folds[0]['config']['columns'])
        selected, effective = sizes(folds, 'ND')
        total += selected.size
        over30 += int((selected > 30).sum())
        all_columns += int((selected == d).sum())
        effective_sum += int(effective.sum())
        baseline = values(folds, 'ALL')
        chosen = values(folds, 'ND', selected)
        h = h2[task] = {}
        # Reproduce the saved selections before applying the stricter critical value.
        for df in (9, 8):
            critical = t.ppf(0.95, df)
            reselected = selected.copy()
            for i, z in enumerate(folds):
                for j, c in enumerate(C):
                    stats = z['stats']['ND'][c]
                    assert stats.keys() == z['metrics']['ND'][c].keys()
                    s = {
                        int(k): dict(lower=v['diff'] - critical * v['se'])
                        for k, v in stats.items()
                    }
                    reselected[i, j] = choose(s, d, 0.02)
                    if task == 'S' and i == 0 and c == 'RF':
                        h['RF30_t' + str(df)] = s[30]['lower']
            if df == 9:
                assert np.array_equal(reselected, selected)
            h['t' + str(df)] = dict(
                count=int((reselected <= 30).sum()),
                median_nominal=median(reselected),
                median_in_use=median([
                    len(set(z['orders']['ND'][:k]).intersection(z['varies']))
                    for z, row in zip(folds, reselected) for k in row
                ]),
                **lower_bound((values(folds, 'ND', reselected) - baseline)[:, :, 0].mean(1))
            )
        h['changes'] = [
            [int(i), C[j], int(selected[i, j]), int(reselected[i, j])]
            for i, j in zip(*np.where(selected != reselected))
        ]
        for length, table in ((30, fixed), (50, fixed50)):
            first = values(folds, 'ND', np.full_like(selected, length))
            table[task] = {
                c: dict(
                    fixed=lower_bound((first - baseline)[:, j, 0]),
                    rule=lower_bound((chosen - baseline)[:, j, 0]),
                    median=median(effective[:, j]),
                )
                for j, c in enumerate(C)
            }
        intervals[task] = dict(ND=median(effective))
        for name in ('FARNRS', 'CI', 'RF'):
            k, n = sizes(folds, name)
            b = lower_bound((chosen - values(folds, name, k))[:, :, 0].mean(1))
            intervals[task][name] = dict(
                median=median(n),
                diff=b['diff'],
                ci=(b['diff'] + np.array([-1, 1]) * t.ppf(0.975, 19) * b['se']).tolist(),
            )
        performance[task] = {
            key: [a[:, :, j].mean() for a in (baseline, chosen)]
            for j, key in [(1, 'AP'), (2, 'recall10')]
        }
        v = [len(z['varies']) for z in folds]
        columns[task] = dict(
            d=d,
            v=v,
            median=median(v),
            short=int((selected < d).sum()),
            constant=int(((selected < d) & (effective < selected)).sum()),
        )
    h2['total'] = sum(len(x['changes']) for x in h2.values())
    intervals['range'] = span(
        [e for r in intervals.values() for name in ('FARNRS', 'CI', 'RF') for e in r[name]['ci']]
    )
    h2.update(total_selections=total)

    return dict(
        h2=h2, fixed_30=fixed, fixed_50=fixed50,
        selection_summary=dict(over_30=over30, all_columns=all_columns,
                               mean_in_use=effective_sum / total),
        ranking_intervals=intervals, performance=performance, columns=columns
    )


def temporal_results():
    temporal, splits = {}, {}
    data, _ = records(S)
    early = data[data.year <= 2014].reset_index()
    g = links(early, 2014)
    full = links(data)
    later = set(full[(data.year >= 2015) & (data.bankrupt == 1)])
    for f in sorted(OUT.glob('*.json')):
        if not f.name.startswith(('temporal_', 'reproduction_')):
            continue
        z = json.loads(f.read_text(encoding='utf8'))
        a = z['2015-2016']
        short = [c for c in C if z['kept'][c] < z['in_use']]
        assert np.isclose(np.mean(a['diff_by_classifier']), a['diff'])
        if short:
            assert np.isclose(
                np.mean([a['diff_by_classifier'][C.index(c)] for c in short]), a['reduced']['diff']
            )
        temporal[f.stem] = dict(
            short=short,
            columns=z['kept'],
            **{k: z[k] for k in ['k', 'keep_constant', 'in_use', 'classifiers']},
            **a
        )
        if 'sequential' in f.name and not z['keep_constant']:
            seed = int(f.stem[-8:])
            ids = early['index'].to_numpy()[
                draw(early, g, (2013, 2014), np.random.default_rng(seed), set())
            ]
            unique = len(set(full[ids]))
            lost = len(later.intersection(full[ids[data.bankrupt.to_numpy()[ids] == 0]]))
            assert [len(ids), len(ids) - unique, lost] == [
                z['train'][0],
                z['training_selections_merged'],
                z['test_bankrupt_firms_lost'],
            ]
            splits[seed] = dict(records=len(ids), groups=unique, gap=len(ids) - unique, lost=lost)
    seq = [a for k, a in temporal.items() if 'sequential' in k and not a['keep_constant']]
    assert len(seq) == 10
    ranges = {}
    for key, field in [('diff', 'diff_by_classifier'), ('lower', 'lower_by_classifier')]:
        ranges['four_model_mean_' + key] = span([a[key] for a in seq])
        ranges['shortened_mean_' + key] = span([a['reduced'][key] for a in seq])
        ranges['shortened_individual_' + key] = span(
            [a[field][j] for a in seq for j, c in enumerate(C) if c in a['short']]
        )
    temporal['ranges'] = ranges
    splits['gap_range'] = span([v['gap'] for v in splits.values()])

    return temporal, splits


def xor_example():
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = x[:, 0] ^ x[:, 1]
    x = x.clip(*np.quantile(x, [0.01, 0.99], axis=0))
    x = (x - x.min(0)) / np.ptp(x, axis=0)
    counts, _ = blocks([x[y == i] for i in range(2)], 0.15)

    return dict(
        zip(['x1', 'joint', 'x2'], 1 - sum((counts[i][1 - i] > 0).sum(1) for i in range(2)) / 4)
    )


def main():
    result = fold_results()
    result['temporal'], result['strict_splits'] = temporal_results()
    result['xor'] = xor_example()
    print('Selections changed:', result['h2']['total'])
    print('Ranking interval range:', result['ranking_intervals']['range'])
    save(OUT / 'checks_folds.json', result)


if __name__ == '__main__':
    main()
