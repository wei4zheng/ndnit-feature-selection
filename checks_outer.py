"""Check sensitivity to the outer correction. Run python checks_outer.py from the repository root."""

import json
import numpy as np
from scipy.stats import t
from ndnit.models import CLASSIFIERS as C
from ndnit.noninferiority import bound
from summarize import read, values, sizes, sign, num, TASKS, TITLE, CLF, RANKINGS
from supplement import save, OUT, PAPER


J = 20
LIMIT = -0.02


def level(rho, c=1 / 9):
    """Rejection probability at the margin under equal fold correlations."""
    scale = np.sqrt((1 + J * c) * (1 - rho) / (1 + (J - 1) * rho))
    return float(t.sf(t.ppf(0.95, J - 1) * scale, J - 1))


def compare(x, ref):
    base = bound(x, 1 / 9)
    row = dict(diff=base['diff'], lower_1_9=base['lower'], lower_1_4=bound(x, 1 / 4)['lower'])
    if (sign(row['diff']), sign(row['lower_1_9'])) != (sign(ref['diff']), sign(ref['lower'])):
        raise ValueError(f'Summary mismatch: {row}')
    return row


def table(text, number):
    lines = text.split(f'**Table {number}.')[1].split('**')[1].strip().splitlines()
    return [line.strip('| ').split(' | ') for line in lines[2:]]


def counts(rows):
    result = {}
    for ratio, field in [('1/9', 'lower_1_9'), ('1/4', 'lower_1_4')]:
        failed = [key for key, row in rows.items() if row[field] <= LIMIT]
        result[ratio] = dict(passed=len(rows) - len(failed), failed=len(failed), combinations=failed)
    return result


def main():
    summary = json.loads((PAPER/'summary.json').read_text(encoding='utf8'))['final']
    text = (PAPER/'tables.md').read_text(encoding='utf8')
    six, ten, twelve = [table(text, n) for n in (6, 10, 12)]
    average, classifiers, rankings = {}, {}, {}
    for i, task in enumerate(TASKS):
        folds = read(PAPER, 'none' if task == 'T1' else 'add', task)
        baseline = values(folds, 'ALL')[:, :, 0]
        ref = summary[task]
        for k, method in enumerate(RANKINGS):
            selected, _ = sizes(folds, method)
            kept = values(folds, method, selected)[:, :, 0]
            delta = kept - baseline
            # Average within folds before estimating the standard error.
            row = compare(delta.mean(1), ref['rankings'][method])
            rankings[f'{task}/{method}'] = row
            if ten[k][0] != RANKINGS[method] or ten[k][i + 1].split('(')[1].rstrip('*) ') != sign(row['lower_1_9']):
                raise ValueError(f'Table 10 mismatch: {task}/{method}')
            if method != 'ND':
                continue
            average[task] = compare(delta.mean(1), ref)
            if six[i][0] != TITLE[task] or six[i][4:6] != [sign(row['diff']), sign(row['lower_1_9'])]:
                raise ValueError(f'Table 6 mismatch: {task}')
            for j, clf in enumerate(C):
                key = f'{task}/{clf}'
                v = ref['by_classifier'][clf]
                # Table 12 reports both AUCs but no separate difference.
                result = compare(delta[:, j], dict(diff=v['kept'] - v['all'], lower=v['lower']))
                classifiers[key] = result
                cells = twelve[i * len(C) + j]
                auc = [num(baseline[:, j].mean()), num(kept[:, j].mean())]
                if (cells[0] != TITLE[task] or cells[1] != CLF[clf]
                        or cells[3:5] != auc or auc != [num(v['all']), num(v['kept'])]
                        or cells[5].rstrip('*') != sign(result['lower_1_9'])):
                    raise ValueError(f'Table 12 mismatch: {key}')

    h1 = average['S']
    save(OUT/'checks_outer.json', dict(
        folds=J, df=J - 1, confidence=0.95, limit=LIMIT,
        table6=average, table12=classifiers, rankings=rankings,
        counts=dict(table6=counts(average), table12=counts(classifiers), rankings=counts(rankings)),
        S_1_4=dict(H1=dict(diff=h1['diff'], lower=h1['lower_1_4'], passed=h1['lower_1_4'] > LIMIT),
                   H4='Not applicable: bootstrap on later years.'),
        levels_1_9={f'{rho:.2f}': level(rho) for rho in (0.10, 0.15, 0.20)},
        matches_at_four_decimals=dict(summary=True, tables=[6, 10, 12])
    ))


if __name__ == '__main__':
    main()
