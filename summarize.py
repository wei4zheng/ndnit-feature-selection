"""Compute the numbers of the paper from the fold results.

    python summarize.py                        uses paper_results/ (the folds behind the paper)
    python summarize.py --results results      uses your own runs

Writes tables.md (Tables 1 and 4-12 and other numbers of Sections 5 and 7) and summary.json.
"""
import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
from scipy.stats import t
from ndnit.models import CLASSIFIERS as C
from ndnit.noninferiority import GRID, bound
from ndnit.ranking import METHODS

ROOT = Path(__file__).resolve().parent
DEVELOPMENT = ('T1', 'P5', 'P4', 'P3', 'P2', 'P1')
TASKS = ('S',)+DEVELOPMENT
TITLE = {'S': 'S (Slovakia)', 'T1': 'T1 (Taiwan, China)', **{f'P{i}': f'P{i} (Poland)' for i in range(1, 6)}}
RANKINGS = dict(ND='Proposed ranking', FARNRS='Dependency only', CI='Supervised redundancy only',
                JMI='JMI', CMIM='CMIM', mRMR='mRMR', AUC1='AUC of single columns', LASSO='LASSO',
                RF='Random forest importance')
RULES = dict(NIT02='Proposed test, margin 0.02', NIT01='Proposed test, margin 0.01',
             NIT03='Proposed test, margin 0.03', FIX10='Ten columns', MAX='Highest inner AUC',
             SD1='One standard deviation')
SIMULATED = dict(proposed='Proposed', uncorrected='Proposed, uncorrected',
                 not_significant='No significant difference', highest='Highest inner AUC',
                 one_sd='One standard deviation')
CLF = dict(LR='Logistic regression', SVM='SVM', RF='Random forest', HGB='Gradient boosting')


def read(root, setting, task):
    """All 20 outer folds, from <task>.json or from <task>_00.json ... <task>_19.json."""
    folder = Path(root)/setting
    file = folder/f'{task}.json'
    if file.exists():
        folds = json.loads(file.read_text(encoding='utf8'))
    else:
        folds = [json.loads(f.read_text(encoding='utf8'))
                 for f in sorted(folder.glob(f'{task}_[0-9][0-9].json'))]
    if [z['fold'] for z in folds] != list(range(20)):
        raise SystemExit(f'{folder}: {task} needs 20 folds, found {len(folds)}')
    return folds


def values(folds, name, K=None):
    """Array folds x classifiers x (AUC, PR-AUC, recall at 10%)."""
    return np.array([[z['metrics'][name][c][str(K[i, j])] if K is not None
                      else next(iter(z['metrics'][name][c].values()))
                      for j, c in enumerate(C)] for i, z in enumerate(folds)])


def sizes(folds, name, rule='NIT02'):
    """Chosen numbers: K as used by the classifiers, N without constant columns."""
    K = np.array([[z['rules'][name][c][rule]['k'] for c in C] for z in folds])
    N = np.array([[len(set(z['orders'][name][:k]) & set(z['varies'])) for k in K[i]]
                  for i, z in enumerate(folds)])
    return K, N


def compare(a, b):
    """Corrected comparison of the mean AUC over the classifiers on the 20 outer folds."""
    s = bound((a-b)[:, :, 0].mean(1), 1/9)
    p = 2*t.sf(abs(s['diff']/s['se']), len(a)-1) if s['se'] else 1.
    return dict(diff=s['diff'], lower=s['lower'], p=float(p))


def brief(folds, name, rule='NIT02'):
    K, N = sizes(folds, name, rule)
    V, A = values(folds, name, K), values(folds, 'ALL')
    q = np.percentile(N, [25, 50, 75])
    return dict(auc=V[:, :, 0].mean(), **compare(V, A), median=q[1], quartiles=[q[0], q[2]])


def stability(Z):
    """Index of Nogueira et al. for a folds x columns 0/1 matrix."""
    n, d = Z.shape
    p, k = Z.mean(0), Z.sum(1).mean()
    return None if k in (0, d) else 1-(n/(n-1)*p*(1-p)).mean()/(k/d*(1-k/d))


def task_summary(folds, original):
    """original: folds without columns for missing values."""
    cols = folds[0]['config']['columns']
    K, N = sizes(folds, 'ND')
    V, A, O = values(folds, 'ND', K), values(folds, 'ALL'), values(original, 'ALL')
    kept = np.zeros((20, 4, len(cols)))
    for i, z in enumerate(folds):
        for j in range(4):
            kept[i, j, [f for f in z['orders']['ND'][:K[i, j]] if f in z['varies']]] = 1
    usable = sorted(set().union(*(z['varies'] for z in folds)))
    out = brief(folds, 'ND')
    out.update(gain=compare(A, O), columns=cols, in_use=float(np.median([len(z['varies']) for z in folds])),
               all=A.mean((0, 1)).tolist(), kept=V.mean((0, 1)).tolist(),
               original=O.mean((0, 1)).tolist(), from_original=compare(V, O),
               stability=[stability(kept[:, j][:, usable]) for j in range(4)],
               by_classifier={c: dict(original=O[:, j, 0].mean(), all=A[:, j, 0].mean(),
                                      kept=V[:, j, 0].mean(), median=float(np.median(N[:, j])),
                                      lower=bound((V-A)[:, j, 0], 1/9)['lower'])
                              for j, c in enumerate(C)},
               curve={k: np.mean([[z['metrics']['ND'][c][str(k)][0] for c in C] for z in folds])
                      - A[:, :, 0].mean() for k in GRID},
               first15={cols[f]: sum(f in z['orders']['ND'][:15] for z in folds)
                        for f in usable},
               rules={r: brief(folds, 'ND', r) for r in RULES},
               rankings={m: brief(folds, m) for m in METHODS if m in folds[0]['rules']})
    if 'Random' in folds[0]['metrics']:
        refs = {n: compare(V, values(folds, n)) for n in ('Random', 'Altman5')
                if n in folds[0]['metrics']}
        top = 0
        tests = sorted([(compare(V, O)['p'], 'original')]+[(v['p'], n) for n, v in refs.items()])
        for i, (p, n) in enumerate(tests):              # Holm
            top = max(top, min(1, p*(len(tests)-i)))
            if n in refs:
                refs[n]['p_holm'] = top
        out['references'] = refs
    return out


# --- output ----------------------------------------------------------------------------------

def num(x, digits=4):
    return f'{x:.{digits}f}'


def percent(x, digits=1):
    if not isinstance(x, Decimal):
        x = Decimal(repr(x))
    return f'{(100*x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)}%'


def simulation_percent(v, name, field):
    rule = v['rules'][name]
    counts = rule.get('counts')
    if not counts or (field == 'error' and 'loss' not in v):
        return percent(rule[field])
    if field == 'shortened':
        count = sum(c for k, c in counts.items() if int(k) <= 20)
    else:
        # Use the same loss threshold and tolerance as simulate.py.
        count = sum(c for k, c in counts.items() if v['loss'][k] >= .02-5e-4)
    return percent(Decimal(count)/v.get('reps', sum(counts.values())))


def sign(x):
    return '0.0000' if abs(x) < 5e-5 else f'{x:+.4f}'.replace('-', '−')


def entry(v):
    return f"{v['median']:g} ({sign(v['lower'])}{'*' if v['lower'] <= -.02 else ''})"


def kept(v):
    return f"{v['median']:g} of {v['in_use']:g} ({v['quartiles'][0]:g}–{v['quartiles'][1]:g})"


def table(title, head, rows):
    return '\n'.join([f'**{title}**', '', '| '+' | '.join(head)+' |', '|'+'---|'*len(head)]
                     + ['| '+' | '.join(r)+' |' for r in rows]+['', ''])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--results', type=Path, default=ROOT/'paper_results')
    root = p.parse_args().results
    none = {k: read(root, 'none', k) for k in TASKS}
    # T1 has no missing values, so both versions are the same
    final = {k: none[k] if k == 'T1' else read(root, 'add', k) for k in TASKS}
    S = {v: {k: task_summary(d[k], none[k]) for k in TASKS}
         for v, d in (('final', final), ('ablation', none))}
    F, G = S['final'], S['ablation']
    S['only'] = {k: float(values(read(root, 'only', k), 'Flags')[:, :, 0].mean())
                 for k in TASKS if k != 'T1'}
    S['sensitivity'] = {n: brief(read(root, d, 'P1'), 'ND') for n, d in (
        ('radius 0.10', 'none_r0.1'), ('radius 0.20', 'none_r0.2'),
        ('no winsorizing', 'none_noclip'))}
    heads = [TITLE[k] for k in TASKS]
    later = json.loads((root/'add_time'/'summary.json').read_text(encoding='utf8'))
    simulation = json.loads((root/'simulation.json').read_text(encoding='utf8'))
    s = F['S']
    text = [table('Table 1. Simulation: share of data sets with 20 or fewer of 60 columns',
                  ['Firms', 'Bankrupt', 'True loss']+list(SIMULATED.values())
                  + ['Error of the proposed rule', 'Fold correlation'],
                  [[str(v['n']), percent(v['share'], 0), str(v['target'] or 'none')]
                   + [simulation_percent(v, n, 'shortened') for n in SIMULATED]
                   + [simulation_percent(v, 'proposed', 'error'),
                      num(v['correlation']['mean'], 2)] for v in simulation]),
            table('Table 4. Requirements for the independent data S',
                  ['Requirement', 'Limit', 'Result'],
                  [['H1: AUC, kept minus all columns', 'LB > −0.02',
                    f"{sign(s['diff'])} (LB {sign(s['lower'])})"],
                   ['H2: median number kept', '≤ 30', f"{s['median']:g}"],
                   ['H3: AUC, all columns minus original indicators', 'LB > 0',
                    f"{sign(s['gain']['diff'])} (LB {sign(s['gain']['lower'])})"],
                   ['H4: H1 on later years', 'LB > −0.02',
                    f"{sign(later['2015-2016']['diff'])} (LB {sign(later['2015-2016']['lower'])})"]]),
            table('Table 5. Test on later years (training: 2013-2014)',
                  ['Test years', 'Firms', 'Bankrupt', 'AUC, all', 'AUC, kept', 'Difference', 'LB'],
                  [[n, str(v['firms']), str(v['bankrupt']), num(v['mean_all']),
                    num(v['mean_kept']), sign(v['diff']), sign(v['lower'])]
                   for n in ('2015-2016', '2015', '2016') for v in [later[n]]]),
            table('Table 6. Main results of the proposed method',
                  ['Task', 'AUC, original', 'AUC, all', 'AUC, kept', 'Difference', 'LB',
                   'Median kept (quartiles)'],
                  [[TITLE[k], num(v['original'][0]), num(v['all'][0]), num(v['kept'][0]),
                    sign(v['diff']), sign(v['lower']), kept(v)] for k, v in F.items()]),
            table('Table 7. PR-AUC and recall at 10%',
                  ['Task', 'PR-AUC, original', 'PR-AUC, all', 'PR-AUC, kept',
                   'Recall, original', 'Recall, all', 'Recall, kept'],
                  [[TITLE[k]]+[num(v[n][i], 3) for i in (1, 2) for n in ('original', 'all', 'kept')]
                   for k, v in F.items()]),
            table('Table 8. Results without columns for missing values',
                  ['Task', 'AUC, all', 'AUC, kept', 'Difference', 'LB', 'Median kept (quartiles)'],
                  [[TITLE[k], num(v['all'][0]), num(v['kept'][0]), sign(v['diff']),
                    sign(v['lower']), kept(v)] for k, v in G.items()]),
            table('Table 9. Rules for the number of columns: median number (LB)', ['Rule']+heads,
                  [[name]+[entry(F[k]['rules'][r]) for k in TASKS] for r, name in RULES.items()])]
    for i, v, what, show in ((10, F, 'with', TASKS), (11, G, 'without', DEVELOPMENT)):
        text.append(table(f'Table {i}. Nine rankings with the same test, {what} columns for '
                          'missing values: median number (LB)', ['Ranking']+[TITLE[k] for k in show],
                          [[name]+[entry(v[k]['rankings'][m]) for k in show]
                           for m, name in RANKINGS.items()]))
    text.append(table('Table 12. Results by classifier',
                      ['Task', 'Classifier', 'AUC, original', 'AUC, all', 'AUC, kept', 'LB',
                       'Median kept'],
                      [[TITLE[k], CLF[c], num(v['original']), num(v['all']), num(v['kept']),
                        sign(v['lower'])+('*' if v['lower'] <= -.02 else ''), f"{v['median']:g}"]
                       for k in TASKS for c, v in F[k]['by_classifier'].items()]))
    text.append(table('Section 7.2. Kept columns against reference points',
                      ['Task', 'Random: difference', 'Random: adjusted p', 'Altman: difference',
                       'Altman: adjusted p'],
                      [[TITLE[k]]+[f(v[n][x]) if n in v else '–' for n in ('Random', 'Altman5')
                                   for x, f in (('diff', sign), ('p_holm', '{:.1e}'.format))]
                       for k in TASKS for v in [F[k]['references']]]))
    text.append(table('Section 7.3. Columns for missing values',
                      ['Task', 'All minus original', 'LB', 'Kept minus original', 'LB',
                       'AUC of these columns alone'],
                      [[TITLE[k], sign(F[k]['gain']['diff']), sign(F[k]['gain']['lower']),
                        sign(F[k]['from_original']['diff']),
                        sign(F[k]['from_original']['lower']), num(S['only'][k])]
                       for k in TASKS if k != 'T1']))
    text.append(table('Section 7.7. Stability index of the kept columns', ['Task']+list(CLF.values()),
                      [[TITLE[k]]+['–' if x is None else num(x, 2) for x in F[k]['stability']]
                       for k in TASKS]))
    text.append(table('Section 7.7. Sensitivity on P1 without columns for missing values',
                      ['Setting', 'Median number', 'LB'],
                      [[n, f"{v['median']:g}", sign(v['lower'])]
                       for n, v in S['sensitivity'].items()]))
    note = ('LB: one-sided 95% lower bound of the difference in mean AUC from all columns. '
            '*: −0.02 or below.\n')
    (root/'tables.md').write_text('\n'.join(text)+note, encoding='utf8', newline='\n')
    (root/'summary.json').write_text(json.dumps(S, indent=1, default=float), encoding='utf8',
                                       newline='\n')
    print('written:', root/'tables.md', 'and', root/'summary.json')


if __name__ == '__main__':
    main()
