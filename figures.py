"""Draw the data figures of the paper (Figures 6 and 8-12). Run summarize.py first.

    python figures.py [--results paper_results] [--out figures]

Figure 9 also needs the Polish files in data/ (see get_data.py); it is skipped without them.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from ndnit.data import DATA, TASKS as FILES
from ndnit.noninferiority import GRID
from summarize import CLF, RANKINGS, ROOT, TASKS, TITLE, read

INK, GRAY, LIGHT, LINK, SHADE = '#191919', '#666666', '#e2e2e2', '#cfcfcf', '#fdede4'
BLUE, ORANGE, GREEN = '#257de0', '#e86220', '#00967a'
DASH = dict(ls=(0, (6, 4)), lw=1.1)
POLAND = TASKS[1:]
NAMES = {
    'Attr2': 'Total liabilities / total assets', 'Attr3': 'Working capital / total assets',
    'Attr6': 'Retained earnings / total assets', 'Attr9': 'Sales / total assets',
    'Attr10': 'Equity / total assets', 'Attr13': '(Gross profit + depreciation) / sales',
    'Attr15': '365 × total liabilities / (gross profit + depr.)',
    'Attr20': '365 × inventory / sales', 'Attr21': 'Sales / previous-year sales',
    'Attr22': 'Operating profit / total assets',
    'Attr24': 'Three-year gross profit / total assets',
    'Attr25': '(Equity − share capital) / total assets',
    'Attr27': 'Operating profit / financial expenses', 'Attr29': 'Logarithm of total assets',
    'Attr35': 'Profit on sales / total assets', 'Attr36': 'Total sales / total assets',
    'Attr38': 'Constant capital / total assets', 'Attr39': 'Profit on sales / sales',
    'Attr41': 'Total liabilities / monthly operating cash profit',
    'Attr44': '365 × receivables / sales', 'Attr51': 'Short-term liabilities / total assets',
    'Attr56': '(Sales − cost of products sold) / sales'}
plt.rcParams.update({
    'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8, 'axes.edgecolor': '#b5b5b5',
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': GRAY, 'ytick.color': GRAY,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': .7,
    'xtick.major.width': .7, 'ytick.major.width': .7, 'axes.axisbelow': True, 'pdf.fonttype': 42})


def grid(ax, axis):
    ax.grid(axis=axis, color=LIGHT, lw=.7)


def figure6(S, root):
    """The sequence of tests for the SVM in the first outer fold of P2."""
    z = read(root, 'add', 'P2')[0]
    stats, chosen = z['stats']['ND']['SVM'], z['rules']['ND']['SVM']['NIT02']['k']
    ks = [k for k in sorted(map(int, stats), reverse=True)[1:] if k >= 5]
    mean, low = [[stats[str(k)][n] for k in ks] for n in ('diff', 'lower')]
    fig, ax = plt.subplots(figsize=(7.09, 2.5), layout='constrained')
    grid(ax, 'y')
    ax.axhline(-.02, color=GRAY, **DASH)
    ax.text(-.2, -.0215, 'margin −0.02', va='top', color=GRAY)
    ax.axhspan(min(low)-.006, -.02, color=SHADE, lw=0, zorder=0)
    ax.set_ylim(min(low)-.006, max(mean)+.006)
    ax.plot(mean, '-o', color=BLUE, lw=1.6, ms=6, mec='white', label='Mean difference in AUC')
    ax.plot(low, '-s', color=ORANGE, lw=1.6, ms=5.5, mec='white', label='One-sided 95% lower bound')
    line = dict(arrowstyle='-', color=GRAY, lw=.8)
    if chosen in ks:
        i = ks.index(chosen)
        ax.annotate(f'kept: k* = {chosen}', (i, low[i]), (i+.02, min(low)*.66), ha='center',
                    arrowprops=line)
    stop = next((i for i, v in enumerate(low) if v <= -.02), None)
    if stop is not None:
        ax.annotate('first failure: stop', (stop, low[stop]), (stop+.25, min(low)*.93),
                    ha='center', arrowprops=line)
    ax.set_xticks(range(len(ks)), ks)
    ax.set(xlabel='Number of ranked columns kept, k', ylabel='AUC minus AUC with all columns')
    ax.legend(frameon=False, loc='lower left')
    return fig


def figure8(S, root):
    """Mean AUC of the original indicators, all columns and the kept columns."""
    F, y = S['final'], np.arange(6)[::-1]
    series = [('All original indicators', 'original', 's', ORANGE, 0),
              ('All indicators and columns for missing values', 'all', 'D', GREEN, -.17),
              ('Columns kept by the proposed method', 'kept', 'o', BLUE, .17)]
    fig, ax = plt.subplots(figsize=(7.09, 2.9), layout='constrained')
    grid(ax, 'x')
    for i, k in enumerate(TASKS):
        v = [F[k][key][0] for _, key, *_ in series]
        ax.plot([min(v), max(v)], [y[i]]*2, color=LINK, lw=1.2, zorder=1)
        ax.text(.9515, y[i], f"{F[k]['median']:g} of {F[k]['in_use']:g}", va='center', color=GRAY)
    for label, key, marker, color, shift in series:
        ax.scatter([F[k][key][0] for k in TASKS], y+shift, marker=marker, s=42, color=color,
                   ec='white', lw=.9, label=label, zorder=3)
    ax.text(.9515, 5.62, 'Median kept', va='center', color=GRAY)
    ax.set_yticks(y, [TITLE[k] for k in TASKS])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.set(xlim=(.805, .95), ylim=(-.5, 5.5),
           xlabel='Mean AUC over four classifiers and 20 outer folds')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='outside upper center', ncol=3,
               handletextpad=.3, columnspacing=1.2)
    return fig


def figure9(S, root):
    """Bankruptcy among firms with missing X27, and the gain from the columns for missing values."""
    share = []
    for k in POLAND:
        cfg = FILES[k]
        df = pd.read_csv(DATA/cfg['file'], **cfg['read'])
        gap = df['Attr27'].isna()
        share.append([100*df['class'][m].mean() for m in (gap, ~gap)])
    share, y = np.array(share), np.arange(5)[::-1]
    fig = plt.figure(figsize=(7.09, 2.5))
    gs = fig.add_gridspec(1, 6, width_ratios=[2.2, .12, 1, 1, 1, 1], left=.045, right=.985,
                          top=.84, bottom=.19, wspace=.16)
    ax = fig.add_subplot(gs[0])
    grid(ax, 'x')
    for i, (a, b) in enumerate(share):
        ax.plot([b, a], [y[i]]*2, color=LINK, lw=1.4, zorder=1)
        ax.text(a+1.6, y[i], f'{a:.0f}%', va='center')
        ax.text(b-1.4, y[i], f'{b:.0f}%', va='center', ha='right')
    ax.scatter(share[:, 0], y, marker='^', s=46, color=ORANGE, ec='white', lw=.8, zorder=3,
               label='X27 missing')
    ax.scatter(share[:, 1], y, marker='o', s=38, color=BLUE, ec='white', lw=.8, zorder=3,
               label='X27 reported')
    ax.set(xlim=(-5, 48), ylim=(-.6, 4.6), xlabel='Share of bankrupt firms (%)',
           xticks=[0, 10, 20, 30, 40])
    ax.set_yticks(y, POLAND)
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(.02, .985), ncol=2,
              handletextpad=.1, columnspacing=.9, borderpad=0)
    for i, (c, name) in enumerate(CLF.items()):
        v = [S['final'][k]['by_classifier'][c] for k in POLAND]
        gain = [q['all']-q['original'] for q in v]
        ax = fig.add_subplot(gs[i+2])
        grid(ax, 'x')
        ax.barh(y, gain, height=.56, color=BLUE)
        ax.set(xlim=(0, .19), ylim=(-.6, 4.6))
        ax.set_title(name, fontsize=8, loc='left', pad=5)
        ax.set_xticks([0, .05, .10, .15], ['0', '', '0.1', ''])
        ax.set_yticks(y, POLAND if i == 0 else ['']*5)
        ax.tick_params(axis='y', length=0, labelcolor=INK)
        for j, g in enumerate(gain):
            ax.text(g+.004, y[j], f'{g:.3f}', va='center', fontsize=7.5)
    fig.text(.004, .895, '(a)', weight='bold', fontsize=8.5)
    fig.text(.362, .895, '(b)', weight='bold', fontsize=8.5)
    fig.text(.705, .035, 'Gain in AUC from the columns for missing values', ha='center')
    return fig


def figure10(S, root):
    """Difference from all columns when the same number is kept in every fold."""
    ks = sorted(GRID)
    fig, axes = plt.subplots(2, 3, figsize=(7.09, 3.5), sharex=True, sharey=True,
                             layout='constrained')
    axes[0, 0].set_ylim(-.43, .03)
    for ax, k in zip(axes.ravel(), TASKS):
        v = S['final'][k]
        grid(ax, 'y')
        ax.axhspan(-.43, -.02, color=SHADE, lw=0, zorder=0)
        ax.axhline(-.02, color=GRAY, **DASH)
        ax.plot([v['curve'][str(n)] for n in ks], '-o', color=BLUE, lw=1.6, ms=4.5, mec='white',
                mew=.8)
        ax.set_title(f"{TITLE[k]}, {v['in_use']:g} columns", fontsize=8, loc='left')
        ax.set_xticks(range(len(ks)), ks, fontsize=7)
    axes[0, 0].text(0, -.014, 'margin −0.02', fontsize=7, color=GRAY, va='bottom')
    fig.supxlabel('Number of ranked columns kept (the same number in every fold)', fontsize=8)
    fig.supylabel('Mean AUC minus AUC with all columns', fontsize=8)
    return fig


def figure11(S, root):
    """Lower bounds of nine rankings combined with the same test."""
    names = ('ND', 'FARNRS', 'CI', 'AUC1', 'LASSO', 'mRMR', 'JMI', 'CMIM', 'RF')
    y = np.arange(9)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.9), layout='constrained', sharey=True,
                             sharex=True)
    for ax, v, title in zip(axes, ('final', 'ablation'), (
            '(a) With columns for missing values', '(b) Without columns for missing values')):
        grid(ax, 'x')
        ax.axvspan(-.03, -.02, color=SHADE, lw=0, zorder=0)
        ax.axvline(-.02, color=ORANGE, **DASH)
        ax.axvline(0, color='#b4bac4', lw=.9)
        for i, m in enumerate(names):
            low = [S[v][k]['rankings'][m]['lower'] for k in TASKS if m in S[v][k]['rankings']]
            if not low:
                continue
            ax.plot([min(low), max(low)], [y[i]]*2, color=LINK, lw=1.4, zorder=1)
            ax.scatter(low[:1], y[i:i+1], marker='D', s=30, color=GREEN, ec='white', lw=.8,
                       zorder=3, label='T1 (Taiwan, China)' if i == 0 and v == 'final' else None)
            ax.scatter(low[1:], [y[i]]*(len(low)-1), s=34, color=BLUE, ec='white', lw=.8,
                       zorder=3, label='P1–P5 (Poland)' if i == 0 and v == 'final' else None)
        ax.set_title(title, fontsize=8.5, loc='left', weight='bold')
        ax.set(xlim=(-.024, .004), ylim=(-.6, 8.6))
        ax.set_xticks([-.02, -.015, -.01, -.005, 0], ['−0.020', '−0.015', '−0.010', '−0.005', '0'])
        ax.set_yticks(y, [RANKINGS[m] for m in names])
        ax.tick_params(axis='y', length=0, labelcolor=INK)
    axes[0].text(-.0203, 8.45, 'margin', ha='right', va='center', fontsize=7.5, color=ORANGE)
    fig.supxlabel('One-sided 95% lower bound of the difference in AUC', fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc='outside upper right',
               ncol=2, handletextpad=.2)
    return fig


def figure12(S, root):
    """How often a column is among the first 15 of the proposed ranking on the Polish tasks."""
    F, flag = S['final'], '_missing'
    count = {}
    for k in POLAND:
        for n, v in F[k]['first15'].items():
            count.setdefault(n, {})[k] = v/20
    top = sorted(count, key=lambda n: (-sum(count[n].values()), n))[:18]
    M = np.array([[count[n].get(k, 0) if n in F[k]['columns'] else np.nan for k in POLAND]
                  for n in top])
    labels = []
    for n in top:
        base = n.removesuffix(flag)
        labels.append(base.replace('Attr', 'X')+(' missing: ' if n.endswith(flag) else ': ')
                      + NAMES.get(base, ''))
    fig, ax = plt.subplots(figsize=(7.09, 4.2), layout='constrained')
    cmap = LinearSegmentedColormap.from_list('b', ['#f3f7fc', '#a9cdf3', '#257de0', '#0f4a91'])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(5), POLAND)
    ax.set_yticks(range(len(top)), labels)
    ax.tick_params(length=0, labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(-.5, 5), minor=True)
    ax.set_yticks(np.arange(-.5, len(top)), minor=True)
    ax.grid(which='minor', color='white', lw=1.8)
    ax.tick_params(which='minor', length=0)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, 'n/a' if np.isnan(v) else f'{v:.2f}', ha='center', va='center',
                fontsize=7.5, color='white' if v > .55 else INK)
    bar = fig.colorbar(im, ax=ax, shrink=.6, aspect=25)
    bar.set_label('Share of outer folds')
    bar.outline.set_visible(False)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--results', type=Path, default=ROOT/'paper_results')
    p.add_argument('--out', type=Path, default=ROOT/'figures')
    args = p.parse_args()
    S = json.loads((args.results/'summary.json').read_text(encoding='utf8'))
    args.out.mkdir(parents=True, exist_ok=True)
    for i, draw in {6: figure6, 8: figure8, 9: figure9, 10: figure10, 11: figure11,
                    12: figure12}.items():
        if i == 9 and not (DATA/FILES['P1']['file']).exists():
            print('Figure 9 skipped: run get_data.py first')
            continue
        fig = draw(S, args.results)
        for kind in ('png', 'pdf'):
            fig.savefig(args.out/f'figure{i}.{kind}', dpi=600, facecolor='white')
        plt.close(fig)
        print('written: figure', i)


if __name__ == '__main__':
    main()
