"""Draw the data figures of the paper (Figures 6, 8, 9 and 12-16). Run summarize.py first.

    python figures.py [--results paper_results] [--out figures]

Figure 13 also needs the Polish files in data/ (see get_data.py); it is skipped without them.
"""
import argparse
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t as student
from ndnit.data import DATA, TASKS as FILES
from ndnit.noninferiority import GRID
from summarize import CLF, DEVELOPMENT, RANKINGS, ROOT, SIMULATED, TASKS, TITLE, read

INK, LIGHT, LINK, SHADE = '#000000', '#E6E6E6', '#C8C8C8', '#FDF0E7'
BLUE, ORANGE, DARK, MID = '#2E6FB7', '#D4601C', '#555555', '#8C8C8C'
DASH = dict(ls=(0, (5, 3)), lw=.8)
POLAND = DEVELOPMENT[1:]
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
# the typeface of the paper; the first of these that is installed is used
_INSTALLED = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
SERIF = next((f for f in ('Palatino Linotype', 'Palatino', 'TeX Gyre Pagella')
              if f in _INSTALLED), 'DejaVu Serif')
plt.rcParams.update({
    'font.family': SERIF,
    'mathtext.fontset': 'custom', 'mathtext.rm': SERIF,
    'mathtext.it': SERIF + ':italic', 'mathtext.bf': SERIF + ':bold',
    'font.size': 8.5, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK, 'axes.spines.right': False, 'axes.spines.top': False,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'axes.axisbelow': True, 'lines.markeredgewidth': .6, 'pdf.fonttype': 42})


def grid(ax, axis):
    ax.grid(axis=axis, color=LIGHT, lw=.5)


def figure6(S, root):
    """The sequence of tests for the SVM in the first outer fold of P2."""
    z = read(root, 'add', 'P2')[0]
    stats, chosen = z['stats']['ND']['SVM'], z['rules']['ND']['SVM']['NIT02']['k']
    ks = [k for k in sorted(map(int, stats), reverse=True)[1:] if k >= 5]
    mean, low = [[stats[str(k)][n] for k in ks] for n in ('diff', 'lower')]
    fig, ax = plt.subplots(figsize=(7.09, 2.5), layout='constrained')
    grid(ax, 'y')
    ax.axhline(-.02, color=INK, **DASH)
    ax.text(-.2, -.0215, 'margin −0.02', va='top', color=INK)
    ax.axhspan(min(low)-.006, -.02, color=SHADE, lw=0, zorder=0)
    ax.set_ylim(min(low)-.006, max(mean)+.006)
    stop = next((i for i, v in enumerate(low) if v <= -.02), None)
    x = np.arange(len(ks))
    end = len(x) if stop is None else stop+1
    for values, marker, color, size, name in (
            (mean, 'o', BLUE, 6, 'Mean difference in AUC'),
            (low, 's', ORANGE, 5.5, 'One-sided 95% lower bound')):
        ax.plot(x[end-1:], values[end-1:], ':'+marker, color=color, alpha=.35,
                lw=1.3, ms=.85*size, mec='white', mew=.6)
        ax.plot(x[:end], values[:end], '-'+marker, color=color, lw=1.3,
                ms=.85*size, mec='white', mew=.6, label=name)
    if stop is not None:
        ax.text((stop+len(x)-1)/2+.5, -.009, 'not tested: values after the first failure',
                ha='center', color=INK)
    line = dict(arrowstyle='-', color=DARK, lw=.6)
    if chosen in ks:
        i = ks.index(chosen)
        ax.annotate(f'kept: k* = {chosen}', (i, low[i]), (i+.02, min(low)*.66), ha='center',
                    arrowprops=line)
    if stop is not None:
        ax.annotate('first failure: stop', (stop, low[stop]), (stop+.25, min(low)*.93),
                    ha='center', arrowprops=line)
    ax.set_xticks(x, ks)
    ax.set(xlabel='Number of ranked columns kept, k', ylabel='AUC minus AUC with all columns')
    ax.legend(frameon=False, loc='lower left')
    return fig


def simulation(root):
    return json.loads((root/'simulation.json').read_text(encoding='utf8'))


def figure8(S, root):
    """Passing a test at the margin by the correlation between folds, and the precision needed."""
    def size(rho, c, j=10):
        kappa = np.sqrt((1/j+rho/(1-rho))/(1/j+c))
        return student.sf(student.ppf(.95, j-1)/kappa, j-1)
    rho = np.linspace(0, .5, 200)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.09, 2.6), layout='constrained')
    grid(ax, 'y')
    ax.plot(rho, size(rho, .25), color=BLUE, lw=1.3, label='Corrected, c = 1/4')
    ax.plot(rho, size(rho, 0), color=ORANGE, lw=1.3, label='Uncorrected, c = 0')
    ax.axhline(.05, color=INK, **DASH)
    ax.plot([.2, .2], [0, size(.2, 0)], color=DARK, ls=':', lw=.8)
    points = [v for v in simulation(root) if v['target'] == .02]
    for i, v in enumerate(points):
        c = v['correlation']['mean']
        for rule, color, marker, area, name in (
                ('proposed', BLUE, 'o', 34, 'Simulation, corrected'),
                ('uncorrected', ORANGE, 's', 32, 'Simulation, uncorrected')):
            prob = v['single'][rule]['20']
            error = 1.96*math.sqrt(prob*(1-prob)/v['reps'])
            ax.errorbar(c, prob, error, color=color, lw=1, capsize=2, zorder=3)
            ax.scatter(c, prob, marker=marker, s=.75*area, color=color, ec='white',
                       lw=.6, zorder=4, label=name if i == 0 else None)
    ax.set(xlim=(0, .5), ylim=(0, .36), xlabel='Correlation between folds',
           ylabel='Probability of passing at the margin')
    ax.set_yticks([0, .05, .1, .2, .3], ['0', '5%', '10%', '20%', '30%'])
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    ax.set_title('(a)', fontsize=8.5, loc='left')
    grid(bx, 'y')
    mean = np.linspace(-.02, .02, 100)
    limit = (.02+mean)/(student.ppf(.95, 9)*math.sqrt(.35))
    bx.fill_between(mean, 0, limit, color='#EEF4FB', lw=0)
    bx.plot(mean, limit, color=BLUE, lw=1.3)
    bx.scatter([0], [.0184], color=BLUE, s=.75*34, ec='white', lw=.6, zorder=4)
    bx.annotate('mean 0: passes if s is below 0.0184', (0, .0184), (-.0185, .0295),
                arrowprops=dict(arrowstyle='-', color=DARK, lw=.6))
    bx.text(.008, .0085, 'list passes', color=INK, ha='center')
    bx.text(-.0115, .0185, 'list fails', color=INK, ha='center')
    bx.set(xlim=(-.02, .02), ylim=(0, .04), xlabel='Mean difference in AUC over the folds',
           ylabel='Standard deviation of the differences, s')
    bx.set_xticks([-.02, -.01, 0, .01, .02], ['−0.02', '−0.01', '0', '0.01', '0.02'])
    bx.set_title('(b)', fontsize=8.5, loc='left')
    return fig


def figure9(S, root):
    """How often five rules keep 20 or fewer columns or choose an unacceptable number."""
    style = dict(not_significant=(DARK, 'v'), one_sd=(DARK, 'D'), highest=(MID, '^'),
                 uncorrected=(ORANGE, 's'), proposed=(BLUE, 'o'))
    data = simulation(root)
    settings = list(dict.fromkeys((v['n'], v['share']) for v in data))
    fig, axes = plt.subplots(2, len(settings), figsize=(7.09, 4.6), sharey=True, sharex=True,
                             layout='constrained', squeeze=False)
    for row, metric in zip(axes, ('shortened', 'error')):
        for ax, (n, share) in zip(row, settings):
            rows = [v for v in data if (v['n'], v['share']) == (n, share) and v['target']]
            x = [v['target'] for v in rows]
            grid(ax, 'y')
            ax.axvspan(.02, .0415, color=SHADE, lw=0, zorder=0)
            ax.axhline(.05, color=INK, **DASH)
            ax.axvline(.02, color=DARK, lw=.6)
            for rule, (color, marker) in style.items():
                ax.plot(x, [v['rules'][rule][metric] for v in rows], marker=marker,
                        ls=(0, (4, 2)) if rule == 'one_sd' else '-', color=color, lw=1.3,
                        ms=.85*5, mec='white', mew=.6, label=SIMULATED[rule])
            if metric == 'shortened':
                ax.set_title(f'{n} firms, {share:.0%} bankrupt', fontsize=8.5, loc='left')
            ax.set(xlim=(.0035, .0415), ylim=(-.02, 1.02))
            ax.set_xticks([.01, .02, .03, .04], ['0.01', '0.02', '0.03', '0.04'])
            ax.set_yticks([0, .05, .25, .5, .75, 1], ['0', '5%', '25%', '50%', '75%', '100%'])
        row[0].get_yticklabels()[0].set_va('top')
    axes[0][0].set_ylabel('(a) 20 or fewer\ncolumns kept')
    axes[1][0].set_ylabel('(b) Unacceptable\nnumber chosen')
    fig.supxlabel('True loss in AUC from keeping 20 of 60 columns', fontsize=8.5)
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, loc='outside upper center',
               ncol=5, handletextpad=.3, columnspacing=.55)
    return fig


def figure12(S, root):
    """Mean AUC of the original indicators, all columns and the kept columns."""
    F, y = S['final'], np.arange(7)[::-1]
    series = [('All original indicators', 'original', 's', ORANGE, 0),
              ('All indicators and missing-value indicators', 'all', 'D', DARK, -.17),
              ('Columns kept by the proposed method', 'kept', 'o', BLUE, .17)]
    fig, ax = plt.subplots(figsize=(7.09, 3.2), layout='constrained')
    grid(ax, 'x')
    ax.axhline(5.5, color='#8C8C8C', lw=.8)
    for i, k in enumerate(TASKS):
        v = [F[k][key][0] for _, key, *_ in series]
        ax.plot([min(v), max(v)], [y[i]]*2, color=LINK, lw=1.0, zorder=1)
        ax.text(.9515, y[i], f"{F[k]['median']:g} of {F[k]['in_use']:g}", va='center', color=INK)
    for label, key, marker, color, shift in series:
        ax.scatter([F[k][key][0] for k in TASKS], y+shift, marker=marker, s=.75*42, color=color,
                   ec='white', lw=.6, label=label, zorder=3)
    ax.text(.9515, 6.62, 'Median kept', va='center', color=INK)
    ax.set_yticks(y, [TITLE[k] for k in TASKS])
    ax.tick_params(axis='y', length=0, labelcolor=INK)
    left = min(F[k][key][0] for k in TASKS for _, key, *_ in series)-.012
    ax.set(xlim=(min(.805, left), .95), ylim=(-.5, 6.5),
           xlabel='Mean AUC over four classifiers and 20 outer folds')
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc='outside upper center', ncol=3,
               handletextpad=.3, columnspacing=1.2)
    return fig


def figure13(S, root):
    """Bankruptcy among firms with missing X27, and the gain from the missing-value indicators."""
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
        ax.plot([b, a], [y[i]]*2, color=LINK, lw=1.0, zorder=1)
        ax.text(a+1.6, y[i], f'{a:.0f}%', va='center')
        ax.text(b-1.4, y[i], f'{b:.0f}%', va='center', ha='right')
    ax.scatter(share[:, 0], y, marker='^', s=.75*46, color=ORANGE, ec='white', lw=.6, zorder=3,
               label='X27 missing')
    ax.scatter(share[:, 1], y, marker='o', s=.75*38, color=BLUE, ec='white', lw=.6, zorder=3,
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
        ax.set_title(name, fontsize=8.5, loc='left', pad=5)
        ax.set_xticks([0, .05, .10, .15], ['0', '', '0.1', ''])
        ax.set_yticks(y, POLAND if i == 0 else ['']*5)
        ax.tick_params(axis='y', length=0, labelcolor=INK)
        for j, g in enumerate(gain):
            ax.text(g+.004, y[j], f'{g:.3f}', va='center', fontsize=8)
    fig.text(.004, .895, '(a)', fontsize=8.5)
    fig.text(.362, .895, '(b)', fontsize=8.5)
    fig.text(.705, .035, 'Gain in AUC from the missing-value indicators', ha='center')
    return fig


def figure14(S, root):
    """Difference from all columns when the same number is kept in every fold."""
    ks = sorted(GRID)
    fig, axes = plt.subplots(2, 4, figsize=(7.09, 3.4), sharex=True, sharey=True,
                             layout='constrained')
    axes[0, 0].set_ylim(-.43, .03)
    axes[1, 0].remove()
    axes[0, 0].tick_params(labelbottom=True)
    axes[1, 1].tick_params(labelleft=True)
    for ax, k in zip([*axes[0], *axes[1, 1:]], TASKS):
        v = S['final'][k]
        grid(ax, 'y')
        ax.axhspan(-.43, -.02, color=SHADE, lw=0, zorder=0)
        ax.axhline(-.02, color=INK, **DASH)
        ax.plot([v['curve'][str(n)] for n in ks], '-o', color=BLUE, lw=1.3, ms=.85*4.5, mec='white',
                mew=.6)
        ax.set_title(TITLE[k], fontsize=8.5, loc='left')
        ax.text(9, -.4, f"{v['in_use']:g} columns in use", ha='right', fontsize=7.5, color=INK)
        ax.set_xticks(range(len(ks)), ks, fontsize=6.5)
    axes[0, 0].text(0, -.014, 'margin −0.02', fontsize=7.5, color=INK, va='bottom')
    fig.supxlabel('Number of ranked columns kept (the same number in every fold)', fontsize=8.5)
    fig.supylabel('Mean AUC minus AUC with all columns', fontsize=8.5)
    return fig


def figure15(S, root):
    """Lower bounds of nine rankings combined with the same test."""
    names = ('ND', 'FARNRS', 'CI', 'AUC1', 'LASSO', 'mRMR', 'JMI', 'CMIM', 'RF')
    style = {'S': ('^', 46, ORANGE), 'T1': ('D', 30, DARK)}
    y = np.arange(9)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.9), layout='constrained', sharey=True,
                             sharex=True)
    for ax, v, title in zip(axes, ('final', 'ablation'), (
            '(a) With missing-value indicators', '(b) Without missing-value indicators')):
        grid(ax, 'x')
        ax.axvspan(-.03, -.02, color=SHADE, lw=0, zorder=0)
        ax.axvline(-.02, color=INK, **DASH)
        ax.axvline(0, color='#808080', lw=.5)
        for i, m in enumerate(names):
            low = {k: S[v][k]['rankings'][m]['lower']
                   for k in (TASKS if v == 'final' else DEVELOPMENT)}
            ax.plot([min(low.values()), max(low.values())], [y[i]]*2, color=LINK, lw=1.0, zorder=1)
            for k, value in low.items():
                marker, size, color = style.get(k, ('o', 34, BLUE))
                ax.scatter(value, y[i], marker=marker, s=.75*size, color=color,
                           ec='white', lw=.6, zorder=4 if k == 'S' else 3)
        ax.set_title(title, fontsize=8.5, loc='left')
        ax.set(xlim=(-.024, .004), ylim=(-.6, 8.6))
        ax.set_xticks([-.02, -.015, -.01, -.005, 0], ['−0.020', '−0.015', '−0.010', '−0.005', '0'])
        ax.set_yticks(y, [RANKINGS[m] for m in names])
        ax.tick_params(axis='y', length=0, labelcolor=INK)
    axes[0].text(-.0197, 8.45, 'margin', ha='left', va='center', fontsize=8, color=INK)
    fig.supxlabel('One-sided 95% lower bound of the difference in AUC', fontsize=8.5)
    handles = [
        plt.Line2D([], [], marker=marker, ls='', ms=.85*size, color=color, mec='white', label=name)
        for marker, size, color, name in (('^', 6.5, ORANGE, 'S (Slovakia)'),
                                          ('D', 5.5, DARK, 'T1 (Taiwan, China)'),
                                          ('o', 6, BLUE, 'P1–P5 (Poland)'))]
    fig.legend(handles=handles, frameon=False, loc='outside upper right', ncol=3, handletextpad=.2)
    return fig


def figure16(S, root):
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
    cmap = LinearSegmentedColormap.from_list('b', ['#F4F8FC', '#B9D2EC', '#2E6FB7', '#1B4577'])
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
                fontsize=8, color='white' if v > .55 else INK)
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
    for i, draw in {6: figure6, 8: figure8, 9: figure9, 12: figure12, 13: figure13, 14: figure14,
                    15: figure15, 16: figure16}.items():
        if i == 13 and not (DATA/FILES['P1']['file']).exists():
            print('Figure 13 skipped: run get_data.py first')
            continue
        fig = draw(S, args.results)
        for kind in ('png', 'pdf'):
            fig.savefig(args.out/f'figure{i}.{kind}', dpi=600, facecolor='white')
        plt.close(fig)
        print('written: figure', i)


if __name__ == '__main__':
    main()
