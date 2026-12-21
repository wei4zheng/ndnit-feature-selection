"""Loading of the data sets and the cross-validation splits."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from . import SEED
from .models import seed

DATA = Path(__file__).resolve().parent.parent/'data'
ATTR = [f'Attr{i}' for i in range(1, 65)]
# raw records and bankruptcies in 1year.arff ... 5year.arff
COUNTS = [(7027, 271), (10173, 400), (10503, 495), (9792, 515), (5910, 410)]
TASKS = {'T1': dict(file='taiwan_china/data.csv', target='Bankrupt?', read={}, altman=[
    'Working Capital to Total Assets', 'Retained Earnings to Total Assets',
    'ROA(C) before interest and depreciation before interest', 'Equity to Liability',
    'Total Asset Turnover'])}
for _i, _c in enumerate(COUNTS, 1):     # 1year.arff is five years before the status date (P5)
    TASKS[f'P{6-_i}'] = dict(file=f'poland/{_i}year.arff', target='class', counts=_c,
                             read=dict(comment='@', names=ATTR+['class'], na_values='?'),
                             altman=['Attr3', 'Attr6', 'Attr7', 'Attr8', 'Attr9'])
TASKS['S'] = dict(target='bankrupt', altman=[])     # see slovakia()
PER_BANKRUPT = 40
LATER = 20                                          # number of the split in time, after folds 0-19


RATIOS = [f'V{i}' for i in range(1, 64)]


def records(folder):
    """Return distinct records and the count before removing duplicates."""
    frames = []
    for file in sorted(Path(folder).glob('*bankrupt_*.csv')):
        status, sector, year = file.stem.split('_')[:3]
        part = pd.read_csv(file, sep=';', decimal=',', index_col=0)
        part.insert(0, 'bankrupt', int(status == 'bankrupt'))
        part.insert(1, 'year', 2000+int(year))
        part.insert(2, 'sector', sector)
        frames.append(part)
    if len(frames) != 32:
        raise ValueError(f'{folder}: expected 32 files, found {len(frames)}')
    df = pd.concat(frames, ignore_index=True)
    total = len(df)
    df = df.drop_duplicates(['year']+RATIOS, ignore_index=True)
    return df, total


def links(df, through=2016, audit=None):
    """Link consecutive records up to the given evaluation year."""
    v = df[RATIOS].round(2).fillna(-9e99).to_numpy(float)
    year = df['year'].to_numpy()
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for t in range(2013, through):
        later = defaultdict(list)
        for i in np.flatnonzero(year == t+1):
            later[v[i, :42].tobytes()].append(i)
        counts = np.zeros(len(df), dtype=int)
        for i in np.flatnonzero(year == t):
            for j in later.get(v[i, 21:].tobytes(), ()):
                if audit is not None:
                    counts[i] += 1
                    counts[j] += 1
                parent[find(j)] = find(i)
        if audit is not None:
            n = counts[year == t]
            audit[f'{t}-{t+1}'] = dict(one=int(sum(n == 1)), several=int(sum(n > 1)),
                                       none=int(sum(n == 0)), multiple_parents=int(sum(counts[year == t+1] > 1)))
    return np.array([find(i) for i in range(len(df))])


def paper_ids(df, firm):
    year, bad = df['year'].to_numpy(), df['bankrupt'].to_numpy()
    failed = np.flatnonzero(bad)
    failed = failed[np.argsort(year[failed], kind='stable')]
    failed = failed[np.unique(firm[failed], return_index=True)[1]]
    rng, used, chosen = np.random.default_rng(SEED), set(firm[failed]), [failed]
    for t in (2013, 2014, 2015, 2016):
        ids = np.flatnonzero((year == t) & (bad == 0))
        ids = ids[np.unique(firm[ids], return_index=True)[1]]
        ids = ids[[f not in used for f in firm[ids]]]
        take = rng.choice(ids, PER_BANKRUPT*int((year[failed] == t).sum()), replace=False)
        used.update(firm[take])
        chosen.append(take)
    return np.sort(np.concatenate(chosen))


@lru_cache(1)
def slovakia(folder):
    """Sample of Slovak firms in which every firm occurs once.

    The files hold one record per firm and evaluation year (2013-2016) with 21 ratios for each of
    the three years before. They contain no firm identifier, but the last two years of a record
    reappear as the first two years of the same firm's record one year later, which links them.
    Bankrupt firms enter with their first record marked as bankrupt. For each of them, 40 firms
    that never went bankrupt are drawn from the same evaluation year.
    """
    df, _ = records(folder)
    out = df.loc[paper_ids(df, links(df))]
    return out.reset_index(drop=True)


def load(task, flags='none', data=DATA):
    """Return x, y, column names and the positions of the five Altman ratios.

    flags: 'none' uses the indicators only, 'add' adds one 0/1 column for every
    indicator with missing values, 'only' returns these 0/1 columns alone.
    """
    cfg = TASKS[task]
    if task == 'S':
        df = slovakia(Path(data)/'slovakia').drop(columns=['year', 'sector'])
    else:
        df = pd.read_csv(Path(data)/cfg['file'], **cfg['read'])
    df.columns = df.columns.str.strip()
    if 'counts' in cfg and (len(df), df[cfg['target']].sum()) != cfg['counts']:
        raise ValueError(f'{task}: unexpected number of records in {cfg["file"]}')
    if task != 'S':
        df = df.drop_duplicates()
    y = df.pop(cfg['target']).to_numpy(dtype=int)
    df = df.loc[:, (df.nunique() > 1) & (df.isna().mean() <= .3)]
    if task == 'T1' and (df.shape != (6819, 94) or y.sum() != 220):
        raise ValueError('T1: unexpected data')
    altman = [df.columns.get_loc(c) for c in cfg['altman']]
    if flags != 'none':
        missing = df.loc[:, df.isna().any()].isna().astype(float).add_suffix('_missing')
        if flags == 'only':
            if missing.empty:
                raise ValueError(f'{task} has no missing values')
            df, altman = missing, []
        else:
            df = pd.concat([df, missing], axis=1)
    return df.to_numpy(float), y, list(df.columns), altman


def repeated(y, ids, n, s):
    splitter = RepeatedStratifiedKFold(n_splits=n, n_repeats=2, random_state=s)
    return [(ids[a], ids[b]) for a, b in splitter.split(ids, y[ids])]


def splits(y, f):
    """Ten inner splits (2 x 5 folds) of outer fold f, followed by the outer split itself."""
    train, test = repeated(y, np.arange(len(y)), 10, seed(0))[f]
    return repeated(y, train, 5, seed(1, f)) + [(train, test)]


def out_of_time(y, year):
    """The same for one split in time: firms of 2013-2014 for training, 2015-2016 for testing."""
    train, test = np.flatnonzero(year <= 2014), np.flatnonzero(year >= 2015)
    return repeated(y, train, 5, seed(1, LATER)) + [(train, test)]
