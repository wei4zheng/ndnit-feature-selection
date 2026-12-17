"""Loading of the two UCI data sets and the cross-validation splits."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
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


def load(task, flags='none', data=DATA):
    """Return x, y, column names and the positions of the five Altman ratios.

    flags: 'none' uses the indicators only, 'add' adds one 0/1 column for every
    indicator with missing values, 'only' returns these 0/1 columns alone.
    """
    cfg = TASKS[task]
    df = pd.read_csv(Path(data)/cfg['file'], **cfg['read'])
    df.columns = df.columns.str.strip()
    if 'counts' in cfg and (len(df), df[cfg['target']].sum()) != cfg['counts']:
        raise ValueError(f'{task}: unexpected number of records in {cfg["file"]}')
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


def splits(y, f):
    """Ten inner splits (2 x 5 folds) of outer fold f, followed by the outer split itself."""
    def cv(ids, n, s):
        splitter = RepeatedStratifiedKFold(n_splits=n, n_repeats=2, random_state=s)
        return [(ids[a], ids[b]) for a, b in splitter.split(ids, y[ids])]
    train, test = cv(np.arange(len(y)), 10, seed(0))[f]
    return cv(train, 5, seed(1, f)) + [(train, test)]
