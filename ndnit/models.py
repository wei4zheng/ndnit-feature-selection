"""Preprocessing, classifiers and performance measures."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from . import SEED

CLASSIFIERS = ('LR', 'SVM', 'RF', 'HGB')


def seed(*ids):
    return int(np.random.SeedSequence([SEED, *ids]).generate_state(1)[0])


def prepare(x, train, test, clip=True):
    """Impute, winsorize and scale with values from the training part only.

    Returns the training data in [0,1] (for neighborhoods) and the standardized
    training and test data (for everything else).
    """
    a, b = x[train], x[test]
    median = np.nan_to_num(np.nanmedian(a, axis=0))
    a, b = [np.where(np.isnan(z), median, z) for z in (a, b)]
    if clip:
        lo, hi = np.quantile(a, [.01, .99], axis=0)
        a, b = a.clip(lo, hi), b.clip(lo, hi)
    scale = StandardScaler().fit(a)
    width = np.ptp(a, axis=0)
    return (a-a.min(0))/np.where(width == 0, 1, width), scale.transform(a), scale.transform(b)


def varying(a):
    """Columns that are not constant. Winsorizing makes rare 0/1 columns constant."""
    return np.flatnonzero(np.ptp(a, axis=0) > 1e-12)


def make_model(name, s):
    kw = dict(class_weight='balanced', random_state=s)
    if name == 'LR':
        return LogisticRegression(C=1, max_iter=5000, **kw)
    if name == 'SVM':
        return SVC(kernel='rbf', C=1, gamma='scale', **kw)
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features='sqrt',
                                      n_jobs=1, **kw)
    if name == 'HGB':
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                              l2_regularization=1, early_stopping=False, **kw)
    raise ValueError(name)


def metrics(y, score):
    """AUC, PR-AUC, and recall among the 10% of firms with the highest score."""
    top = np.argsort(-score, kind='stable')[:(len(y)+9)//10]
    return [float(roc_auc_score(y, score)), float(average_precision_score(y, score)),
            float(y[top].sum()/y.sum())]
