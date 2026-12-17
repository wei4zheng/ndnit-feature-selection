"""Rankings of the columns.

ND      proposed: gain in neighborhood dependency minus mean supervised redundancy
FARNRS  neighborhood dependency only
CI      supervised redundancy only
JMI, CMIM, mRMR   criteria based on mutual information
AUC1    AUC of single columns
LASSO   order of entry into an L1-penalized logistic regression
RF      random forest importance
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from .models import make_model, varying

NEIGHBORHOOD = ('ND', 'FARNRS', 'CI')
INFORMATION = ('JMI', 'CMIM', 'mRMR')
METHODS = NEIGHBORHOOD+INFORMATION+('AUC1', 'LASSO', 'RF')


def greedy(d, info, score):
    """Add the best column until all are ranked. Ties: higher info, then the original order."""
    ids = np.arange(d)
    order = []
    while ids.size:
        s = score(ids, order)
        tied = ids[s >= s.max()-1e-12]
        k = tied[info[tied] >= info[tied].max()-1e-12][0]
        order.append(int(k))
        ids = ids[ids != k]
    return order


# --- neighborhoods ---------------------------------------------------------------------------

def blocks(groups, radius):
    """Neighborhoods as packed bits, separately for the two classes.

    Returns counts[k][j][p, i] = number of neighbors in class j that firm i of class k has on
    the column pair p, and masks[k][c, i] = neighbors of firm i in the other class on column c.
    """
    def pack(a):
        b = np.packbits(a, axis=1)
        return np.pad(b, ((0, 0), (0, -b.shape[1] % 8))).view(np.uint64)
    d = groups[0].shape[1]
    pairs = [(i, j) for i in range(d) for j in range(i+1)]
    counts, masks = [[None, None], [None, None]], [None, None]
    for k, a in enumerate(groups):
        for j, b in enumerate(groups):
            bits = np.empty((d, len(a), (len(b)+63)//64), dtype=np.uint64)
            for c in range(d):
                for s in range(0, len(a), 192):
                    bits[c, s:s+192] = pack(abs(a[s:s+192, c, None]-b[:, c]) <= radius)
            counts[k][j] = np.array([np.bitwise_count(bits[p] & bits[q]).sum(1, dtype=np.int32)
                                     for p, q in pairs])
            if j != k:
                masks[k] = bits
    return counts, masks


def neighborhood(x, y, radius, methods=NEIGHBORHOOD, backend='cpu'):
    """Rankings ND, FARNRS and CI. x must be scaled to [0,1]."""
    d = x.shape[1]
    groups = [x[y == k] for k in (0, 1)]
    if backend == 'cuda':
        from .cuda import blocks as count
    else:
        count = blocks
    counts, masks = count(groups, radius)
    h = np.empty((d, d))                        # h[i,j] = NH(L | {i,j})
    p = 0
    for i in range(d):
        for j in range(i+1):
            logs = np.empty(len(y))
            for k in (0, 1):
                same = counts[k][k][p]
                logs[y == k] = np.log2((same+counts[k][1-k][p])/same)
            h[i, j] = h[j, i] = logs.mean()
            p += 1
    single = h.diagonal()
    info = np.log2(len(y)/np.bincount(y)[y]).mean()-single
    # ratio[i,j] = 1 - NSR(i | j), so adding its mean equals subtracting the mean redundancy
    ratio = np.divide(single-h, single, out=np.zeros_like(h), where=single >= 1e-12)

    def mixed(bits):                            # firms whose neighborhood has both labels
        return sum(np.count_nonzero(np.any(a, axis=1)) for a in bits)

    def intersect(bits, i):
        return [a & b[i] for a, b in zip(bits, masks)]

    first = np.array([1.-mixed([b[i] for b in masks])/len(y) for i in range(d)])
    out = {}
    for mode in NEIGHBORHOOD:
        if mode not in methods:
            continue
        current = [np.full_like(b[0], np.iinfo(np.uint64).max) for b in masks]

        def score(ids, S):
            nonlocal current
            if not S:
                return (info if mode == 'CI' else first)[ids]
            redundancy = ratio[np.ix_(ids, S)].mean(1)
            if mode == 'CI':
                return redundancy
            current = intersect(current, S[-1])
            active = mixed(current)
            gain = np.zeros(len(ids))
            if active:
                gain = np.array([(active-mixed(intersect(current, i)))/len(y) for i in ids])
            return gain if mode == 'FARNRS' else gain+redundancy
        out[mode] = greedy(d, info, score)
    return out


# --- mutual information ----------------------------------------------------------------------

def bins(x):
    """Ten groups of equal frequency. A 0/1 column keeps its two values.

    Without the special case, a 0/1 column with fewer than 10% ones would fall into one
    single group, because its quantiles are all equal and leave no inner edge.
    """
    def cut(v):
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        if len(edges) == 2:
            return (v > edges[0]).astype(int)
        return np.searchsorted(edges[1:-1], v, side='left')
    return np.array([cut(v) for v in x.T])


def information(x, y, methods=INFORMATION):
    """Rankings JMI, CMIM and mRMR on grouped columns."""
    def entropy(v):
        a = np.bincount(v)
        q = a[a > 0]/len(v)
        return -q@np.log2(q)
    z = bins(x)
    d, n = len(z), y.max()+1
    hy = entropy(y)
    joint, pair = np.empty((d, d)), np.zeros((d, d))
    h = np.array([entropy(v) for v in z])
    for i in range(d):
        for j in range(i+1):
            v = z[i]*10+z[j]
            hv = entropy(v)
            joint[i, j] = joint[j, i] = hy+hv-entropy(v*n+y)        # I({i,j}; L)
            if i != j:
                pair[i, j] = pair[j, i] = h[i]+h[j]-hv              # I(i; j)
    info = joint.diagonal()
    out = {}
    for mode in INFORMATION:
        if mode not in methods:
            continue

        def score(ids, S):
            if not S:
                return info[ids]
            if mode == 'mRMR':
                return info[ids]-pair[np.ix_(ids, S)].mean(1)
            q = joint[np.ix_(ids, S)]
            return q.sum(1) if mode == 'JMI' else (q-info[S]).min(1)
        out[mode] = greedy(d, info, score)
    return out


# --- all rankings ----------------------------------------------------------------------------

def rank(u, a, y, radius, s, methods=METHODS, backend='cpu'):
    """u: training data in [0,1]; a: standardized training data; s: seed of the models."""
    orders = {}
    if set(methods) & set(NEIGHBORHOOD):
        orders.update(neighborhood(u, y, radius, methods, backend))
    if set(methods) & set(INFORMATION):
        v = varying(a)                          # constant columns go last
        rest = np.setdiff1d(np.arange(a.shape[1]), v).tolist()
        for name, o in information(a[:, v], y, methods).items():
            orders[name] = [int(v[i]) for i in o]+rest
    if 'AUC1' in methods or 'LASSO' in methods:
        auc = np.abs(np.array([roc_auc_score(y, v) for v in a.T])-.5)
        orders['AUC1'] = np.argsort(-auc, kind='stable').tolist()
    if 'LASSO' in methods:
        path = []
        for c in np.logspace(-3, 1, 30):
            lr = LogisticRegression(C=c, solver='liblinear', l1_ratio=1, class_weight='balanced',
                                    max_iter=5000, random_state=s)
            coef = abs(lr.fit(a, y).coef_[0])
            path.extend(int(i) for i in np.argsort(-coef, kind='stable')
                        if coef[i] and i not in path)
            if len(path) == a.shape[1]:
                break
        orders['LASSO'] = path+[i for i in orders['AUC1'] if i not in path]
    if 'RF' in methods:
        imp = make_model('RF', s).fit(a, y).feature_importances_
        orders['RF'] = np.argsort(-imp, kind='stable').tolist()
    return {k: orders[k] for k in METHODS if k in methods}
