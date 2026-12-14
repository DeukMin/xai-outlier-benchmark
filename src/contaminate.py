import numpy as np
from sklearn.covariance import MinCovDet

def _scale(X, cols):
    q1, q3 = np.percentile(X[:, cols], [25, 75], axis=0)
    iqr = q3 - q1
    if np.any(iqr == 0):
        raise ValueError("A column to contaminate has IQR = 0; remove it from the list.")
    return q1, q3, iqr

def cellwise(X, cols, rate, k, rng):
    """Contaminate a fraction `rate` of all cells in columns `cols`."""
    X = X.copy(); n = len(X); cols = np.asarray(cols)
    q1, q3, iqr = _scale(X, cols)
    mask = np.zeros(X.shape, dtype=bool)
    n_cells = int(round(rate * n * len(cols)))
    flat = rng.choice(n * len(cols), size=n_cells, replace=False)
    rows, j = flat // len(cols), flat % len(cols)
    up = rng.random(n_cells) < 0.5
    jitter = rng.uniform(0, 1, n_cells) * iqr[j]
    X[rows, cols[j]] = np.where(up, q3[j] + k * iqr[j] + jitter,
                                    q1[j] - k * iqr[j] - jitter)
    mask[rows, cols[j]] = True
    return X, mask

def rowwise(X, cols, rate, k, frac_features, rng):
    """Contaminate a fraction `rate` of rows; in each, a fraction `frac_features` of `cols`, same direction."""
    X = X.copy(); n = len(X); cols = np.asarray(cols)
    q1, q3, iqr = _scale(X, cols)
    mask = np.zeros(X.shape, dtype=bool)
    m = max(1, int(round(frac_features * len(cols))))
    for r in rng.choice(n, size=int(round(rate * n)), replace=False):
        j = rng.choice(len(cols), size=m, replace=False)
        sign = rng.choice([-1, 1])
        jitter = rng.uniform(0, 1, m) * iqr[j]
        X[r, cols[j]] = np.where(sign > 0, q3[j] + k * iqr[j] + jitter,
                                            q1[j] - k * iqr[j] - jitter)
        mask[r, cols[j]] = True
    return X, mask

def multivariate(X, group, rate, rng, pool_factor=5):
    """Break the dependence structure within `group`: each column takes its value from another random row
    (marginals unchanged); keep the rows with the largest robust Mahalanobis distance."""
    X = X.copy(); n = len(X); group = np.asarray(group)
    n_out = int(round(rate * n))
    mcd = MinCovDet(random_state=0).fit(X[:, group])   # fitted on clean data
    cand = rng.choice(n, size=min(n, pool_factor * n_out), replace=False)
    new = np.column_stack([X[rng.choice(n, size=len(cand)), g] for g in group])
    d = mcd.mahalanobis(new)
    keep = np.argsort(-d)[:n_out]
    rows = cand[keep]
    X[np.ix_(rows, group)] = new[keep]
    mask = np.zeros(X.shape, dtype=bool); mask[np.ix_(rows, group)] = True
    return X, mask

def row_contamination(mask):
    return float(mask.any(axis=1).mean())
