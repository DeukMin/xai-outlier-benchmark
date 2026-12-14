"""Outlier treatments applied to the (contaminated) training set.

  none        no treatment
  winsor      clip each column to its [lower, upper] quantiles
  iqr_drop    drop rows with at least one cell outside the IQR fences Q1 - k*IQR, Q3 + k*IQR
  iqr_median  replace only the cells outside the IQR fences with the column median (keeps all rows)
  iforest     drop rows flagged by Isolation Forest
  lof         drop rows flagged by Local Outlier Factor

All thresholds are fitted on the training data passed in; the test set is never used, and detectors do not
know the true contamination rate (contamination="auto").
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

NAMES = ["none", "winsor", "iforest", "lof", "iqr_drop", "iqr_median"]
MIN_ROWS = 20                                                         # minimum rows needed to train


class TreatmentFailed(RuntimeError):
    """Raised when a treatment leaves too few rows (or one class) to train; keeps the row mask."""

    def __init__(self, msg, keep):
        super().__init__(msg)
        self.keep = keep


def _iqr_fences(Xc, k):
    q1, q3 = np.percentile(Xc, [25, 75], axis=0)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def transform(name, X, cols, params, seed):
    """Apply a treatment. Returns (X treated, kept-row mask, edited-cell mask) without checking how many
    rows are left. Shared by apply() and src/detection.py."""
    X = X.copy()
    cols = np.asarray(cols)
    Xc = X[:, cols]
    keep = np.ones(len(X), dtype=bool)
    edited = np.zeros(X.shape, dtype=bool)

    def clip(lo, hi):
        new = np.clip(Xc, lo, hi)
        edited[:, cols] = new != Xc
        X[:, cols] = new

    if name == "none":
        pass
    elif name == "winsor":
        lo, hi = np.quantile(Xc, [params.get("lower", 0.01), params.get("upper", 0.99)], axis=0)
        clip(lo, hi)
    elif name in ("iqr_drop", "iqr_median"):
        lo, hi = _iqr_fences(Xc, params.get("k", 1.5))
        if name == "iqr_median":
            out = (Xc < lo) | (Xc > hi)
            med = np.median(Xc, axis=0)                 # median of the (contaminated) training data
            X[:, cols] = np.where(out, med, Xc)
            edited[:, cols] = out
        else:
            keep = ((Xc >= lo) & (Xc <= hi)).all(axis=1)
    elif name == "iforest":
        det = IsolationForest(n_estimators=params.get("n_estimators", 200),
                              contamination="auto", random_state=seed)
        keep = det.fit_predict(Xc) == 1
    elif name == "lof":
        Z = RobustScaler().fit_transform(Xc)          # LOF is distance-based: scale first
        det = LocalOutlierFactor(n_neighbors=params.get("n_neighbors", 20), contamination="auto")
        keep = det.fit_predict(Z) == 1
    else:
        raise ValueError(f"Unknown treatment '{name}'. Available: {NAMES}")
    return X, keep, edited


def apply(name, X, y, cols, params, seed):
    X, keep, edited = transform(name, X, cols, params, seed)
    # fail only when training is impossible: too few rows or a single class left
    if keep.sum() < MIN_ROWS or len(np.unique(y[keep])) < 2:
        raise TreatmentFailed(f"{name} removed {np.mean(~keep):.1%} of rows, {int(keep.sum())} left", keep)
    return X[keep], y[keep], keep, edited


def flagged_rows(name, X, cols, params, seed):
    """Rows flagged as outliers. IQR: rows with at least one cell outside the fences (same for iqr_drop
    and iqr_median)."""
    if name in ("iqr", "iqr_drop", "iqr_median"):
        Xc = X[:, np.asarray(cols)]
        lo, hi = _iqr_fences(Xc, params.get("k", 1.5))
        return ((Xc < lo) | (Xc > hi)).any(axis=1)
    _, keep, _ = transform(name, X, cols, params, seed)
    return ~keep


def confusion(flagged, contam_rows):
    """Row-level confusion matrix: positive = row with at least one contaminated cell."""
    tp = int((flagged & contam_rows).sum()); fn = int((~flagged & contam_rows).sum())
    fp = int((flagged & ~contam_rows).sum()); tn = int((~flagged & ~contam_rows).sum())
    div = lambda a, b: a / b if b else np.nan
    rec, prec = div(tp, tp + fn), div(tp, tp + fp)
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, recall=rec, precision=prec,
                fpr=div(fp, fp + tn), f1=div(2 * prec * rec, prec + rec) if tp else 0.0,
                flag_frac=float(flagged.mean()))


def detection_stats(keep, contam_rows):
    """Share of contaminated rows caught and of clean rows wrongly dropped."""
    dropped = ~keep
    n_c, n_clean = contam_rows.sum(), (~contam_rows).sum()
    return dict(
        drop_frac=float(dropped.mean()),
        recall_contam=float((dropped & contam_rows).sum() / n_c) if n_c else np.nan,
        precision=float((dropped & contam_rows).sum() / dropped.sum()) if dropped.sum() else np.nan,
        false_drop_clean=float((dropped & ~contam_rows).sum() / n_clean) if n_clean else np.nan,
    )
