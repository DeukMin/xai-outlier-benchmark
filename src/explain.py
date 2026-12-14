"""SHAP values with a fixed clean background.

- xgboost backend: shap.TreeExplainer(feature_perturbation="interventional", model_output="raw").
- mlp backend: DeepSHAP (src/mlp.py).
- sklearn backend: exact interventional Shapley values by enumerating all 2^p coalitions (the same quantity
  as interventional TreeSHAP). Only for p <= 12.
All backends check additivity: sum of SHAP values = raw output - base value.
"""
import itertools
import math

import numpy as np

from .model import raw_output


def fixed_background(X_tr_clean, n, seed):
    rng = np.random.default_rng(20_000 + seed)
    idx = rng.choice(len(X_tr_clean), size=min(n, len(X_tr_clean)), replace=False)
    return X_tr_clean[idx]


def shap_matrix(model, X, background, task, backend, feature_perturbation="interventional", deep_impl="shap"):
    """feature_perturbation: "interventional" (default) or "tree_path_dependent" (ignores the background)."""
    if backend == "mlp":                                   # DeepSHAP (src/mlp.py), same background
        from .mlp import deep_shap
        phi, base = deep_shap(model, X, background, impl=deep_impl)
    elif backend == "xgboost":
        import shap
        if feature_perturbation == "tree_path_dependent":
            ex = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent", model_output="raw")
        else:
            # shap wraps a plain array in maskers.Independent(max_samples=100) and silently keeps only 100
            # background rows. Pass the masker explicitly so that all background rows are used.
            masker = shap.maskers.Independent(background, max_samples=len(background))
            ex = shap.TreeExplainer(model, data=masker,
                                    feature_perturbation="interventional", model_output="raw")
            if len(ex.data) != len(background):
                raise AssertionError(f"TreeExplainer uses {len(ex.data)} background rows, expected {len(background)}")
        phi = np.asarray(ex.shap_values(X, check_additivity=False))
        base = float(np.ravel(ex.expected_value)[0])
    else:
        if feature_perturbation != "interventional":
            raise ValueError("The sklearn backend supports interventional only.")
        f = lambda A: raw_output(model, A, task, backend)
        phi = _exact_shapley(f, X, background)
        base = float(f(background).mean())
    raw = raw_output(model, X, task, backend)
    err = np.max(np.abs(phi.sum(1) + base - raw))
    if err > 1e-3 * max(1.0, np.abs(raw).max()):
        raise AssertionError(f"SHAP values are not additive (error {err:.3g})")
    return phi


def _exact_shapley(f, X, B):
    n, p = X.shape
    if p > 12:
        raise ValueError("The sklearn backend supports p <= 12 only; install xgboost + shap.")
    masks = np.array(list(itertools.product([0, 1], repeat=p)), dtype=bool)
    v = np.empty((len(masks), n))
    for i, m in enumerate(masks):
        rows = np.where(m, X[:, None, :], B[None, :, :]).reshape(-1, p)
        v[i] = f(rows).reshape(n, len(B)).mean(1)
    index = {m.tobytes(): i for i, m in enumerate(masks)}
    w = [math.factorial(s) * math.factorial(p - s - 1) / math.factorial(p) for s in range(p)]
    phi = np.zeros((n, p))
    for i, m in enumerate(masks):
        s = int(m.sum())
        for j in np.flatnonzero(~m):
            m2 = m.copy(); m2[j] = True
            phi[:, j] += w[s] * (v[index[m2.tobytes()]] - v[i])
    return phi
