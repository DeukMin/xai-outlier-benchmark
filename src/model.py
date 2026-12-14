"""Predictive models.

backend = "xgboost": XGBoost.
backend = "mlp":     2-hidden-layer ReLU MLP (src/mlp.py).
backend = "sklearn": scikit-learn gradient boosting; pipeline check only when xgboost/shap are missing.
"""
import json
import pathlib

import numpy as np
from sklearn.model_selection import ParameterSampler


def resolve_backend(name="auto"):
    if name != "auto":
        return name
    try:
        import shap  # noqa: F401
        import xgboost  # noqa: F401
        return "xgboost"
    except ImportError:
        return "sklearn"


XGB_GRID = {"max_depth": [3, 4, 6], "learning_rate": [0.03, 0.1],
            "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0],
            "min_child_weight": [1, 5], "reg_lambda": [1.0, 5.0]}

SKLEARN_DEFAULT = {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8}


def make(task, params, seed, backend):
    if backend == "mlp":                                   # 2-hidden-layer ReLU MLP (src/mlp.py)
        from .mlp import MLPModel
        return MLPModel(task, seed=seed, **params)
    if backend == "xgboost":
        import xgboost as xgb
        cls = xgb.XGBClassifier if task == "classification" else xgb.XGBRegressor
        return cls(**params, random_state=seed, n_jobs=1, tree_method="hist")
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    cls = GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor
    return cls(**params, random_state=seed)


def tune_on_clean(X_tr, y_tr, X_va, y_va, task, backend, n_iter=15, seed=0):
    """Tune once on clean data; the result (including the number of trees) is reused for every condition."""
    if backend != "xgboost":
        return dict(SKLEARN_DEFAULT)
    best = None
    for p in ParameterSampler(XGB_GRID, n_iter=n_iter, random_state=seed):
        m = make(task, {**p, "n_estimators": 2000, "early_stopping_rounds": 50}, seed, backend)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        if best is None or m.best_score < best[0]:
            best = (m.best_score, {**p, "n_estimators": int(m.best_iteration) + 1})
    return best[1]


def get_hparams(ds_name, X_tr, y_tr, X_va, y_va, task, backend, out_dir, n_iter):
    """Load saved hyperparameters if present; otherwise tune and save them."""
    path = pathlib.Path(out_dir) / "hparams" / f"{ds_name}_{backend}.json"
    if path.exists():
        return json.loads(path.read_text())
    hp = tune_on_clean(X_tr, y_tr, X_va, y_va, task, backend, n_iter=n_iter)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hp, indent=2))
    return hp


def default_hparams(ds_name, backend, out_dir, overrides=None):
    """Library default hyperparameters, shared by all datasets; written to <out_dir>/hparams/.
    XGBoost defaults (xgboost >= 2): n_estimators=100, max_depth=6, learning_rate=0.3."""
    if backend == "mlp":
        from .mlp import MLP_DEFAULT
        hp = dict(MLP_DEFAULT) | dict(overrides or {})
    else:
        hp = {} if backend == "xgboost" else dict(SKLEARN_DEFAULT)
    path = pathlib.Path(out_dir) / "hparams" / f"{ds_name}_{backend}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hp, indent=2))
    return hp


def raw_output(model, X, task, backend):
    """Raw output: prediction (regression) or log-odds (classification)."""
    if backend == "mlp":
        return model.raw(X)
    if task == "regression":
        return model.predict(X)
    if backend == "xgboost":
        return model.predict(X, output_margin=True)
    return model.decision_function(X)
