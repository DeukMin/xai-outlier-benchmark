"""Dataset loaders and the choice of columns that may be contaminated.

  Classification: Adult, Bank Marketing, Breast Cancer, Diabetes (Pima Indians)
  Regression:     California Housing, Concrete Compressive Strength, Energy Efficiency, Bike Sharing

- Only numeric features are contaminated. Categorical features are kept as integer codes or one-hot
  encoded (string columns) and are never contaminated.
- Numeric columns with IQR = 0 cannot be contaminated with Q1 - k*IQR / Q3 + k*IQR and are excluded
  (listed in T1).
- Missing values stay NaN here; they are imputed after the split, from the training set (src/run.py).

Each loader returns a dict: X (DataFrame), y (ndarray), task, categorical (list of categorical column names).
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- helpers
def _uci(uci_id):
    """Fetch a UCI dataset with ucimlrepo (needs internet on first use)."""
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as e:
        raise ImportError("Requires: pip install ucimlrepo") from e
    ds = fetch_ucirepo(id=uci_id)
    return ds.data.features.copy(), ds.data.targets.copy()


def _check_cols(df, needed, name):
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}. Available: {list(df.columns)}")


# ----------------------------------------------------------------------------- classification
def _adult():
    X, y = _uci(2)
    X = X.replace("?", np.nan)
    labels = y.iloc[:, 0].astype(str).str.strip().str.rstrip(".")
    if set(labels.unique()) != {">50K", "<=50K"}:
        raise ValueError(f"adult: unexpected labels {labels.unique()}")
    cat = ["workclass", "education", "marital-status", "occupation", "relationship",
           "race", "sex", "native-country"]
    _check_cols(X, cat + ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss",
                          "hours-per-week"], "adult")
    return dict(X=X, y=(labels == ">50K").astype(int).to_numpy(), task="classification", categorical=cat)


def _bank_marketing():
    X, y = _uci(222)
    labels = y.iloc[:, 0].astype(str).str.strip()
    if set(labels.unique()) != {"yes", "no"}:
        raise ValueError(f"bank_marketing: unexpected labels {labels.unique()}")
    cat = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
    # ucimlrepo names the contact day `day_of_week`; it is the day of month (1-31), called `day` on UCI.
    if "day" not in X.columns and "day_of_week" in X.columns:
        X = X.rename(columns={"day_of_week": "day"})
    if "day" in X.columns and not pd.api.types.is_numeric_dtype(X["day"]):
        cat.append("day")                    # weekday names (mon, tue, ...): categorical
    _check_cols(X, cat + ["age", "balance", "day", "duration", "campaign", "pdays", "previous"],
                "bank_marketing")
    return dict(X=X, y=(labels == "yes").astype(int).to_numpy(), task="classification", categorical=cat)


def _breast_cancer():
    from sklearn.datasets import load_breast_cancer   # same data as UCI id 17 (Wisconsin Diagnostic)
    d = load_breast_cancer(as_frame=True)
    return dict(X=d.data, y=d.target.to_numpy(), task="classification", categorical=[])


def _diabetes():
    """Pima Indians Diabetes (768 rows, 8 features), binary classification.
    Zeros in glucose, blood pressure, skin thickness, insulin and BMI encode missing values -> NaN."""
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="diabetes", version=1, as_frame=True)
    X = d.data.astype(float).copy()
    zero_is_missing = ["plas", "pres", "skin", "insu", "mass"]
    _check_cols(X, zero_is_missing, "diabetes")
    X[zero_is_missing] = X[zero_is_missing].replace(0, np.nan)
    labels = d.target.astype(str)
    if set(labels.unique()) != {"tested_positive", "tested_negative"}:
        raise ValueError(f"diabetes: unexpected labels {labels.unique()}")
    return dict(X=X, y=(labels == "tested_positive").astype(int).to_numpy(),
                task="classification", categorical=[])


# ----------------------------------------------------------------------------- regression
def _california():
    from sklearn.datasets import fetch_california_housing
    d = fetch_california_housing(as_frame=True)
    return dict(X=d.data, y=d.target.to_numpy(), task="regression", categorical=[])


def _concrete():
    X, y = _uci(165)
    return dict(X=X, y=y.iloc[:, 0].to_numpy(dtype=float), task="regression", categorical=[])


def _energy_efficiency():
    """Target: Y1 (heating load). X6 (orientation) and X8 (glazing distribution) are categorical codes."""
    X, y = _uci(242)
    _check_cols(y, ["Y1"], "energy_efficiency")
    return dict(X=X, y=y["Y1"].to_numpy(dtype=float), task="regression", categorical=["X6", "X8"])


def _bike_sharing():
    """Hourly data (17,389 rows). Target: cnt. Drops casual/registered (cnt = casual + registered: target
    leakage), instant (row id) and dteday (date; yr and mnth are kept)."""
    X, y = _uci(275)
    full = pd.concat([X, y], axis=1)
    full = full.loc[:, ~full.columns.duplicated()]
    _check_cols(full, ["cnt"], "bike_sharing")
    target = full["cnt"].to_numpy(dtype=float)
    X = full.drop(columns=[c for c in ["instant", "dteday", "casual", "registered", "cnt"] if c in full])
    cat = [c for c in ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
           if c in X.columns]
    return dict(X=X, y=target, task="regression", categorical=cat)


# ----------------------------------------------------------------------------- offline / tests
def _diabetes_sklearn_reg():
    """scikit-learn Diabetes regression data; bundled, no download. Used by tests and offline configs."""
    from sklearn.datasets import load_diabetes
    d = load_diabetes(as_frame=True)
    return dict(X=d.data, y=d.target.to_numpy(), task="regression", categorical=["sex"])


def _synthetic(task, n=3000, p=8, seed=0):
    rng = np.random.default_rng(seed)
    cov = 0.5 * np.ones((p, p)) + 0.5 * np.eye(p)
    X = rng.multivariate_normal(np.zeros(p), cov, size=n)
    if task == "classification":
        logit = 1.5 * X[:, 0] - X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + 0.5 * X[:, 4]
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    else:
        y = 2 * X[:, 0] + X[:, 1] ** 2 - X[:, 2] + 0.5 * X[:, 3] * X[:, 4] + rng.normal(0, 0.5, n)
    return dict(X=pd.DataFrame(X, columns=[f"x{i}" for i in range(p)]), y=y, task=task, categorical=[])


LOADERS = {
    # benchmark datasets
    "adult": _adult,
    "bank_marketing": _bank_marketing,
    "breast_cancer": _breast_cancer,
    "diabetes": _diabetes,
    "california": _california,
    "concrete": _concrete,
    "energy_efficiency": _energy_efficiency,
    "bike_sharing": _bike_sharing,
    # offline / tests
    "diabetes_sklearn_reg": _diabetes_sklearn_reg,
    "synthetic_clf": lambda: _synthetic("classification", seed=0),
    "synthetic_reg": lambda: _synthetic("regression", seed=1),
}


# ----------------------------------------------------------------------------- preparation
def prepare(d, group_size=4):
    """One-hot encode string categoricals, choose the columns to contaminate and the multivariate group."""
    X = d["X"].copy()
    cat = list(d["categorical"])
    str_cat = [c for c in cat if not pd.api.types.is_numeric_dtype(X[c])]
    num_cat = [c for c in cat if c not in str_cat]
    numeric = [c for c in X.columns if c not in cat]
    X[numeric] = X[numeric].apply(pd.to_numeric, errors="coerce")
    # one-hot for string columns; NaN gets its own column; categories come from X only
    dummies = pd.get_dummies(X[str_cat].astype("object"), dummy_na=True, dtype=float) if str_cat else None
    parts = [X[numeric].astype(float), X[num_cat].astype(float)] + ([dummies] if dummies is not None else [])
    Xf = pd.concat(parts, axis=1)
    keep = [c for c in Xf.columns if c in numeric or Xf[c].nunique(dropna=False) > 1]   # drop constant dummy columns
    Xf = Xf[keep]
    names = list(Xf.columns)
    A = Xf.to_numpy(dtype=float)

    q1, q3 = np.nanpercentile(A[:, :len(numeric)], [25, 75], axis=0)
    contam = [j for j, c in enumerate(numeric) if q3[j] > q1[j]]
    d.update(X=A, names=names, numeric_cols=numeric,
             contam_cols=contam,
             excluded_iqr0=[c for j, c in enumerate(numeric) if not q3[j] > q1[j]],
             missing_frac=float(np.isnan(A).mean()))
    if len(contam) >= 3:
        C = pd.DataFrame(A[:, contam]).corr().abs().to_numpy().copy()
        np.fill_diagonal(C, 0)
        order = np.argsort(-np.nanmean(C, axis=1))
        d["mv_group"] = [contam[i] for i in order[:min(group_size, len(contam))]]
    else:
        d["mv_group"] = []
    return d


def load(name):
    if name not in LOADERS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {list(LOADERS)}")
    d = prepare(LOADERS[name]())
    d["name"] = name
    return d


def describe(d):
    """One row of table T1: n, p, task, class ratio / target statistics."""
    row = dict(dataset=d["name"], task=d["task"], n=len(d["X"]), p=d["X"].shape[1],
               n_numeric=len(d["numeric_cols"]), n_contam_cols=len(d["contam_cols"]),
               excluded_iqr0=",".join(d["excluded_iqr0"]), missing_frac=round(d["missing_frac"], 4),
               mv_group=",".join(d["names"][j] for j in d["mv_group"]))
    if d["task"] == "classification":
        row["target_stat"] = f"positive={np.mean(d['y']):.3f}"
    else:
        row["target_stat"] = f"mean={np.mean(d['y']):.3f}, sd={np.std(d['y']):.3f}"
    return row
