import numpy as np
from src import treatments
from src.metrics import explanation_metrics
from src.datasets import load


def data():
    rng = np.random.default_rng(0)
    cov = np.full((5, 5), 0.5) + 0.5 * np.eye(5)
    return rng.multivariate_normal(np.zeros(5), cov, size=1000), rng.normal(size=1000)


def test_treatments_do_not_touch_input_and_return_consistent_shapes():
    X, y = data(); X0 = X.copy()
    for name in treatments.NAMES:
        Xt, yt, keep, edited = treatments.apply(name, X, y, [0, 1, 2, 3], {}, 0)
        assert np.array_equal(X, X0)                 # input is not modified
        assert len(Xt) == len(yt) == keep.sum()
        assert not edited[:, 4].any()                # columns outside `cols` are never edited


def test_clip_keeps_all_rows_and_drop_keeps_all_columns():
    X, y = data()
    Xt, _, keep, _ = treatments.apply("winsor", X, y, [0, 1], {}, 0)
    assert keep.all() and len(Xt) == len(X)
    Xt, _, keep, edited = treatments.apply("iqr_drop", X, y, [0, 1], {"k": 1.5}, 0)
    assert not edited.any() and Xt.shape[1] == X.shape[1]


def test_explanation_metrics_identity_and_example():
    phi = np.array([[1.5, 0.8, -0.3], [-0.5, 1.2, -0.2], [0.6, -0.4, 0.1]])
    m = explanation_metrics(phi, phi)
    assert abs(m["rel_shap_err"]) < 1e-12 and abs(m["cosine"] - 1) < 1e-12
    phi2 = np.array([[1.0, 1.2, -0.2], [-0.1, 1.0, -0.4], [0.3, -0.1, 0.1]])
    m = explanation_metrics(phi, phi2)                # worked example: ~0.40
    assert abs(m["rel_shap_err"] - 0.4004) < 1e-3


def test_impute_uses_train_statistics_only():
    from src.run import impute_from_train
    X_tr = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
    X_te = np.array([[np.nan, np.nan]])
    A, B = impute_from_train(X_tr, X_te)
    assert not np.isnan(A).any() and not np.isnan(B).any()
    assert B[0, 0] == 3.0 and B[0, 1] == 6.0          # training median, not test median


def test_dataset_columns():
    d = load("diabetes_sklearn_reg")
    assert d["names"].index("sex") not in d["contam_cols"]   # binary column is never contaminated
    assert len(d["mv_group"]) >= 3


def test_prepare_encodes_strings_and_never_contaminates_categoricals():
    import pandas as pd
    from src.datasets import prepare
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"age": rng.normal(40, 10, 200), "hours": rng.normal(40, 5, 200),
                      "gain": np.r_[np.zeros(190), rng.normal(5000, 10, 10)],      # IQR = 0
                      "job": rng.choice(["a", "b", None], 200),                  # string, with missing values
                      "hr": rng.integers(0, 24, 200)})                           # integer codes
    d = prepare(dict(X=X, y=rng.integers(0, 2, 200), task="classification", categorical=["job", "hr"]))
    names = [d["names"][j] for j in d["contam_cols"]]
    assert names == ["age", "hours"]                       # gain excluded (IQR = 0); job/hr are categorical
    assert d["excluded_iqr0"] == ["gain"]
    assert any(n.startswith("job_") for n in d["names"]) and "hr" in d["names"]


def test_iqr_median_replaces_only_flagged_cells_with_column_median():
    X, y = data()
    X[0, 0] = 50.0                                         # one obvious outlier cell
    Xt, yt, keep, edited = treatments.apply("iqr_median", X, y, [0, 1], {"k": 1.5}, 0)
    assert keep.all() and len(Xt) == len(X)               # no rows removed
    assert edited[0, 0] and Xt[0, 0] == np.median(X[:, 0])
    assert np.array_equal(Xt[~edited], X[~edited])         # unflagged cells unchanged
    flagged = treatments.flagged_rows("iqr_median", X, [0, 1], {"k": 1.5}, 0)
    _, _, keep_drop, _ = treatments.apply("iqr_drop", X, y, [0, 1], {"k": 1.5}, 0)
    assert np.array_equal(flagged, edited.any(axis=1)) and np.array_equal(flagged, ~keep_drop)


def test_failed_treatment_reports_rows_left():
    import pytest
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(25, 5)), np.r_[np.zeros(12), np.ones(13)]
    for j in range(5):
        X[5 * j:5 * j + 5, j] = 1e6                       # 5 extreme cells per column, in different rows
    with pytest.raises(treatments.TreatmentFailed) as e:
        treatments.apply("iqr_drop", X, y, list(range(5)), {"k": 1.5}, 0)
    assert e.value.keep.sum() == 0                        # every row removed -> 'failed'


def test_confusion_matrix_by_row():
    flagged = np.array([1, 1, 0, 0, 1], bool)
    contam = np.array([1, 0, 1, 0, 0], bool)
    c = treatments.confusion(flagged, contam)
    assert (c["TP"], c["FN"], c["FP"], c["TN"]) == (1, 1, 2, 1)
    assert abs(c["recall"] - 0.5) < 1e-12 and abs(c["precision"] - 1 / 3) < 1e-12


def test_split_70_30_and_background_per_dataset():
    from src.run import n_background, split
    X = np.arange(2000).reshape(1000, 2).astype(float); y = np.r_[np.zeros(700), np.ones(300)]
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(X, y, 0, "classification", val=0.0, test=0.3)
    assert X_va is None and len(X_tr) == 700 and len(X_te) == 300 and abs(y_te.mean() - 0.3) < 1e-9
    cfg = {"shap": {"n_background": {"default": 500, "adult": 1000, "breast_cancer": "all"}}}
    assert n_background(cfg, "adult", 34000) == 1000
    assert n_background(cfg, "breast_cancer", 398) == 398
    assert n_background(cfg, "california", 14448) == 500
    assert n_background(cfg, "diabetes", 400) == 400        # capped at the number of training rows


def test_prediction_drift_is_mean_absolute_difference():
    from src.metrics import prediction_drift
    assert prediction_drift(np.array([1.0, -2.0, 0.5]), np.array([1.0, -1.0, 1.5])) == 2 / 3
    a = np.random.default_rng(0).normal(size=50)
    assert prediction_drift(a, a) == 0.0                       # same model -> drift = 0


_TREESHAP_CHECK = """
import numpy as np
from src.explain import _exact_shapley, shap_matrix
from src.model import make, raw_output
rng = np.random.default_rng(0)
X = rng.normal(size=(600, 5))
y = X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(0, 0.1, 600)
m = make("regression", {"n_estimators": 30, "max_depth": 3}, 0, "xgboost").fit(X, y)
B = X[:250]                                       # more than shap's default limit of 100
f = lambda A: raw_output(m, A, "regression", "xgboost")
phi = shap_matrix(m, X[300:330], B, "regression", "xgboost")
assert np.allclose(phi, _exact_shapley(f, X[300:330], B), atol=1e-4), "TreeSHAP != exact Shapley on the full background"
assert not np.allclose(phi, _exact_shapley(f, X[300:330], B[:100]), atol=1e-4), "test cannot tell 250 from 100 rows"
print("TREESHAP_OK")
"""


def test_treeshap_uses_the_whole_background():
    """With the whole background, interventional TreeSHAP must equal exact interventional Shapley values
    (shap otherwise subsamples the background to 100 rows). Runs in a fresh interpreter: on macOS, xgboost
    and torch (loaded by tests/test_mlp.py) each bring their own OpenMP runtime and crash in one process."""
    import importlib.util, pathlib, subprocess, sys
    import pytest
    if not (importlib.util.find_spec("xgboost") and importlib.util.find_spec("shap")):
        pytest.skip("needs xgboost + shap")
    r = subprocess.run([sys.executable, "-c", _TREESHAP_CHECK], capture_output=True, text=True,
                       cwd=pathlib.Path(__file__).resolve().parents[1])
    assert r.returncode == 0 and "TREESHAP_OK" in r.stdout, r.stdout + r.stderr
