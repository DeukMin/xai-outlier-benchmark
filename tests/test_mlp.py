"""Tests for the MLP + DeepSHAP backend (src/mlp.py)."""
import numpy as np
import pytest

from src.mlp import MLPModel, deep_shap


def data(task, n=400, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)) * np.array([1, 5, 100, 0.1, 1, 1]) + np.array([0, 10, 1e4, 0, 0, 0])
    z = X[:, 0] - 0.2 * X[:, 1] + 0.01 * X[:, 2] + 3 * X[:, 3] * X[:, 0]
    y = (z > np.median(z)).astype(int) if task == "classification" else 50 + 10 * z + rng.normal(0, 1, n)
    return X, y


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_folded_network_matches_sklearn(task):
    X, y = data(task)
    m = MLPModel(task, seed=0, max_iter=60).fit(X, y)
    Z = (X - m.mx) / m.sx
    if task == "classification":
        assert np.allclose(m.predict_proba(X)[:, 1], m.net.predict_proba(Z)[:, 1], atol=1e-10)
    else:
        assert np.allclose(m.raw(X), m.net.predict(Z) * m.sy + m.my, atol=1e-8)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_numpy_deepshap_is_additive_and_ignores_dead_features(task):
    X, y = data(task)
    m = MLPModel(task, seed=1, max_iter=60).fit(X, y)
    m.W[0][5, :] = 0.0                                   # feature 6 can no longer affect the output
    phi, base = deep_shap(m, X[:50], X[100:180], impl="numpy")
    assert np.allclose(phi.sum(1) + base, m.raw(X[:50]), atol=1e-8)
    assert np.allclose(phi[:, 5], 0.0)


def test_deterministic_given_seed():
    X, y = data("regression")
    a = MLPModel("regression", seed=3, max_iter=40).fit(X, y).raw(X)
    b = MLPModel("regression", seed=3, max_iter=40).fit(X, y).raw(X)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_shap_deepexplainer_matches_numpy(task):
    """shap.DeepExplainer must equal the numpy implementation (needs torch + shap)."""
    pytest.importorskip("torch")
    pytest.importorskip("shap")
    X, y = data(task)
    m = MLPModel(task, seed=2, max_iter=60).fit(X, y)
    phi_s, base_s = deep_shap(m, X[:40], X[100:200], impl="shap")
    phi_n, base_n = deep_shap(m, X[:40], X[100:200], impl="numpy")
    assert abs(base_s - base_n) < 1e-6 * max(1, abs(base_n))
    assert np.allclose(phi_s, phi_n, atol=1e-6 * max(1, np.abs(phi_n).max()))
    assert np.allclose(phi_s.sum(1) + base_s, m.raw(X[:40]), atol=1e-6 * max(1, np.abs(m.raw(X[:40])).max()))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_clip_inputs_equals_clipping_then_mlp(task):
    X, y = data(task)
    m = MLPModel(task, seed=4, max_iter=60, clip_inputs=True).fit(X, y)
    ref = MLPModel(task, seed=4, max_iter=60, clip_inputs=False).fit(X, y)   # same training (clip is a no-op on train)
    Xt = X[:30] * 50                                                          # far outside the training range
    assert np.allclose(m.raw(Xt), ref.raw(np.clip(Xt, ref.lo, ref.hi)), atol=1e-8)
    assert np.allclose(m.raw(X), ref.raw(X), atol=1e-8)
    phi, base = deep_shap(m, Xt, X[100:180], impl="numpy")
    assert np.allclose(phi.sum(1) + base, m.raw(Xt), atol=1e-8)


def test_near_constant_column_does_not_explode():
    X, y = data("regression")
    X[:, 4] = 3.0 + 1e-14 * np.arange(len(X))                                # std is floating-point noise
    m = MLPModel("regression", seed=0, max_iter=60).fit(X, y)
    Xt = X[:20].copy(); Xt[:, 4] = 50.0                                     # unseen value at test time
    assert np.all(np.isfinite(m.raw(Xt))) and np.allclose(m.raw(Xt), m.raw(X[:20]))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_shap_deepexplainer_matches_numpy_with_clipping(task):
    pytest.importorskip("torch")
    pytest.importorskip("shap")
    X, y = data(task)
    m = MLPModel(task, seed=5, max_iter=60, clip_inputs=True).fit(X, y)
    Xt = np.r_[X[:20], X[20:40] * 30]
    phi_s, base_s = deep_shap(m, Xt, X[100:200], impl="shap")
    phi_n, base_n = deep_shap(m, Xt, X[100:200], impl="numpy")
    assert np.allclose(phi_s, phi_n, atol=1e-6 * max(1, np.abs(phi_n).max()))
