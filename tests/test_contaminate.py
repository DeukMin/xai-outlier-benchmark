import numpy as np
from src.contaminate import cellwise, rowwise, multivariate

def data():
    rng = np.random.default_rng(0)
    cov = np.full((5, 5), 0.7) + 0.3 * np.eye(5)
    return rng.multivariate_normal(np.zeros(5), cov, size=2000)

def test_cellwise_rate_and_columns():
    X = data(); cols = [0, 1, 2, 3]
    Xc, m = cellwise(X, cols, 0.10, 6, np.random.default_rng(1))
    assert abs(m[:, cols].mean() - 0.10) < 1e-3
    assert not m[:, 4].any()
    assert np.array_equal(Xc[~m], X[~m])

def test_cellwise_values_outside_fences():
    X = data(); cols = [0, 1, 2, 3]
    Xc, m = cellwise(X, cols, 0.10, 6, np.random.default_rng(1))
    q1, q3 = np.percentile(X[:, cols], [25, 75], axis=0); iqr = q3 - q1
    for jj, c in enumerate(cols):
        v = Xc[m[:, c], c]
        assert np.all((v >= q3[jj] + 6 * iqr[jj]) | (v <= q1[jj] - 6 * iqr[jj]))

def test_rowwise_rate():
    X = data()
    _, m = rowwise(X, [0, 1, 2, 3], 0.20, 6, 0.5, np.random.default_rng(1))
    assert abs(m.any(1).mean() - 0.20) < 1e-3

def test_multivariate_keeps_marginal_range():
    X = data()
    Xm, m = multivariate(X, [0, 1, 2], 0.10, np.random.default_rng(1))
    assert Xm[:, :3].max() <= X[:, :3].max() and Xm[:, :3].min() >= X[:, :3].min()

def test_reproducible():
    X = data()
    a, _ = cellwise(X, [0, 1], 0.1, 6, np.random.default_rng(7))
    b, _ = cellwise(X, [0, 1], 0.1, 6, np.random.default_rng(7))
    assert np.array_equal(a, b)
