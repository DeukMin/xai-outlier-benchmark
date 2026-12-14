"""MLP backend: a 2-hidden-layer ReLU network + DeepSHAP.

Model
- scikit-learn MLPClassifier / MLPRegressor, hidden layers (64, 32), ReLU, Adam, L2 alpha = 1e-4,
  fixed random_state = seed (deterministic on CPU).
- Inputs are standardised with mean/std of the training data the model is fitted on (after contamination
  and treatment, as in a real pipeline). Regression targets are standardised the same way and the output is
  mapped back to target units.
- Both standardisations are folded into the first and last linear layers, so the network seen by the
  explainer is  x (raw features) -> Linear -> ReLU -> Linear -> ReLU -> Linear -> raw output
  (log-odds for classification, target units for regression), the same output scale as TreeSHAP.

DeepSHAP
- impl="shap" (default): shap.DeepExplainer on an equivalent PyTorch network (float64). Needs torch + shap.
- impl="numpy": the same algorithm written out (DeepLIFT rescale rule for ReLU, linear rule for Linear
  layers, averaged over the background rows). Used for tests and when torch is not installed; it should
  agree with shap.DeepExplainer to numerical precision (tests/test_mlp.py checks this when torch exists).
Both satisfy additivity: sum_j phi_j(x) = f(x) - mean_b f(b).
"""
import warnings

import numpy as np

MLP_DEFAULT = {"hidden": [64, 32], "alpha": 1e-4, "learning_rate_init": 1e-3, "max_iter": 200,
               "batch_size": "auto", "tol": 1e-4, "n_iter_no_change": 10,
               "early_stopping": True,      # stop on an internal validation split of the training data
               "validation_fraction": 0.1,  # (without it the network overfits)
               "clip_inputs": False}        # True: clip inputs to the [min, max] range of the training data
                                            # (guards against ReLU extrapolation)


class MLPModel:
    def __init__(self, task, seed=0, hidden=(64, 32), alpha=1e-4, learning_rate_init=1e-3, max_iter=200,
                 batch_size="auto", tol=1e-4, n_iter_no_change=10, early_stopping=False,
                 validation_fraction=0.1, clip_inputs=False):
        self.task, self.seed, self.clip = task, seed, clip_inputs
        self.kw = dict(hidden_layer_sizes=tuple(hidden), activation="relu", solver="adam", alpha=alpha,
                       learning_rate_init=learning_rate_init, max_iter=max_iter, batch_size=batch_size,
                       tol=tol, n_iter_no_change=n_iter_no_change, early_stopping=early_stopping,
                       validation_fraction=validation_fraction, shuffle=True, random_state=seed)

    # ------------------------------------------------------------------ training
    def fit(self, X, y):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        X = np.asarray(X, dtype=float)
        self.lo, self.hi = X.min(0), X.max(0)
        if self.clip:
            X = np.clip(X, self.lo, self.hi)             # no-op on the training data itself
        self.mx = X.mean(0)
        sx = X.std(0)
        # (near-)constant column: std is floating-point noise (~1e-15) and would blow up the folded weights
        const = sx <= 1e-8 * np.maximum(1.0, np.abs(self.mx))
        self.sx = np.where(const, 1.0, sx)
        Z = (X - self.mx) / self.sx
        Z[:, const] = 0.0
        kw = dict(self.kw)
        if kw["early_stopping"] and len(X) < 100:       # too few rows for a validation split
            kw["early_stopping"] = False
        self.const = const
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if self.task == "classification":
                classes = np.unique(y)
                if len(classes) != 2:
                    raise ValueError("MLP backend supports binary classification only")
                self.net = MLPClassifier(**kw).fit(Z, y)
                self.my, self.sy = 0.0, 1.0
            else:
                y = np.asarray(y, dtype=float)
                self.my = float(y.mean())
                sy = float(y.std())
                self.sy = sy if sy > 1e-8 * max(1.0, abs(self.my)) else 1.0
                self.net = MLPRegressor(**kw).fit(Z, (y - self.my) / self.sy)
        self._fold()
        return self

    def _fold(self):
        """Weights of the equivalent network on raw features and raw output."""
        W = [w.copy() for w in self.net.coefs_]
        b = [v.copy() for v in self.net.intercepts_]
        W[0][self.const, :] = 0.0                        # a constant training column cannot carry signal
        b[0] = b[0] - (self.mx / self.sx) @ W[0]        # standardisation folded into layer 1
        W[0] = W[0] / self.sx[:, None]
        W[-1] = W[-1] * self.sy                          # target de-standardisation folded into the output
        b[-1] = b[-1] * self.sy + self.my
        if self.clip:
            # clip(x, lo, hi) = lo + relu(x - lo) - relu(x - hi): two extra Linear/ReLU stages, so the whole
            # model stays a plain Linear/ReLU network (exact, and DeepExplainer handles it natively)
            d = len(self.lo)
            WA = np.hstack([np.eye(d), np.eye(d)])
            bA = np.concatenate([-self.lo, -self.hi])
            WB = np.vstack([W[0], -W[0]])
            bB = b[0] + self.lo @ W[0]
            W, b = [WA, WB] + W[1:], [bA, bB] + b[1:]
        self.W, self.b = W, b

    # ------------------------------------------------------------------ outputs
    def raw(self, X):
        """Raw output: log-odds (classification) or prediction in target units (regression)."""
        a = np.asarray(X, dtype=float)
        for k, (w, v) in enumerate(zip(self.W, self.b)):
            a = a @ w + v
            if k < len(self.W) - 1:
                a = np.maximum(a, 0.0)
        return a[:, 0]

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.raw(X)))
        return np.c_[1 - p, p]

    def predict(self, X):
        if self.task == "classification":
            return self.net.classes_[(self.raw(X) >= 0).astype(int)]
        return self.raw(X)

    # ------------------------------------------------------------------ explanations
    def torch_module(self):
        import torch
        layers = []
        for k, (w, v) in enumerate(zip(self.W, self.b)):
            lin = torch.nn.Linear(w.shape[0], w.shape[1]).double()
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w.T.copy()))
                lin.bias.copy_(torch.from_numpy(v.copy()))
            layers.append(lin)
            if k < len(self.W) - 1:
                layers.append(torch.nn.ReLU())
        return torch.nn.Sequential(*layers).double().eval()


def deep_shap(model, X, background, impl="shap"):
    """Return (phi [n x d], base value) for an MLPModel."""
    X = np.asarray(X, dtype=float)
    B = np.asarray(background, dtype=float)
    if impl == "shap":
        try:
            import shap
            import torch
        except ImportError as e:
            raise ImportError("DeepSHAP with impl='shap' needs `pip install torch shap`; "
                              "or set shap.deep_impl: numpy in the config") from e
        torch.set_num_threads(1)
        net = model.torch_module()
        ex = shap.DeepExplainer(net, torch.from_numpy(B))
        phi = np.asarray(ex.shap_values(torch.from_numpy(X), check_additivity=False), dtype=float)
        phi = phi.reshape(len(X), X.shape[1])            # single output: drop a trailing axis if present
        base = float(np.ravel(ex.expected_value)[0])
        return phi, base
    if impl == "numpy":
        return _deep_shap_numpy(model, X, B), float(model.raw(B).mean())
    raise ValueError(f"unknown DeepSHAP impl '{impl}'")


def _deep_shap_numpy(model, X, B, chunk=8, eps=1e-6):
    """DeepLIFT rescale multipliers through Linear/ReLU layers, averaged over background rows (DeepSHAP)."""
    W, b = model.W, model.b
    L = len(W)

    def forward(A):                                      # pre-activations of every hidden layer + output
        pre, a = [], A
        for k in range(L):
            z = a @ W[k] + b[k]
            pre.append(z)
            a = np.maximum(z, 0.0) if k < L - 1 else z
        return pre

    preB = forward(B)
    phi = np.empty_like(X)
    for s in range(0, len(X), chunk):
        Xc = X[s:s + chunk]
        preX = forward(Xc)
        # multipliers of each ReLU, shape (c, nB, h)
        mult = []
        for k in range(L - 1):
            zx, zb = preX[k][:, None, :], preB[k][None, :, :]
            dz = zx - zb
            dout = np.maximum(zx, 0.0) - np.maximum(zb, 0.0)
            grad = (zx > 0).astype(float)
            safe = np.where(np.abs(dz) < eps, 1.0, dz)
            mult.append(np.where(np.abs(dz) < eps, grad, dout / safe))
        g = np.broadcast_to(W[-1][:, 0], mult[-1].shape) * mult[-1]          # through output layer
        for k in range(L - 2, 0, -1):
            g = (g @ W[k].T) * mult[k - 1]
        gx = g @ W[0].T                                                       # (c, nB, d)
        phi[s:s + chunk] = ((Xc[:, None, :] - B[None, :, :]) * gx).mean(1)
    return phi
