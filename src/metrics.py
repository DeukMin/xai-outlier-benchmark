"""Prediction and explanation metrics.

Prediction:  classification: AUROC (primary); F1, accuracy, log loss
             regression: RMSE (primary); MAE, R^2
Explanation: Relative SHAP Error (primary); MSE_SHAP, cosine, Spearman, top-3, top-5 overlap
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, f1_score, log_loss, mean_absolute_error, r2_score,
                             roc_auc_score)


def prediction_scores(model, X, y, task, backend):
    if task == "classification":
        prob = model.predict_proba(X)[:, 1]
        pred = (prob >= 0.5).astype(int)
        return {"auroc": float(roc_auc_score(y, prob)), "f1": float(f1_score(y, pred)),
                "accuracy": float(accuracy_score(y, pred)),
                "log_loss": float(log_loss(y, np.clip(prob, 1e-15, 1 - 1e-15), labels=[0, 1]))}
    pred = model.predict(X)
    return {"rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred))}


def prediction_degradation(s, s_clean, task):
    """Relative error vs. the clean model, as a ratio (0.47 = 47%). Larger = worse; negative = better."""
    if task == "classification":
        return (s_clean["auroc"] - s["auroc"]) / s_clean["auroc"]
    return (s["rmse"] - s_clean["rmse"]) / s_clean["rmse"]


def logloss_degradation(s, s_clean):
    """Relative change in log loss vs. the clean model (classification), as a ratio. Larger = worse."""
    return (s["log_loss"] - s_clean["log_loss"]) / s_clean["log_loss"]


def prediction_drift(raw, raw_clean):
    """Prediction Drift: mean |f(x) - f_clean(x)| over the test set, on the raw output (log-odds for
    classification, target units for regression). Absolute units, not %; 0 = same as the clean model."""
    return float(np.mean(np.abs(np.asarray(raw) - np.asarray(raw_clean))))


def explanation_metrics(phi_ref, phi, ks=(3, 5)):
    diff = phi - phi_ref
    rel = np.linalg.norm(diff) / (np.linalg.norm(phi_ref) + 1e-12)
    num = (phi * phi_ref).sum(1)
    den = np.linalg.norm(phi, axis=1) * np.linalg.norm(phi_ref, axis=1)
    ok = den > 0
    g_ref, g = np.abs(phi_ref).mean(0), np.abs(phi).mean(0)          # global importance = mean(|SHAP|)
    out = {"rel_shap_err": float(rel),
           "mse_shap": float(np.mean(diff ** 2)),                     # (1/(n*p)) ||Phi_m - Phi_clean||_F^2
           "cosine": float(np.mean(num[ok] / den[ok])) if ok.any() else np.nan,
           "spearman": float(spearmanr(g_ref, g).statistic)}
    p = phi.shape[1]
    for k in ks:
        if k < p:
            out[f"top{k}"] = len(set(np.argsort(-g_ref)[:k]) & set(np.argsort(-g)[:k])) / k
    return out
