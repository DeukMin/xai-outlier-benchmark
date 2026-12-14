"""Run the benchmark.

    python -m src.run --config configs/smoke.yaml --jobs 2

For each dataset and seed:
  1. Split train/test (stratified for classification) and impute missing values from the training set.
  2. Fit the clean model; compute predictions and reference SHAP values on the clean test set.
  3. For each outlier type and rate, contaminate the training set.
  4. Apply each treatment, refit the model, and evaluate it on the clean test set.
  5. Compute SHAP values on the same test rows and compare them with the clean reference.

Each (dataset, seed) writes results/<run_name>/raw/<dataset>_seed<k>.csv, the SHAP matrices of all models
(shap/<dataset>_seed<k>.npz) and global importance (importance/<dataset>_seed<k>.csv).
Existing output files are skipped on rerun.
"""
import argparse
import json
import pathlib
import platform
import subprocess
import time
import traceback

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from . import contaminate as C
from . import datasets, treatments
from .explain import fixed_background, shap_matrix
from .metrics import (explanation_metrics, logloss_degradation, prediction_degradation, prediction_drift,
                      prediction_scores)
from .model import default_hparams, get_hparams, make, raw_output, resolve_backend

TYPE_CODE = {"cellwise": 1, "rowwise": 2, "multivariate": 3}


# ----------------------------------------------------------------------------- helpers
def split(X, y, seed, task, val=0.2, test=0.2):
    strat = y if task == "classification" else None
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=test, random_state=seed, stratify=strat)
    if not val:                                       # train/test only, no validation set
        return X_tmp, None, X_te, y_tmp, None, y_te
    strat = y_tmp if task == "classification" else None
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=val / (1 - test),
                                              random_state=seed, stratify=strat)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def impute_from_train(X_tr, *others):
    """Fill missing values with the training-set median. Done before contamination."""
    if not np.isnan(X_tr).any() and not any(np.isnan(A).any() for A in others):
        return (X_tr, *others)
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    fill = lambda A: np.where(np.isnan(A), med, A)
    return (fill(X_tr), *[fill(A) for A in others])


def split_impute(d, seed, cfg=None):
    sp = (cfg or {}).get("split", {"val": 0.2, "test": 0.2})
    X_tr, X_va, X_te, y_tr, y_va, y_te = split(d["X"], d["y"], seed, d["task"], sp.get("val", 0), sp["test"])
    if X_va is None:
        X_tr, X_te = impute_from_train(X_tr, X_te)
    else:
        X_tr, X_va, X_te = impute_from_train(X_tr, X_va, X_te)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def n_background(cfg, ds_name, n_train):
    """shap.n_background: a number, or a per-dataset dict ({default: 500, adult: 1000, breast_cancer: all}).
    'all' / null = the whole clean training set."""
    nb = cfg["shap"]["n_background"]
    if isinstance(nb, dict):
        nb = nb.get(ds_name, nb.get("default", 100))
    return n_train if nb in (None, "all") else min(int(nb), n_train)


def contaminate(ctype, X, d, rate, cfg, rng):
    cc = cfg["contamination"]
    if ctype == "cellwise":
        return C.cellwise(X, d["contam_cols"], rate, cc["k_iqr"], rng)
    if ctype == "rowwise":
        return C.rowwise(X, d["contam_cols"], rate, cc["k_iqr"], cc["rowwise_frac_features"], rng)
    if ctype == "multivariate":
        if len(d["mv_group"]) < 3:
            raise ValueError("dataset has too few columns for multivariate contamination")
        return C.multivariate(X, d["mv_group"], rate, rng)
    raise ValueError(ctype)


def seed_contam_cols(d, X_tr):
    """Keep only columns with IQR > 0 on this seed's imputed training set. Returns (new d, dropped columns)."""
    q1, q3 = np.percentile(X_tr[:, d["contam_cols"]], [25, 75], axis=0)
    dropped = [d["names"][j] for j, a, b in zip(d["contam_cols"], q1, q3) if not b > a]
    d = dict(d, contam_cols=[j for j, a, b in zip(d["contam_cols"], q1, q3) if b > a])
    d["mv_group"] = [j for j in d["mv_group"] if j in d["contam_cols"]]
    return d, dropped


def fit_and_score(X_fit, y_fit, ctx):
    m = make(ctx["task"], ctx["hp"], ctx["seed"], ctx["backend"]).fit(X_fit, y_fit)
    s = prediction_scores(m, ctx["X_te"], ctx["y_te"], ctx["task"], ctx["backend"])   # full clean test set
    phi = shap_matrix(m, ctx["X_ex"], ctx["bg"], ctx["task"], ctx["backend"],
                      ctx.get("feature_perturbation", "interventional"), ctx.get("deep_impl", "shap"))
    # raw output on the full clean test set, for Prediction Drift
    raw = raw_output(m, ctx["X_te"], ctx["task"], ctx["backend"])
    return s, phi, raw


def make_ctx(d, seed, cfg, out_dir, backend, X_tr, X_te, y_te):
    sc = cfg["shap"]
    n_ex = sc.get("n_explain") or len(X_te)          # null = whole test set
    hp = json.loads((out_dir / "hparams" / f"{d['name']}_{backend}.json").read_text())
    return dict(task=d["task"], hp=hp, seed=seed, backend=backend,
                X_te=X_te, y_te=y_te, X_ex=X_te[:n_ex],
                bg=fixed_background(X_tr, n_background(cfg, d["name"], len(X_tr)), seed),
                feature_perturbation=sc.get("feature_perturbation", "interventional"),
                deep_impl=sc.get("deep_impl", "shap"))


# ----------------------------------------------------------------------------- one job
def run_one(ds_name, seed, cfg, out_dir, backend):
    out_file = out_dir / "raw" / f"{ds_name}_seed{seed}.csv"
    if out_file.exists():
        return f"skip {out_file.name}"
    t_start = time.time()
    d = datasets.load(ds_name)
    task = d["task"]
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_impute(d, seed, cfg)
    ctx = make_ctx(d, seed, cfg, out_dir, backend, X_tr, X_te, y_te)
    # After median imputation a column with many missing values (e.g. Pima insulin) can have IQR = 0 on this
    # seed's training set and cannot be contaminated with the IQR formula; keep only columns with IQR > 0.
    d, dropped = seed_contam_cols(d, X_tr)

    # clean model and reference SHAP values
    s_clean, phi_clean, raw_clean = fit_and_score(X_tr, y_tr, ctx)
    phis = {"clean": phi_clean.astype(np.float32)}
    base = dict(dataset=ds_name, task=task, seed=seed, n_train=len(X_tr), n_test=len(X_te),
                n_explain=len(ctx["X_ex"]), n_background=len(ctx["bg"]), n_contam_cols=len(d["contam_cols"]), pred_deg_unit="ratio",
                cols_iqr0_after_impute=",".join(dropped))
    ll0 = {"logloss_deg": 0.0} if task == "classification" else {}
    rows = [dict(base, kind="clean", type="none", rate=0.0, treatment="none", n_train_after=len(X_tr),
                 **s_clean, pred_deg=0.0, **ll0, pred_drift=0.0, **explanation_metrics(phi_clean, phi_clean))]

    # Retraining baseline (config: reseed_baseline): same clean data, different init seed. Measures how much
    # predictions and SHAP values change from retraining alone.
    if cfg.get("reseed_baseline"):
        ctx_r = dict(ctx, seed=seed + 10_000)
        s_r, phi_r, raw_r = fit_and_score(X_tr, y_tr, ctx_r)
        rows.append(dict(base, kind="reseed", type="none", rate=0.0, treatment="none", n_train_after=len(X_tr),
                         **s_r, pred_deg=prediction_degradation(s_r, s_clean, task),
                         **({"logloss_deg": logloss_degradation(s_r, s_clean)} if task == "classification" else {}),
                         pred_drift=prediction_drift(raw_r, raw_clean), **explanation_metrics(phi_clean, phi_r)))

    # Rate 0 (if configured) = treatments applied to the clean training set, run once with type = "none".
    rates = cfg["contamination"]["rates"]
    cells = [("none", 0.0)] if any(r == 0 for r in rates) else []
    cells += [(t, r) for t in cfg["contamination"]["types"] for r in rates if r > 0]
    for ctype, rate in cells:
            if rate == 0:
                Xc, mask = X_tr, np.zeros(X_tr.shape, dtype=bool)
            else:
                rng = np.random.default_rng([seed, TYPE_CODE[ctype], int(round(rate * 1000))])
                try:
                    Xc, mask = contaminate(ctype, X_tr, d, rate, cfg, rng)   # once, shared by all treatments
                except Exception as e:
                    rows.append(dict(base, kind="error", type=ctype, rate=rate, error=str(e)))
                    continue
            for tname in cfg["treatments"]:
                t0 = time.time()
                row = dict(base, kind="condition", type=ctype, rate=rate, treatment=tname,
                           cell_contam=float(mask[:, d["contam_cols"]].mean()) if d["contam_cols"] else 0.0,
                           row_contam=float(mask.any(axis=1).mean()))
                try:
                    Xt, yt, keep, edited = treatments.apply(
                        tname, Xc, y_tr, d["contam_cols"], cfg["treatment_params"].get(tname, {}), seed)
                    row.update(n_train_after=int(len(Xt)), drop_frac=float(1 - keep.mean()),
                               cells_edited=float(edited.mean()))
                    s, phi, raw = fit_and_score(Xt, yt, ctx)
                    row.update(**s, pred_deg=prediction_degradation(s, s_clean, task),
                               pred_drift=prediction_drift(raw, raw_clean),
                               **({"logloss_deg": logloss_degradation(s, s_clean)}
                                  if task == "classification" else {}),
                               **explanation_metrics(phi_clean, phi))
                    phis[f"{ctype}|{rate}|{tname}"] = phi.astype(np.float32)
                except treatments.TreatmentFailed as e:      # too few rows left: recorded as "failed"
                    row.update(kind="failed", n_train_after=int(e.keep.sum()),
                               drop_frac=float(1 - e.keep.mean()), error=str(e))
                except Exception as e:
                    row.update(kind="error", error=f"{type(e).__name__}: {e}")
                row["runtime_s"] = time.time() - t0
                rows.append(row)

    # save local SHAP matrices and global importance = mean(|SHAP|) for every model
    for sub in ["raw", "shap", "importance"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "shap" / f"{ds_name}_seed{seed}.npz", **phis)
    imp = [dict(dataset=ds_name, seed=seed, model=key, feature=f, importance=float(v))
           for key, phi in phis.items() for f, v in zip(d["names"], np.abs(phi).mean(0))]
    pd.DataFrame(imp).to_csv(out_dir / "importance" / f"{ds_name}_seed{seed}.csv", index=False)
    pd.DataFrame(rows).to_csv(out_file, index=False)
    return f"done {out_file.name} in {time.time() - t_start:.0f}s"


# ----------------------------------------------------------------------------- main
def versions():
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ["numpy", "pandas", "sklearn", "scipy", "xgboost", "shap"]:
        try:
            v[mod] = __import__(mod).__version__
        except ImportError:
            v[mod] = None
    try:
        v["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                  stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        v["git_commit"] = None
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="run only these seeds (default: from config)")
    ap.add_argument("--datasets", nargs="*", default=None, help="run only these datasets (default: from config)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.datasets:
        cfg["datasets"] = args.datasets
    backend = resolve_backend(cfg.get("backend", "auto"))
    out_dir = pathlib.Path(cfg.get("out_dir", "results")) / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"backend = {backend}  |  output = {out_dir}")
    if backend == "sklearn":
        print("Using the sklearn backend (pipeline check only). Install xgboost + shap for real results.")

    meta = {"config": cfg, "backend": backend, "versions": versions(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Hyperparameters per dataset: library defaults (hparams: default), or tuned once on the clean
    # train/validation split of the first seed. hparams_from: <run dir> copies them from another run.
    src = cfg.get("hparams_from")
    t1 = []
    for ds in cfg["datasets"]:
        if src:
            a = pathlib.Path(src) / "hparams" / f"{ds}_{backend}.json"
            b = out_dir / "hparams" / a.name
            if not a.exists():
                raise SystemExit(f"{a} not found; run the source config first.")
            if not b.exists():
                b.parent.mkdir(parents=True, exist_ok=True)
                b.write_text(a.read_text())
        d = datasets.load(ds)
        X_tr, X_va, _, y_tr, y_va, _ = split_impute(d, cfg["seeds"][0], cfg)
        if cfg.get("hparams") == "default":        # library defaults, no tuning
            hp = default_hparams(ds, backend, out_dir, cfg.get("model_params"))
        else:
            hp = get_hparams(ds, X_tr, y_tr, X_va, y_va, d["task"], backend, out_dir,
                             cfg.get("tune_iters", 15))
        t1.append(datasets.describe(d) | {"hparams": json.dumps(hp)})
        print(f"  {ds}: n={len(d['X'])}, p={d['X'].shape[1]}, contaminated columns={len(d['contam_cols'])}"
              f" (excluded, IQR=0: {d['excluded_iqr0'] or 'none'}), hp={hp}")
    pd.DataFrame(t1).to_csv(out_dir / "T1_datasets.csv", index=False)

    jobs = [(ds, s) for ds in cfg["datasets"] for s in cfg["seeds"]]
    if args.jobs > 1:
        from joblib import Parallel, delayed
        msgs = Parallel(n_jobs=args.jobs, verbose=5)(
            delayed(run_one)(ds, s, cfg, out_dir, backend) for ds, s in jobs)
    else:
        msgs = []
        for ds, s in jobs:
            try:
                msgs.append(run_one(ds, s, cfg, out_dir, backend))
            except Exception:
                traceback.print_exc()
                msgs.append(f"FAILED {ds} seed {s}")
            print("  " + msgs[-1])
    print("\n".join(msgs))
    print(f"\nDone. Next: python -m src.analyze --run {out_dir}")


if __name__ == "__main__":
    main()
