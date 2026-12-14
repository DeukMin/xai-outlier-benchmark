"""Outlier detection quality of the row-level methods, without training any model.

    python -m src.detection --config configs/smoke.yaml

Rebuilds each contaminated training set (same seeds and RNG as src/run.py), takes the rows each method
flags, and compares them with the rows that were actually contaminated. Contamination is injected per cell
but the methods decide per row, so the confusion matrix is row-level:

                    row with a contaminated cell   clean row
  flagged           TP                             FP
  not flagged       FN                             TN

IQR flags a row when at least one cell is outside the fences (same for iqr_drop and iqr_median).

Writes to results/<run>/tables/:
  T4_confusion.csv          per (dataset, seed, type, rate, method): TP, FN, FP, TN, recall, precision, FPR, F1
  T4_confusion_summary.csv  mean over seeds
  T4_overlap.csv            pairwise Jaccard of flagged rows, and how many contaminated rows are caught by
                            k of the methods
"""
import argparse
import itertools
import pathlib

import numpy as np
import pandas as pd
import yaml

from . import datasets, treatments
from .run import TYPE_CODE, contaminate, seed_contam_cols, split_impute

METHODS = ["iqr", "iforest", "lof"]


def _params(cfg, m):
    tp = cfg["treatment_params"]
    if m == "iqr":
        return tp.get("iqr_drop", tp.get("iqr", tp.get("iqr_median", {})))
    return tp.get(m, {})


def run(cfg):
    out = pathlib.Path(cfg.get("out_dir", "results")) / cfg["run_name"]
    rates = cfg["contamination"]["rates"]
    # 0% level (clean data): recall is undefined; FPR = share of clean rows flagged
    cells = [("none", 0.0)] if any(r == 0 for r in rates) else []
    cells += [(t, r) for t in cfg["contamination"]["types"] for r in rates if r > 0]
    conf, overlap = [], []
    for ds in cfg["datasets"]:
        d0 = datasets.load(ds)
        for seed in cfg["seeds"]:
            X_tr = split_impute(d0, seed, cfg)[0]
            d, _ = seed_contam_cols(d0, X_tr)
            for ctype, rate in cells:
                if rate == 0:
                    Xc, mask = X_tr, np.zeros(X_tr.shape, dtype=bool)
                else:
                    rng = np.random.default_rng([seed, TYPE_CODE[ctype], int(round(rate * 1000))])
                    try:
                        Xc, mask = contaminate(ctype, X_tr, d, rate, cfg, rng)
                    except Exception:
                        continue
                contam = mask.any(axis=1)
                key = dict(dataset=ds, seed=seed, type=ctype, rate=rate)
                flags = {m: treatments.flagged_rows(m, Xc, d["contam_cols"], _params(cfg, m), seed)
                         for m in METHODS}
                for m, f in flags.items():
                    conf.append(dict(key, method=m, n_rows=len(f), row_contam=float(contam.mean()),
                                     **treatments.confusion(f, contam)))
                o = dict(key, n_contam_rows=int(contam.sum()))
                for a, b in itertools.combinations(METHODS, 2):
                    u = (flags[a] | flags[b]).sum()
                    o[f"jaccard_{a}_{b}"] = float((flags[a] & flags[b]).sum() / u) if u else np.nan
                caught = np.vstack([flags[m][contam] for m in METHODS]).sum(axis=0)
                for k in range(len(METHODS) + 1):
                    o[f"contam_caught_by_{k}"] = float((caught == k).mean()) if contam.any() else np.nan
                for m in METHODS:                     # contaminated rows caught only by this method
                    others = np.any([flags[x] for x in METHODS if x != m], axis=0)
                    o[f"only_{m}"] = float((flags[m] & ~others & contam).sum() / contam.sum()) if contam.any() else np.nan
                overlap.append(o)
            print(f"  {ds} seed {seed}: done")

    (out / "tables").mkdir(parents=True, exist_ok=True)
    conf, overlap = pd.DataFrame(conf), pd.DataFrame(overlap)
    conf.to_csv(out / "tables" / "T4_confusion.csv", index=False)
    overlap.to_csv(out / "tables" / "T4_overlap.csv", index=False)
    keys = ["dataset", "type", "rate", "method"]
    summ = conf.groupby(keys)[["TP", "FN", "FP", "TN", "recall", "precision", "fpr", "f1", "flag_frac"]].mean()
    summ.round(4).to_csv(out / "tables" / "T4_confusion_summary.csv")

    pd.set_option("display.width", 220)
    pct = lambda s: (100 * s).round(1)
    for m in ["recall", "precision", "fpr"]:
        print(f"\n{m} (%), mean over seeds:")
        print(pct(conf.pivot_table(index=["dataset", "type", "rate"], columns="method", values=m)).to_string())
    oc = [c for c in overlap.columns if c.startswith(("jaccard", "contam_caught", "only_"))]
    print("\nOverlap between methods (%), mean over seeds:")
    print(pct(overlap.groupby(["dataset", "type", "rate"])[oc].mean()).to_string())
    print(f"\nWrote {out / 'tables'}/T4_confusion*.csv and T4_overlap.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(yaml.safe_load(open(ap.parse_args().config)))


if __name__ == "__main__":
    main()
