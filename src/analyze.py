"""Aggregate results: figures F1-F5, tables T2-T7 and summary.md.

    python -m src.analyze --run results/smoke --lang en

- Raw SHAP errors are not averaged across datasets; pooled results use relative changes (pred_deg,
  Relative SHAP Error) and ranks within each dataset.
- A condition is "prediction-stable / explanation-unstable" when its prediction degradation is in the low
  group but its explanation degradation is in the high group of the same dataset. Percentile thresholds come
  from the config (analysis.discordance), with a sensitivity analysis.
- Mean ± std over seeds; Spearman between prediction and explanation degradation per dataset / outlier type;
  Friedman with Wilcoxon-Holm and Nemenyi post-hoc tests for treatments.
- Relative errors and row-removal fractions are reported in %; raw files store ratios, converted once in load().
- Conditions where a treatment left too few rows ('failed') are shown as '–'.
"""
import argparse
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, spearmanr, wilcoxon

# critical values q_0.05 of the Nemenyi test by number of treatments k (Demsar, 2006, JMLR 7, table 5a)
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}

TYPE_ORDER = ["cellwise", "rowwise", "multivariate"]
PCT_COLS = ["pred_deg", "logloss_deg", "rel_shap_err", "drop_frac"]   # converted to % in load()
DEFAULT_THRESHOLDS = {"main": [1 / 3, 2 / 3], "sensitivity": [[0.25, 0.75]]}


def load(run):
    files = sorted((run / "raw").glob("*.csv"))
    if not files:
        raise SystemExit(f"No result files in {run / 'raw'}")
    parts = []
    for f in files:
        d = pd.read_csv(f)
        # files without a pred_deg_unit column store pred_deg in %; convert to a ratio
        if "pred_deg" in d and "pred_deg_unit" not in d:
            d["pred_deg"] = d["pred_deg"] / 100
            d["pred_deg_unit"] = "ratio"
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    for col in PCT_COLS:                                  # report in %
        if col in df:
            df[col] = df[col] * 100
    return df


def thresholds(run):
    try:
        cfg = json.loads((run / "run_meta.json").read_text())["config"]
        return cfg.get("analysis", {}).get("discordance", DEFAULT_THRESHOLDS)
    except Exception:
        return DEFAULT_THRESHOLDS


def condition_table(cond):
    """One row per (dataset, type, rate, treatment), mean over seeds (rate > 0 only), with percentile ranks
    within each dataset (0 = least degradation, 1 = most)."""
    c = (cond[cond.rate > 0]
         .groupby(["dataset", "type", "rate", "treatment"])[["pred_deg", "rel_shap_err"]]
         .mean().reset_index())
    c["pred_pct"] = c.groupby("dataset")["pred_deg"].rank(pct=True)
    c["shap_pct"] = c.groupby("dataset")["rel_shap_err"].rank(pct=True)
    return c


def discordant(c, low, high):
    return (c.pred_pct <= low) & (c.shap_pct >= high)


def plot_curves(cond, metric, ylabel, fname, run):
    dsets = sorted(cond.dataset.unique())
    types = [t for t in TYPE_ORDER if t in cond.type.unique()]
    treats = list(dict.fromkeys(cond.treatment))
    fig, axes = plt.subplots(len(dsets), len(types), figsize=(4.2 * len(types), 3.2 * len(dsets)),
                             squeeze=False, sharex=True)
    zero = cond[cond.rate == 0]
    for i, ds in enumerate(dsets):
        for j, t in enumerate(types):
            ax = axes[i, j]
            sub = pd.concat([zero[zero.dataset == ds], cond[(cond.dataset == ds) & (cond.type == t)]])
            for tr in treats:
                g = sub[sub.treatment == tr].groupby("rate")[metric].agg(["mean", "std"])
                if g.empty:
                    continue
                ax.plot(g.index * 100, g["mean"], marker="o", ms=3, label=tr)
                ax.fill_between(g.index * 100, g["mean"] - g["std"], g["mean"] + g["std"], alpha=0.12)
            ax.set_title(f"{ds} · {t}", fontsize=10)
            ax.grid(alpha=0.3)
            if i == len(dsets) - 1:
                ax.set_xlabel("Contamination rate (%)")
            if j == 0:
                ax.set_ylabel(ylabel)
    axes[0, -1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle(f"{ylabel} vs. contamination rate (mean ± std over seeds; 0 = identical to clean model)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))                     # leave room for the title
    fig.savefig(run / "figures" / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)


T6_METRICS = [("pred_deg", "Relative prediction error (%) — AUROC (classification) / RMSE (regression)", 2),
              ("logloss_deg", "Relative change in log loss (%) — classification only", 2),
              ("pred_drift", "Prediction Drift — mean |f(x) − f_clean(x)| on the test set "
                             "(log-odds for classification, target units for regression; not %)", 3),
              ("rel_shap_err", "Relative SHAP Error (%)", 2),
              ("drop_frac", "Rows removed (%)", 2)]


def highlight_tables(cond, failed, out):
    """Table T6: one row per (dataset, type, rate), one column per treatment, cell = mean ± std over seeds.
    Best = lowest (green, bold), worst = highest (red). '–' = failed in every seed; '†k/n' = only k of n
    seeds ran (mean/std over those). 'Rows removed' is not highlighted."""
    allc = pd.concat([cond.assign(_ok=1), failed.assign(_ok=0)], ignore_index=True)
    # rate 0 (type = "none") = treatment on clean data; listed first within each dataset
    if allc.empty:
        return
    treats = list(dict.fromkeys(cond.treatment))
    n_seeds = allc.seed.nunique()
    keys = ["dataset", "type", "rate"]
    sheets = {}
    md = ["## T6: results by condition (best **bold**, worst _italic_; – = failed)", ""]
    tex = []
    for col, title, dec in T6_METRICS:
        if col not in allc or allc.loc[allc._ok == 1, col].isna().all():
            continue
        sub = allc if col != "logloss_deg" else allc[allc.task == "classification"]
        ok = sub if col == "drop_frac" else sub[sub._ok == 1]    # failed conditions still have a drop fraction
        mean = ok.pivot_table(index=keys, columns="treatment", values=col, aggfunc="mean")
        sd = ok.pivot_table(index=keys, columns="treatment", values=col, aggfunc="std")
        n = sub.pivot_table(index=keys, columns="treatment", values="_ok", aggfunc="sum")
        idx = sub.groupby(keys).size().index
        mean, sd, n = (m.reindex(index=idx, columns=treats) for m in (mean, sd, n))
        idx = sorted(idx, key=lambda k: (k[0], -1 if k[1] == "none" else
                                         TYPE_ORDER.index(k[1]) if k[1] in TYPE_ORDER else 9, k[2]))
        rows = []
        for k in idx:
            mu = mean.loc[k]
            score = col != "drop_frac" and mu.notna().sum() >= 2
            best = mu.idxmin() if score else None
            worst = mu.idxmax() if score else None
            cells = {}
            for t in treats:
                if pd.isna(mu[t]):
                    cells[t] = ("–", "")
                    continue
                s_ = sd.loc[k, t]
                txt = f"{mu[t]:.{dec}f} ± {0 if pd.isna(s_) else s_:.{dec}f}"
                if col != "drop_frac" and n.loc[k, t] < n_seeds:
                    txt += f" †{int(n.loc[k, t])}/{n_seeds}"
                cells[t] = (txt, "best" if t == best else "worst" if t == worst else "")
            rows.append((k, cells))
        sheets[col] = (title, rows)

        # markdown
        md += [f"### {title}", "", "| dataset | type | rate | " + " | ".join(treats) + " |",
               "|" + "---|" * (3 + len(treats))]
        for (ds, ty, r), cells in rows:
            def fmt(c):
                return f"**{c[0]}**" if c[1] == "best" else f"_{c[0]}_" if c[1] == "worst" else c[0]
            md.append(f"| {ds} | {ty} | {r * 100:g}% | " + " | ".join(fmt(cells[t]) for t in treats) + " |")
        md.append("")

        # LaTeX (needs \usepackage[table]{xcolor}, booktabs, longtable)
        def esc(x):
            return (str(x).replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$")
                    .replace("–", "--").replace("†", r"$^\dagger$"))

        def tc(c):
            if c[1] == "best":
                return r"\cellcolor{green!18}\textbf{" + esc(c[0]) + "}"
            if c[1] == "worst":
                return r"\cellcolor{red!15}" + esc(c[0])
            return esc(c[0])

        tex += [r"\subsection*{" + esc(title) + "}", r"{\footnotesize\setlength{\tabcolsep}{3pt}",
                r"\begin{longtable}{lll" + "r" * len(treats) + "}", r"\toprule",
                "Dataset & Type & Rate & " + " & ".join(r"\texttt{" + esc(t) + "}" for t in treats) + r" \\",
                r"\midrule", r"\endhead"]
        prev = None
        for (ds, ty, r), cells in rows:
            if prev is not None and ds != prev:
                tex.append(r"\midrule")
            tex.append((esc(ds) if ds != prev else "") + f" & {ty} & {r * 100:g}" + r"\% & "
                       + " & ".join(tc(cells[t]) for t in treats) + r" \\")
            prev = ds
        tex += [r"\bottomrule", r"\end{longtable}}", ""]

    (out / "tables" / "T6_highlight.md").write_text("\n".join(md), encoding="utf-8")
    head = ("% Table T6 (generated by src/analyze.py). Needs: \\usepackage[table]{xcolor}, booktabs, longtable\n"
            "% Green + bold = best (lowest); red = worst (highest); -- = failed;\n"
            "% dagger k/n = only k of n seeds ran\n")
    (out / "tables" / "T6_highlight.tex").write_text(head + "\n".join(tex), encoding="utf-8")
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        wb = Workbook()
        wb.remove(wb.active)
        green, red = PatternFill("solid", fgColor="C6EFCE"), PatternFill("solid", fgColor="FFC7CE")
        for col, (title, rows) in sheets.items():
            ws = wb.create_sheet(col[:31])
            ws.append([title])
            ws["A1"].font = Font(bold=True)
            ws.append(["Green + bold = best (lowest), red = worst (highest), – = failed (no rows left), "
                       "†k/n = only k of n seeds ran. Values: mean ± std over seeds, in %."])
            ws.append(["dataset", "type", "rate (%)"] + treats)
            for c in ws[3]:
                c.font = Font(bold=True)
            for (ds, ty, r), cells in rows:
                ws.append([ds, ty, r * 100] + [cells[t][0] for t in treats])
                for j, t in enumerate(treats):
                    cell = ws.cell(row=ws.max_row, column=4 + j)
                    cell.alignment = Alignment(horizontal="right")
                    if cells[t][1] == "best":
                        cell.fill, cell.font = green, Font(bold=True)
                    elif cells[t][1] == "worst":
                        cell.fill = red
            for letter, w in zip("ABCDEFGHIJ", [18, 13, 9] + [17] * len(treats)):
                ws.column_dimensions[letter].width = w
        wb.save(out / "tables" / "T6_highlight.xlsx")
    except ImportError:
        pass
    for col, (title, rows) in sheets.items():           # CSV copies
        pd.DataFrame([dict(dataset=k[0], type=k[1], rate=k[2], **{t: c[t][0] for t in treats})
                      for k, c in rows]).to_csv(out / "tables" / f"T6_{col}.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="treatments to leave out of the analysis, e.g. --exclude lof (raw files are not changed)")
    ap.add_argument("--lang", choices=["en"], default="en", help="label language (English only)")
    ap.add_argument("--out", default=None, help="output directory for figures/tables/summary (default: --run)")
    args = ap.parse_args()
    run = pathlib.Path(args.run)
    out = pathlib.Path(args.out) if args.out else run
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    th = thresholds(run)
    low, high = th["main"]

    df = load(run)
    if args.exclude:
        df = df[~df.treatment.isin(args.exclude)]
        print(f"Excluded from analysis: {', '.join(args.exclude)}")
    errors = df[df.kind == "error"]
    failed = df[df.kind == "failed"]
    cond = df[df.kind == "condition"].copy()
    highlight_tables(cond, failed, out)
    reseed_lines = []
    if (df.kind == "reseed").any():                       # clean data, only the init seed changed
        rs = df[df.kind == "reseed"]
        cols = [m for m in ["pred_deg", "logloss_deg", "pred_drift", "rel_shap_err"] if m in rs]
        g = rs.groupby("dataset")[cols]
        t7 = g.mean().round(4).join(g.std().round(4), rsuffix="_sd")
        t7.to_csv(out / "tables" / "T7_reseed_baseline.csv")
        reseed_lines = ["## Retraining baseline (T7_reseed_baseline.csv)", "",
                        "Same clean data, only the model init seed changed (mean over seeds; %, drift in output units):",
                        "", "```", g.mean().round(3).to_string(), "```", ""]

    # ---------------- T2: mean ± std over seeds
    metrics = [m for m in ["pred_deg", "logloss_deg", "pred_drift", "auroc", "f1", "accuracy", "log_loss", "rmse", "mae", "r2",
                           "rel_shap_err", "mse_shap", "cosine", "spearman", "top3", "top5",
                           "n_train_after", "drop_frac", "cells_edited", "row_contam", "cell_contam"]
               if m in cond]
    g = cond.groupby(["dataset", "type", "rate", "treatment"])[metrics]
    g.mean().round(5).join(g.std().round(5), rsuffix="_sd").to_csv(out / "tables" / "T2_summary.csv")

    # ---------------- rate 0: effect of the treatment alone on uncontaminated data
    zero = cond[cond.rate == 0]
    zero_lines = []
    if len(zero):
        z = zero.groupby(["dataset", "treatment"])[[m for m in ["pred_deg", "logloss_deg", "pred_drift",
                                                                "rel_shap_err", "drop_frac"] if m in zero]]
        zt = z.mean().round(4).join(z.std().round(4), rsuffix="_sd")
        zt.to_csv(out / "tables" / "T2_rate0.csv")
        piv = lambda col: zero.pivot_table(index="dataset", columns="treatment", values=col).round(3)
        zero_lines = ["## Rate 0%: treatments on uncontaminated data (T2_rate0.csv)", "",
                      "Relative prediction error (mean over seeds):", "", "```", piv("pred_deg").to_string(), "```", "",
                      "Relative SHAP Error (mean over seeds):", "", "```", piv("rel_shap_err").to_string(), "```", "",
                      "Rows removed:", "", "```", piv("drop_frac").to_string(), "```", ""]
    if not (cond.rate > 0).any():                      # only rate 0: no RQ2/RQ3
        lines = [f"# Summary: {run.name}", "", f"- Datasets: {', '.join(sorted(cond.dataset.unique()))}",
                 f"- Seeds: {cond.seed.nunique()} · successful conditions: {len(cond)} · errors: {len(errors)}",
                 ""] + zero_lines
        if len(errors):
            lines += ["## Errors", "", errors.reindex(columns=["dataset", "seed", "treatment", "error"])
                      .drop_duplicates().to_string(index=False)]
        (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))
        return

    # ---------------- F1, F2 (per dataset)
    plot_curves(cond, "pred_deg", "Relative prediction error (%)", "F1_prediction_curves.png", out)
    if "logloss_deg" in cond and cond.logloss_deg.notna().any():
        plot_curves(cond[cond.task == "classification"], "logloss_deg", "Relative change in log loss (%)",
                    "F1b_logloss_curves.png", out)
    if "pred_drift" in cond and cond.pred_drift.notna().any():
        plot_curves(cond, "pred_drift", "Prediction Drift (mean |delta raw output|)", "F1c_prediction_drift.png", out)
    plot_curves(cond, "rel_shap_err", "Relative SHAP Error (%)", "F2_shap_curves.png", out)

    # ---------------- RQ2: discordance region by within-dataset percentile ranks
    c = condition_table(cond)
    c["disc"] = discordant(c, low, high)
    for lo, hi in th.get("sensitivity", []):
        c[f"disc_{lo:g}_{hi:g}"] = discordant(c, lo, hi)
    c.to_csv(out / "tables" / "RQ2_conditions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.add_patch(plt.Rectangle((0, high), low, 1.02 - high, color="tab:red", alpha=0.08, lw=0))
    for t in [t for t in TYPE_ORDER if t in c.type.unique()]:
        s = c[c.type == t]
        ax.scatter(s.pred_pct, s.shap_pct, s=18 + 60 * s.rate, alpha=0.7, label=t)
    ax.axvline(low, c="grey", ls="--", lw=1); ax.axhline(high, c="grey", ls="--", lw=1)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Percentile rank of prediction degradation (within dataset)")
    ax.set_ylabel("Percentile rank of Relative SHAP Error (within dataset)")
    ax.set_title(f"F3 · Shaded region: prediction in low group, SHAP in high group\n"
                 f"(thresholds {low:.2f} / {high:.2f}; {c.disc.mean():.0%} of conditions)", fontsize=10)
    ax.legend(title="Outlier type (marker size = rate)", fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "F3_discordance.png", dpi=150); plt.close(fig)

    # Spearman correlation between prediction and explanation degradation, per dataset x type
    corr = []
    for (ds, t), s in c.groupby(["dataset", "type"]):
        if len(s) >= 5:
            r = spearmanr(s.pred_deg, s.rel_shap_err)
            corr.append(dict(dataset=ds, type=t, n=len(s), spearman_rho=round(float(r.statistic), 3),
                             p_value=round(float(r.pvalue), 4)))
    corr = pd.DataFrame(corr)
    corr.to_csv(out / "tables" / "RQ2_correlation.csv", index=False)

    # ---------------- F4: mean SHAP percentile rank by treatment x type (pooled over datasets via ranks)
    h = c.pivot_table(index="treatment", columns="type", values="shap_pct", aggfunc="mean")
    h = h[[t for t in TYPE_ORDER if t in h.columns]]
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * h.shape[1], 0.5 + 0.45 * h.shape[0]))
    im = ax.imshow(h.values, cmap="Reds", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(h.shape[1]), h.columns); ax.set_yticks(range(h.shape[0]), h.index)
    for (i, j), v in np.ndenumerate(h.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="SHAP error rank (within dataset)")
    ax.set_title("F4 · SHAP deviation by treatment x outlier type", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "figures" / "F4_heatmap.png", dpi=150); plt.close(fig)

    # ---------------- F5 + T3: treatment ranks under both criteria (ranked within each block)
    blocks = cond[cond.rate > 0].groupby(["dataset", "type", "rate", "treatment"])[["pred_deg", "rel_shap_err"]].mean()
    rp = blocks["pred_deg"].unstack("treatment").dropna(axis=0)
    rs = blocks["rel_shap_err"].unstack("treatment").dropna(axis=0)
    rank_p, rank_s = rp.rank(axis=1).mean(), rs.rank(axis=1).mean()
    order = rank_p.sort_values().index
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(order))
    ax.bar(x - 0.2, rank_p[order], 0.4, label="by prediction")
    ax.bar(x + 0.2, rank_s[order], 0.4, label="by explanation (SHAP)")
    ax.set_xticks(x, order, rotation=30, ha="right")
    ax.set_ylabel("Mean rank (1 = best)")
    tau = kendalltau(rank_p[order], rank_s[order]).statistic
    ax.set_title(f"F5 · Treatment ranks under the two criteria (Kendall tau = {tau:.2f})", fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "figures" / "F5_rank_disagreement.png", dpi=150); plt.close(fig)

    # Friedman over datasets (one block per dataset). A treatment's value in a dataset is the mean over the
    # (type, rate) cells where every treatment ran, so no treatment gains by skipping hard cells.
    t3, post, nem = [], [], []
    common = blocks["rel_shap_err"].unstack("treatment").dropna(axis=0).index
    for crit in ["pred_deg", "rel_shap_err"]:
        M = blocks[crit].unstack("treatment").loc[common].groupby(level="dataset").mean()
        row = dict(criterion=crit, n_datasets=M.shape[0], n_treatments=M.shape[1],
                   mean_rank=json.dumps(M.rank(axis=1).mean().round(2).to_dict()))
        if M.shape[0] >= 3 and M.shape[1] >= 3:
            st = friedmanchisquare(*[M[col] for col in M.columns])
            row.update(friedman_chi2=round(float(st.statistic), 3), p_value=round(float(st.pvalue), 4))
            # post-hoc: pairwise Wilcoxon with Holm correction; median difference as effect size
            pairs = [(a, b) for k, a in enumerate(M.columns) for b in M.columns[k + 1:]]
            ps = []
            for a, b in pairs:
                diff = M[a] - M[b]
                p = float(wilcoxon(M[a], M[b]).pvalue) if (diff != 0).any() else 1.0
                ps.append(p)
                post.append(dict(criterion=crit, a=a, b=b, median_diff=round(float(diff.median()), 4),
                                 p_raw=round(p, 4)))
            order_p = np.argsort(ps); m = len(ps); adj = np.empty(m); running = 0.0
            for rank, idx in enumerate(order_p):
                running = max(running, min(1.0, (m - rank) * ps[idx])); adj[idx] = running
            for k, idx in enumerate(range(len(post) - m, len(post))):
                post[idx]["p_holm"] = round(float(adj[k]), 4)
            # post-hoc Nemenyi (Demsar 2006): two treatments differ if their mean ranks differ by more than CD
            k_t, n_d = M.shape[1], M.shape[0]
            if k_t in NEMENYI_Q05:
                cd = NEMENYI_Q05[k_t] * np.sqrt(k_t * (k_t + 1) / (6 * n_d))
                mr = M.rank(axis=1).mean()
                row["nemenyi_cd"] = round(float(cd), 3)
                for a, b in pairs:
                    nem.append(dict(criterion=crit, a=a, b=b, rank_a=round(float(mr[a]), 2),
                                    rank_b=round(float(mr[b]), 2), rank_diff=round(float(abs(mr[a] - mr[b])), 2),
                                    cd=round(float(cd), 3), significant=bool(abs(mr[a] - mr[b]) > cd)))
        t3.append(row)
    pd.DataFrame(t3).to_csv(out / "tables" / "T3_friedman.csv", index=False)
    pd.DataFrame(post).to_csv(out / "tables" / "T3_posthoc_wilcoxon_holm.csv", index=False)
    nem = pd.DataFrame(nem)
    nem.to_csv(out / "tables" / "T3_posthoc_nemenyi.csv", index=False)
    pd.DataFrame({"rank_prediction": rank_p, "rank_explanation": rank_s}).round(2).to_csv(
        out / "tables" / "T3_ranks.csv")

    # ---------------- summary.md
    lines = [f"# Summary: {run.name}", ""] + zero_lines + [
             f"- Datasets: {', '.join(sorted(cond.dataset.unique()))}",
             f"- Seeds: {cond.seed.nunique()} · successful conditions: {len(cond)} · "
             f"failed (shown as '–'): {len(failed)} · other errors: {len(errors)}",
             "- Units: all relative errors and row-removal fractions are in %.",
             "", "## RQ2: discordance region", "",
             f"Thresholds: prediction degradation in the low group (percentile rank ≤ {low:.2f}) and "
             f"Relative SHAP Error in the high group (≥ {high:.2f}), ranked within each dataset.", "",
             f"- Total: {c.disc.sum()} / {len(c)} conditions ({c.disc.mean():.0%}).", "",
             "Share by dataset x outlier type:", "", "```",
             c.pivot_table(index="dataset", columns="type", values="disc", aggfunc="mean").round(2).to_string(),
             "```", ""]
    sens_cols = ["disc"] + [col for col in c.columns if col.startswith("disc_")]
    lines += ["Threshold sensitivity (share by dataset):", "", "```",
              c.groupby("dataset")[sens_cols].mean().round(2)
              .rename(columns={"disc": f"{low:.2f}/{high:.2f} (main)"}).to_string(), "```", "",
              "Spearman correlation between prediction degradation and Relative SHAP Error (by dataset x type):", "",
              "```", corr.to_string(index=False) if len(corr) else "(not enough conditions)", "```", "",
              "## RQ3: treatment ranks", "",
              f"- Kendall tau between the two rankings = {tau:.2f} (1 = identical).",
              f"- Best by prediction: {rank_p.idxmin()} · best by explanation: {rank_s.idxmin()}", "",
              "Mean ranks (T3_ranks.csv):", "", "```",
              pd.DataFrame({"by prediction": rank_p, "by SHAP": rank_s}).round(2).sort_values("by prediction")
              .to_string(), "```", "",
              "Friedman over datasets (T3_friedman.csv; post-hoc in T3_posthoc_wilcoxon_holm.csv):", "",
              "```", pd.DataFrame(t3).to_string(index=False), "```", "",
              "Post-hoc Nemenyi, alpha = 0.05 (T3_posthoc_nemenyi.csv), significantly different pairs:", "", "```",
              (nem[nem.significant].drop(columns="significant").to_string(index=False)
               if len(nem) and nem.significant.any() else "(none)"), "```", "",
              (lambda nd, npair: f"Note: with {nd} datasets, the smallest attainable pairwise Wilcoxon p = 2/2^{nd} ≈ "
               f"{2 / 2 ** nd:.4f}; after Holm over {npair} pairs, the smallest p is {min(1, npair * 2 / 2 ** nd):.3f}"
               + (", so no pair can reach < 0.05 and Wilcoxon–Holm is descriptive only."
                  if npair * 2 / 2 ** nd >= 0.05 else "."))(
                  cond.dataset.nunique(), max(len(post) // 2, 1))
              if len(post) else
              f"Note: only {cond.dataset.nunique()} datasets (< 3), so Friedman/Nemenyi were not run; "
              "the ranks above are descriptive only."]
    if len(failed):
        lines += ["", "## Failed conditions", "",
                  failed.reindex(columns=["dataset", "seed", "type", "rate", "treatment", "n_train_after", "drop_frac"])
                  .to_string(index=False)]
    if len(errors):
        lines += ["", "## Errors", "", errors.reindex(columns=["dataset", "seed", "type", "rate", "treatment", "error"])
                  .drop_duplicates().to_string(index=False)]
    lines += [""] + reseed_lines if reseed_lines else []
    hl = out / "tables" / "T6_highlight.md"
    if hl.exists():
        lines += ["", hl.read_text(encoding="utf-8")]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nFigures: {out / 'figures'}  ·  Tables: {out / 'tables'}")


if __name__ == "__main__":
    main()
