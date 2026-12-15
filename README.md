# XAI Outlier Benchmark: Predictive and explanation robustness under training-set outlier contamination

## Introduction

This repository contains the code for the manuscript "Predictive Recovery and SHAP Preservation Under Outlier Treatment" (in preparation).

The benchmark measures how outliers in the training data, and the treatments commonly used to remove them, change two things: the predictions of a model and its SHAP explanations. A clean model is trained and explained first. The training set is then contaminated with cellwise, rowwise or multivariate outliers at rates of 0–20%, cleaned with one of six treatments (none, winsorization, IQR filtering, IQR median replacement, Isolation Forest, Local Outlier Factor) and the model is retrained. Predictions and SHAP values of the retrained model are compared with those of the clean model on the same clean test set. Two model–explainer pairs are covered: XGBoost with interventional TreeSHAP, and a two-hidden-layer MLP with DeepSHAP.

## Findings

1. **Treatment effectiveness is pipeline-dependent.** IQR-based median replacement jointly improves prediction and attribution agreement in 46 of 94 complete MLP conditions, but in only 3 XGBoost conditions. On Concrete under 20% cellwise contamination, it reduces the MLP's relative RMSE deterioration from 142.6% to 22.0% and its SHAP deviation from 90.5% to 51.8%, while the same treatment worsens both for XGBoost (32.0% to 55.5% and 35.0% to 42.5%).
2. **Attribution deviation depends on retraining variability and reference-model quality.** A second clean MLP fit with a different seed already moves DeepSHAP values; untreated contamination exceeds this retraining deviation in 29 of 30 California comparisons but only 6 of 30 Breast Cancer comparisons. A better-predicting model can also agree less with a weak reference: on one Diabetes split, IQR-Median raises AUROC from 0.649 to 0.827 (clean reference: 0.695) while SHAP deviation rises from 62.4% to 397.3%.
3. **Joint improvements do not guarantee preservation of the most important feature.** On Concrete under 20% cellwise contamination, IQR-Median improves both RMSE and SHAP deviation for the MLP in every split, yet Age replaces Cement as the leading feature in all ten. On California, 2% multivariate contamination changes the XGBoost leader from Latitude to MedInc in all ten splits, with a mean RMSE change of only 1.1%.

Predictive recovery, attribution preservation and feature-level agreement are therefore distinct objectives when choosing an outlier treatment.

## About this repository

```
├── README.md
├── LICENSE
├── requirements.txt          # minimum versions
├── requirements-lock.txt     # exact versions used for the experiments
├── configs
│   ├── smoke.yaml            # synthetic data, quick check
│   ├── smoke_mlp.yaml        # MLP backend, quick check
│   ├── main_v2.yaml          # XGBoost + TreeSHAP, full experiment
│   └── main_mlp_v2.yaml      # MLP + DeepSHAP, full experiment
├── src
│   ├── run.py                # main loop: contaminate, treat, train, explain, score
│   ├── datasets.py           # dataset loaders and choice of contaminated columns
│   ├── contaminate.py        # cellwise, rowwise and multivariate contamination
│   ├── treatments.py         # outlier treatments
│   ├── model.py              # XGBoost backend
│   ├── mlp.py                # MLP backend and DeepSHAP
│   ├── explain.py            # SHAP with a fixed clean background
│   ├── metrics.py            # prediction and explanation metrics
│   ├── detection.py          # row-level detection analysis
│   └── analyze.py            # tables, figures and statistical tests
└── tests
```

## Usage

### Installation

Tested with Python 3.14.

```bash
git clone https://github.com/DeukMin/xai-outlier-benchmark.git
cd xai-outlier-benchmark
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

`torch` is needed only for the MLP backend.

### Datasets

The eight datasets are downloaded automatically on first use; no data files are stored in this repository.

| Name | Task | Source |
|---|---|---|
| `adult` | classification | UCI (id 2) |
| `bank_marketing` | classification | UCI (id 222) |
| `breast_cancer` | classification | scikit-learn |
| `diabetes` | classification | OpenML (Pima Indians, v1) |
| `california` | regression | scikit-learn |
| `concrete` | regression | UCI (id 165) |
| `energy_efficiency` | regression | UCI (id 242), target Y1 |
| `bike_sharing` | regression | UCI (id 275), hourly, target `cnt` |

### Example

A quick check on synthetic data (no download, a few minutes):

```bash
python -m pytest -q tests
python -m src.run --config configs/smoke.yaml --jobs 2
python -m src.analyze --run results/smoke --lang en
```

The full experiments:

```bash
python -m src.run --config configs/main_v2.yaml --jobs 4
python -m src.detection --config configs/main_v2.yaml
python -m src.analyze --run results/main_v2 --lang en

python -m src.run --config configs/main_mlp_v2.yaml --jobs 4
python -m src.analyze --run results/main_mlp_v2 --lang en
```

Results are written to `results/<run_name>/`: one CSV per dataset and seed in `raw/`, aggregated tables in `tables/`, figures in `figures/` and a text summary in `summary.md`. Running the same command again skips (dataset, seed) pairs that are already done.

Options of `src.run`:
- `--config`: path to the experiment configuration.
- `--jobs`: number of parallel workers. Default: 1.
- `--datasets`: run only these datasets. Default: all datasets in the config.
- `--seeds`: run only these seeds. Default: all seeds in the config.

Main options in the configuration file:
- `backend`: `xgboost`, `mlp`, or `auto` (XGBoost if installed, otherwise a scikit-learn fallback for pipeline checks).
- `datasets`, `seeds`: datasets and random seeds to run.
- `split`: fraction of the data held out for testing, e.g. `{test: 0.3, val: 0.0}`.
- `contamination.types`: any of `cellwise`, `rowwise`, `multivariate`.
- `contamination.rates`: contamination rates; 0.0 applies the treatments to the clean training set.
- `contamination.k_iqr`: distance of injected values beyond the IQR fences, in IQRs (6 in the main experiments).
- `treatments`: any of `none`, `winsor`, `iqr_drop`, `iqr_median`, `iforest`, `lof`.
- `shap.n_background`: number of clean training rows used as the SHAP background, per dataset or `all`.
- `shap.n_explain`: number of fixed test rows to explain (500 in the main experiments; `null` = the whole test set).
- `model_params` (MLP only): overrides of the MLP settings, e.g. `early_stopping`, `clip_inputs`.

## References

Manuscript in preparation.
