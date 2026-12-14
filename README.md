# XAI Outlier Benchmark

Measures how outliers in the training data, and the treatments used to clean them, change a model's predictions and its SHAP explanations (XGBoost + TreeSHAP, MLP + DeepSHAP).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # exact versions: requirements-lock.txt
```

## Usage

```bash
# smoke test: synthetic data, no download, a few minutes
python -m src.run --config configs/smoke.yaml --jobs 2
python -m src.analyze --run results/smoke --lang en

# main experiments (XGBoost, then MLP)
python -m src.run --config configs/main_v2.yaml --jobs 4
python -m src.detection --config configs/main_v2.yaml
python -m src.analyze --run results/main_v2 --lang en

python -m src.run --config configs/main_mlp_v2.yaml --jobs 4
python -m src.analyze --run results/main_mlp_v2 --lang en

# tests
python -m pytest -q tests
```

Outputs are written to `results/<run_name>/`.

## Datasets

- Classification: Adult, Bank Marketing, Breast Cancer, Diabetes (Pima Indians)
- Regression: California Housing, Concrete Compressive Strength, Energy Efficiency, Bike Sharing

UCI and OpenML datasets are downloaded on first use.
