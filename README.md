# Tabular Trees vs. Neural Networks

Small-scale reproduction of Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022), *"Why do tree-based models still outperform deep learning on typical tabular data?"* ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)).

## Goal

Test the paper's core empirical findings on medium-sized tabular regression tasks:
1. **Baseline performance:** Tree-based ensembles outperform standard neural networks (MLPs) across typical tabular datasets.
2. **Uninformative features (`drop_half`, `add_noise`):** Tree models are more robust to irrelevant/noisy features than MLPs, while removing low-importance features narrows the gap.
3. **Rotational invariance (`rotate`):** Randomly rotating the standardized feature space hurts axis-aligned tree splits much more than MLPs, reversing or closing the gap.

## Setup

### Environment
```bash
pip install -r requirements.txt
```

### Data
Raw datasets are **not** committed to this repository (to respect Kaggle dataset redistribution terms).

1. **Used Car Prices (`data/cars.csv`)** — Download `vw.csv` and `audi.csv` from the Kaggle **"100,000 UK Used Car Data set"** (`https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes`), place both files in `data/`, and combine them:
   ```bash
   python -c "import pandas as pd; pd.concat([pd.read_csv('data/vw.csv'), pd.read_csv('data/audi.csv')]).to_csv('data/cars.csv', index=False)"
   ```
   This produces 25,825 rows × 9 columns (`model`, `year`, `price`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`); `price` is log-transformed via `--log_target`.

2. **OpenML Regression Datasets** (downloaded automatically via `sklearn.datasets.fetch_openml`, version 1):
   - `cpu_act` (8,192 rows, 21 numeric features)
   - `elevators` (16,599 rows, 18 numeric features)
   - `house_16H` (22,784 rows, 16 numeric features)
   - Also verified in the base run (`results_base.csv`): `pol` (15,000 rows, 48 numeric features) and `wine_quality` (6,497 rows, 11 numeric features)

### Models, Search Budget & Seeds
- **Models (`tabular_benchmark.py`):**
  - `rf`: `RandomForestRegressor`
  - `gbt`: `HistGradientBoostingRegressor`
  - `mlp`: `QuantileTransformer` + `MLPRegressor` (early stopping, `max_iter=200`)
  - All models wrap target scaling with `TransformedTargetRegressor(..., transformer=StandardScaler())`.
- **Base sanity run (`results_base.csv`):** `--experiments base --n_iter 10 --seeds 2 --max_rows 4000` (run separately with `--log_target` for `cars.csv` and without `--log_target` for OpenML).
- **Full 4-experiment runs (`results_cars.csv`, `results_ota.csv`):** `--n_iter 20 --seeds 3 --max_rows 6000` across `base`, `drop_half`, `add_noise`, and `rotate`.

### Commands
```bash
# Cars (with log_target)
python tabular_benchmark.py --datasets csv:data/cars.csv:price --n_iter 20 --seeds 3 --max_rows 6000 --log_target --out results_cars.csv

# OpenML (without log_target)
python tabular_benchmark.py --datasets cpu_act elevators house_16H --n_iter 20 --seeds 3 --max_rows 6000 --out results_ota.csv
```

## Differences from the Paper

- **Models:** Uses `scikit-learn`'s `MLPRegressor` and `HistGradientBoostingRegressor` instead of PyTorch MLP/ResNet/FT-Transformer and XGBoost.
- **Scale:** Far fewer datasets (3–6 instead of 45), smaller random-search budget (`n_iter=20` vs. hundreds), fewer seeds (`3`), and `--max_rows 6000` (vs. up to 10,000+ in the paper).
- **Feature types:** `cars.csv` includes one-hot encoded categorical columns (`model`, `transmission`, `fuelType`), whereas the OpenML subset uses numeric columns only.

## Results

### Base Run (`results_base.csv`, `n_iter=10`, `seeds=2`, `max_rows=4000`)

| dataset | `gbt` | `rf` | `mlp` |
| --- | ---: | ---: | ---: |
| `cpu_act` | **0.985** | 0.983 | 0.952 |
| `csv:data/cars.csv:price` (`--log_target`) | 0.940 | **0.941** | 0.932 |
| `elevators` | 0.845 | 0.770 | **0.883** |
| `house_16H` | **0.538** | 0.497 | 0.473 |
| `pol` | **0.973** | 0.968 | 0.807 |
| `wine_quality` | 0.411 | **0.448** | 0.374 |
| **Overall mean (6 datasets)** | **0.782** | 0.768 | 0.737 |

### Full 4-Experiment Runs (`n_iter=20`, `seeds=3`, `max_rows=6000`)

**OpenML (`results_ota.csv`: `cpu_act`, `elevators`, `house_16H`):**

| experiment | `gbt` | `mlp` | `rf` |
| --- | ---: | ---: | ---: |
| `base` | **0.804** | 0.791 | 0.776 |
| `drop_half` | **0.785** | 0.778 | 0.761 |
| `add_noise` | **0.799** | 0.748 | 0.760 |
| `rotate` | 0.732 | **0.782** | 0.685 |

![OpenML Learning Curves](curves_ota.png)

**Used Cars (`results_cars.csv`: `csv:data/cars.csv:price`, `--log_target`):**

| experiment | `gbt` | `mlp` | `rf` |
| --- | ---: | ---: | ---: |
| `base` | **0.954** | 0.947 | **0.954** |
| `drop_half` | **0.953** | 0.940 | 0.952 |
| `add_noise` | **0.947** | 0.933 | 0.935 |
| `rotate` | 0.950 | **0.952** | 0.945 |

![Cars Learning Curves](curves_cars.png)

## What Matched the Paper and What Didn't

- **Matched:**
  - `gbt` outperformed `mlp` overall in the `base` setting (`0.782` vs. `0.737` across 6 datasets; `0.804` vs. `0.791` on the 3 OpenML datasets; `0.954` vs. `0.947` on `cars.csv`).
  - **`add_noise`:** Adding 50% pure-noise columns hurt `mlp` noticeably (`0.791 -> 0.748` on OpenML; `0.947 -> 0.933` on `cars.csv`), while `gbt` barely dropped (`0.804 -> 0.799` on OpenML).
  - **`rotate`:** Random orthogonal rotation sharply degraded axis-aligned trees (`gbt`: `0.804 -> 0.732`, `rf`: `0.776 -> 0.685` on OpenML), whereas `mlp` remained rotation-invariant (`0.791 -> 0.782`) and beat both tree models on both OpenML and `cars.csv`.
- **Did not match / nuances:**
  - On `elevators`, `mlp` beat both `gbt` and `rf` even in `base` (`0.910` vs. `0.873` and `0.788` in the full run), likely because smooth continuous control variables suit neural networks well.
  - `drop_half` slightly lowered overall test $R^2$ compared to `base` (because 50% of features in these datasets still carried useful signal), though it narrowed the `gbt`–`mlp` gap on OpenML (`0.013` → `0.007`).

## Limitations

- Small random-search budget (`n_iter=20`) and limited hyperparameter grids.
- `scikit-learn`'s `MLPRegressor` lacks modern tabular deep learning inductive biases (e.g., ResNet skip connections, periodic/piecewise-linear embeddings, FT-Transformer attention, AdamW/cosine scheduling).
- Only 3 OpenML datasets + 1 Kaggle dataset in the full 4-experiment sweep, subsampled to `max_rows=6000` over 3 random seeds.
- Single 60/20/20 train/validation/test split per seed rather than k-fold cross-validation.
