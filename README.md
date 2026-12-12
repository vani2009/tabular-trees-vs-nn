# Tabular Trees vs. Neural Networks

Small-scale reproduction of Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022), *"Why do tree-based models still outperform deep learning on typical tabular data?"* ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)).

## Goal

Test the paper's core empirical findings on medium-sized tabular regression tasks:
1. **Baseline performance:** Tree-based ensembles outperform standard neural networks (MLPs) across typical tabular datasets.
2. **Uninformative features (`drop_half`, `add_noise`):** Tree models are more robust to irrelevant/noisy features than MLPs, while removing low-importance features helps the MLP / narrows the gap.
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
   - `pol` (15,000 rows, 48 numeric features)
   - `wine_quality` (6,497 rows, 11 numeric features)

### Models, Search Budget & Seeds
- **Models (`tabular_benchmark.py`):**
  - `rf`: `RandomForestRegressor`
  - `gbt`: `HistGradientBoostingRegressor`
  - `mlp`: `QuantileTransformer` + `MLPRegressor` (early stopping, `max_iter=200`)
  - All models wrap target scaling with `TransformedTargetRegressor(..., transformer=StandardScaler())`.
- **Base sanity run (`results_base.csv`):** `--experiments base --n_iter 10 --seeds 2 --max_rows 4000` (run separately with `--log_target` for `cars.csv` and without `--log_target` for OpenML).
- **Full 4-experiment runs (`results_cars.csv`, `results_all.csv`):** `--n_iter 20 --seeds 3 --max_rows 6000` across `base`, `drop_half`, `add_noise`, and `rotate`.

### Commands
```bash
# Cars (with log_target)
python tabular_benchmark.py --datasets csv:data/cars.csv:price --experiments base drop_half add_noise rotate --n_iter 20 --seeds 3 --max_rows 6000 --log_target --out results_cars.csv

# OpenML (without log_target)
python tabular_benchmark.py --datasets cpu_act elevators house_16H pol wine_quality --experiments base drop_half add_noise rotate --n_iter 20 --seeds 3 --max_rows 6000 --out results_all.csv
```

## Differences from the Paper

- **Models:** Uses `scikit-learn`'s `MLPRegressor` and `HistGradientBoostingRegressor` instead of PyTorch MLP/ResNet/FT-Transformer and XGBoost.
- **Scale:** Far fewer datasets (5 OpenML + 1 Kaggle vs. 45), smaller random-search budget (`n_iter=20` vs. hundreds), fewer seeds (`3`), and `--max_rows 6000` (vs. up to 10,000+ in the paper).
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

**OpenML (`results_all.csv`: `cpu_act`, `elevators`, `house_16H`, `pol`, `wine_quality`, mean ± std across 3 seeds):**

| experiment | `gbt` | `mlp` | `rf` |
| --- | ---: | ---: | ---: |
| `base` | **0.770 ± 0.007** | 0.736 ± 0.011 | 0.760 ± 0.003 |
| `drop_half` | **0.744 ± 0.003** | 0.720 ± 0.023 | 0.743 ± 0.005 |
| `add_noise` | **0.757 ± 0.008** | 0.690 ± 0.018 | 0.738 ± 0.001 |
| `rotate` | 0.718 ± 0.004 | **0.748 ± 0.015** | 0.693 ± 0.006 |

![OpenML Learning Curves](curves_all.png)

**Used Cars (`results_cars.csv`: `csv:data/cars.csv:price`, `--log_target`, mean ± std across 3 seeds):**

| experiment | `gbt` | `mlp` | `rf` |
| --- | ---: | ---: | ---: |
| `base` | **0.954 ± 0.006** | 0.947 ± 0.005 | **0.954 ± 0.004** |
| `drop_half` | **0.953 ± 0.005** | 0.940 ± 0.008 | 0.952 ± 0.004 |
| `add_noise` | **0.947 ± 0.004** | 0.933 ± 0.004 | 0.935 ± 0.004 |
| `rotate` | 0.950 ± 0.001 | **0.952 ± 0.002** | 0.945 ± 0.005 |

![Cars Learning Curves](curves_cars.png)

## What Matched the Paper and What Didn't

- **Matched:**
  - **Trees beat MLPs on `base`:** `gbt` (`0.770`) and `rf` (`0.760`) both outperform `mlp` (`0.736`) on average across the 5 OpenML datasets, and also beat `mlp` on `cars.csv` (`0.954` vs. `0.947`).
  - **`add_noise` hurts MLP much more than trees:** Appending 50% noise features drops `mlp` by `-0.046` on OpenML (`0.736 -> 0.690`; e.g., `pol` drops `0.910 -> 0.848` and `house_16H` drops `0.498 -> 0.405`), while `gbt` drops only `-0.013` (`0.770 -> 0.757`). On `cars.csv`, `mlp` drops `-0.014` (`0.947 -> 0.933`) vs. `-0.007` for `gbt`.
  - **`rotate` hurts trees much more than MLP:** Rotating the standardized feature space causes `gbt` to drop `-0.052` (`0.770 -> 0.718`) and `rf` to drop `-0.067` (`0.760 -> 0.693`) on OpenML, while `mlp` actually improves slightly (`0.736 -> 0.748`) and overtakes both tree models—most dramatically on `pol` (`0.910 -> 0.988`) and `cars.csv` (`0.952` vs. `0.950` `gbt` and `0.945` `rf`).
- **What differed / nuances:**
  - **`drop_half` did not consistently boost `mlp`:** Keeping only the top 50% RF-important features slightly improved `mlp` on `cpu_act` (`0.965 -> 0.975`) and `pol` (`0.910 -> 0.914`), but lowered `mlp` on `elevators`, `house_16H`, `wine_quality`, and `cars.csv`, reducing the OpenML mean from `0.736` to `0.720` (though the `gbt`–`mlp` gap narrowed from `0.034` to `0.024`). Many remaining features in the bottom 50% still carried useful signal.
  - **`elevators` favored `mlp` in `base`:** `mlp` beat `gbt` and `rf` on `elevators` even without rotation (`0.910` vs. `0.873` and `0.788`), likely due to smooth continuous control variables.
  - **`wine_quality` showed little rotation penalty:** On `wine_quality`, `rf` (`0.497 -> 0.483`) and `gbt` (`0.457 -> 0.446`) barely degraded under rotation and still outperformed `mlp` (`0.407`).

## Limitations

- Small random-search budget (`n_iter=20`) and limited hyperparameter grids.
- `scikit-learn`'s `MLPRegressor` lacks modern tabular deep learning inductive biases (e.g., ResNet skip connections, periodic/piecewise-linear embeddings, FT-Transformer attention, AdamW/cosine scheduling).
- Only 5 OpenML datasets + 1 Kaggle dataset, subsampled to `max_rows=6000` over 3 random seeds.
- Single 60/20/20 train/validation/test split per seed rather than k-fold cross-validation.
