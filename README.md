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

- **Setup differences:** Uses `scikit-learn`'s `MLPRegressor` (with `QuantileTransformer`) and `HistGradientBoostingRegressor` instead of PyTorch MLP/ResNet/FT-Transformer and XGBoost; evaluates 5 OpenML datasets (+1 Kaggle car dataset) instead of 45, with a smaller random-search budget (`n_iter=20` vs. hundreds), 3 seeds, and `--max_rows 6000`.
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

**Per-dataset results (`results_all.csv`, mean test $R^2$ across 3 seeds):**

| dataset | exp | `gbt` | `rf` | `mlp` |
| --- | --- | ---: | ---: | ---: |
| `cpu_act` | `base` | **0.985** | 0.980 | 0.965 |
| | `drop_half` | **0.982** | 0.978 | 0.975 |
| | `add_noise` | **0.984** | 0.979 | 0.953 |
| | `rotate` | 0.938 | 0.927 | **0.967** |
| `elevators` | `base` | 0.873 | 0.788 | **0.910** |
| | `drop_half` | 0.855 | 0.793 | **0.878** |
| | `add_noise` | 0.861 | 0.760 | **0.887** |
| | `rotate` | 0.824 | 0.709 | **0.901** |
| `house_16H` | `base` | 0.554 | **0.559** | 0.498 |
| | `drop_half` | **0.519** | 0.511 | 0.480 |
| | `add_noise` | **0.551** | 0.539 | 0.405 |
| | `rotate` | 0.435 | 0.420 | **0.477** |
| `pol` | `base` | **0.979** | 0.975 | 0.910 |
| | `drop_half` | **0.978** | 0.975 | 0.914 |
| | `add_noise` | **0.974** | 0.964 | 0.848 |
| | `rotate` | 0.945 | 0.924 | **0.988** |
| `wine_quality` | `base` | 0.457 | **0.497** | 0.397 |
| | `drop_half` | 0.385 | **0.455** | 0.351 |
| | `add_noise` | 0.413 | **0.449** | 0.354 |
| | `rotate` | 0.446 | **0.483** | 0.407 |

**Win counts (baseline):** Gradient boosting beats the MLP on **4 of 5** OpenML datasets at baseline (`cpu_act`, `house_16H`, `pol`, `wine_quality`; MLP wins only on `elevators`). Including `cars.csv`, gradient boosting beats the MLP on **5 of 6** datasets at baseline.

**`pol` preprocessing check:** Rerunning the base MLP on `pol` (`--n_iter 20 --seeds 3 --max_rows 6000`) with `StandardScaler` instead of `QuantileTransformer` raised test $R^2$ from `0.910 ± 0.009` to **`0.992 ± 0.004`** (`0.988`, `0.995`, `0.993`), outperforming both `gbt` (`0.979`) and `rf` (`0.975`).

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
  - **Trees beat MLPs on `base`:** Gradient boosting beats the MLP on **4 of 5** OpenML datasets at baseline (`0.770 ± 0.007` vs. `0.736 ± 0.011`), and trees also lead on `cars.csv` (`0.954` vs. `0.947`).
  - **`add_noise` hurts MLP much more than trees:** Appending 50% noise features drops `mlp` by `-0.046` on OpenML (`0.736 -> 0.690`; e.g., `pol` drops `0.910 -> 0.848` and `house_16H` drops `0.498 -> 0.405`), while `gbt` drops only `-0.013` (`0.770 -> 0.757`). On `cars.csv`, `mlp` drops `-0.014` (`0.947 -> 0.933`) vs. `-0.007` for `gbt`.
  - **`rotate` hurts trees much more than MLP:** Rotating the standardized feature space causes `gbt` to drop `-0.052` (`0.770 -> 0.718`) and `rf` to drop `-0.067` (`0.760 -> 0.693`) on OpenML, while `mlp` is roughly unaffected, except on `pol` (`0.910 -> 0.988`, where `QuantileTransformer` hurt unrotated `pol`). On `cars.csv`, `mlp` closes the gap (`0.952 ± 0.002` vs. `0.950 ± 0.001` `gbt` and `0.945 ± 0.005` `rf`).
- **What differed / nuances:**
  - **`drop_half` narrowed the gap because the trees got worse:** Keeping only the top 50% RF-important features slightly improved `mlp` on `cpu_act` (`0.965 -> 0.975`) and `pol` (`0.910 -> 0.914`), but lowered `mlp` overall (`0.736 -> 0.720`, `-0.016`); the `gbt`–`mlp` gap narrowed (`0.034 -> 0.024`) only because the trees got worse (`gbt` dropped `0.770 -> 0.744`, `-0.026`).
  - **`elevators` favored `mlp` in `base`:** `mlp` beat `gbt` and `rf` on `elevators` even without rotation (`0.910` vs. `0.873` and `0.788`), likely due to smooth continuous control variables.
  - **`wine_quality` showed little rotation penalty:** On `wine_quality`, `rf` (`0.497 -> 0.483`) and `gbt` (`0.457 -> 0.446`) barely degraded under rotation and still outperformed `mlp` (`0.407`).

## Limitations

- Small benchmark scope and budget: **5 OpenML datasets (+1 car dataset), 3 seeds, `sklearn` `MLPRegressor`**, `n_iter=20`, and `max_rows=6000` (with single 60/20/20 splits rather than k-fold CV).
- `scikit-learn`'s `MLPRegressor` lacks modern tabular deep learning inductive biases (e.g., ResNet skip connections, periodic/piecewise-linear embeddings, FT-Transformer attention, AdamW/cosine scheduling), and `QuantileTransformer` strongly distorted `pol` (`0.910` vs. `0.992` with `StandardScaler`).
