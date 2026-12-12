# Tabular Trees vs. Neural Networks

Small-scale reproduction of Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022), *"Why do tree-based models still outperform deep learning on typical tabular data?"* ([arXiv:2207.08815](https://arxiv.org/abs/2207.08815)).

## Goal

Test the paper's core empirical findings on medium-sized tabular regression tasks:
1. **Baseline performance:** Tree-based ensembles outperform standard neural networks (MLPs) across typical tabular datasets.
2. **Uninformative features (`drop_half`, `add_noise`):** Noise features hurt MLPs more than trees, while removing low-importance features narrows the gap.
3. **Rotational invariance (`rotate`):** Randomly rotating the standardized feature space hurts axis-aligned tree splits much more than MLPs.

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
  - `rf`: `RandomForestRegressor` (108-config search grid)
  - `gbt`: `HistGradientBoostingRegressor` (324-config search grid)
  - `mlp`: `QuantileTransformer` or `StandardScaler` (`"prep": ["quantile", "standard"]`) + `MLPRegressor` (early stopping, `max_iter=200`; 192-config search grid). Including `"prep"` expands the MLP's search space compared to its fixed-quantile baseline (adding a preprocessing choice that trees do not need).
  - All models wrap target scaling with `TransformedTargetRegressor(..., transformer=StandardScaler())`.
- **Full 4-experiment runs (`results_all.csv`, `results_cars.csv`):** `--n_iter 20 --seeds 3 --max_rows 6000` across `base`, `drop_half`, `add_noise`, and `rotate`.
- **Ablation (`results_all_quantile.csv`, `results_cars_quantile.csv`):** Original runs where the MLP used a fixed `QuantileTransformer`.

### Commands
```bash
# Cars (with log_target)
python tabular_benchmark.py --datasets csv:data/cars.csv:price --experiments base drop_half add_noise rotate --n_iter 20 --seeds 3 --max_rows 6000 --log_target --out results_cars.csv

# OpenML (without log_target)
python tabular_benchmark.py --datasets cpu_act elevators house_16H pol wine_quality --experiments base drop_half add_noise rotate --n_iter 20 --seeds 3 --max_rows 6000 --out results_all.csv
```

## Differences from the Paper

- **Setup differences:** Uses `scikit-learn`'s `MLPRegressor` (searching over `QuantileTransformer` vs. `StandardScaler`) and `HistGradientBoostingRegressor` instead of PyTorch MLP/ResNet/FT-Transformer and XGBoost; evaluates 5 OpenML datasets (+1 Kaggle car dataset) instead of 45, with a smaller random-search budget (`n_iter=20` vs. hundreds), 3 seeds, and `--max_rows 6000` (so with a 60% training split, models train on ~3,600 rows vs. the ~10K training regime the paper studies).
- **Feature types:** `cars.csv` includes one-hot encoded categorical columns (`model`, `transmission`, `fuelType`), whereas the OpenML subset uses numeric columns only.

## Results

### OpenML 5-Dataset Summary (`results_all.csv`, `n_iter=20`, `seeds=3`, `max_rows=6000`)

Mean ± std of test $R^2$ across 3 seeds:

| experiment | `gbt` | `rf` | `mlp` |
| --- | ---: | ---: | ---: |
| `base` | **0.770 ± 0.007** | 0.760 ± 0.003 | 0.758 ± 0.008 |
| `drop_half` | **0.744 ± 0.003** | 0.743 ± 0.005 | 0.742 ± 0.014 |
| `add_noise` | **0.757 ± 0.008** | 0.738 ± 0.001 | 0.722 ± 0.014 |
| `rotate` | 0.718 ± 0.004 | 0.693 ± 0.006 | **0.757 ± 0.012** |

![OpenML Learning Curves](curves_all.png)

### Per-Dataset Results (`results_all.csv`, mean test $R^2$ across 3 seeds)

| dataset | exp | `gbt` | `rf` | `mlp` |
| --- | --- | ---: | ---: | ---: |
| `cpu_act` | `base` | **0.985** | 0.980 | 0.979 |
| | `drop_half` | **0.982** | 0.978 | 0.978 |
| | `add_noise` | **0.984** | 0.979 | 0.976 |
| | `rotate` | 0.938 | 0.927 | **0.979** |
| `elevators` | `base` | 0.873 | 0.788 | **0.910** |
| | `drop_half` | 0.855 | 0.793 | **0.892** |
| | `add_noise` | 0.861 | 0.760 | **0.901** |
| | `rotate` | 0.824 | 0.709 | **0.912** |
| `house_16H` | `base` | 0.554 | **0.559** | 0.514 |
| | `drop_half` | **0.519** | 0.511 | 0.495 |
| | `add_noise` | **0.551** | 0.539 | 0.411 |
| | `rotate` | 0.435 | 0.420 | **0.502** |
| `pol` | `base` | 0.979 | 0.975 | **0.992** |
| | `drop_half` | 0.978 | 0.975 | **0.990** |
| | `add_noise` | 0.974 | 0.964 | **0.978** |
| | `rotate` | 0.945 | 0.924 | **0.992** |
| `wine_quality` | `base` | 0.457 | **0.497** | 0.394 |
| | `drop_half` | 0.385 | **0.455** | 0.353 |
| | `add_noise` | 0.413 | **0.449** | 0.347 |
| | `rotate` | 0.446 | **0.483** | 0.401 |

**Baseline win counts:**
- On the 5 OpenML datasets at baseline, gradient boosting (`gbt`) beats `mlp` on **3 of 5** datasets (`cpu_act`, `house_16H`, `wine_quality`), while `mlp` wins on **2 of 5** (`elevators`, `pol`).
- Including `cars.csv` (`gbt` `0.954 ± 0.006`, `rf` `0.954 ± 0.004`, `mlp` `0.953 ± 0.003`), `gbt` and `mlp` are effectively **tied** on `cars.csv` (within `0.001`), giving **3 tree wins, 2 MLP wins, and 1 tie** across all 6 datasets.

### Used Cars (`results_cars.csv`: `csv:data/cars.csv:price`, `--log_target`, `n_iter=20`, `seeds=3`, `max_rows=6000`)

| experiment | `gbt` | `rf` | `mlp` |
| --- | ---: | ---: | ---: |
| `base` | **0.954 ± 0.006** | **0.954 ± 0.004** | 0.953 ± 0.003 |
| `drop_half` | **0.953 ± 0.005** | 0.952 ± 0.004 | 0.951 ± 0.003 |
| `add_noise` | **0.947 ± 0.004** | 0.935 ± 0.004 | 0.933 ± 0.002 |
| `rotate` | 0.950 ± 0.001 | 0.945 ± 0.005 | **0.954 ± 0.002** |

![Cars Learning Curves](curves_cars.png)

### Ablation: MLP with a Fixed Quantile Transform (`results_all_quantile.csv`, `results_cars_quantile.csv`)

In the initial run where the MLP always used `QuantileTransformer(output_distribution="normal")` (trees unchanged), `mlp` scored substantially lower and had higher seed variance:

| dataset group | experiment | `mlp` (fixed quantile) | `mlp` (searched `quantile`/`standard`) | `gbt` (unchanged) |
| --- | --- | ---: | ---: | ---: |
| OpenML (5) | `base` | 0.736 ± 0.011 | **0.758 ± 0.008** | 0.770 ± 0.007 |
| OpenML (5) | `drop_half` | 0.720 ± 0.023 | **0.742 ± 0.014** | 0.744 ± 0.003 |
| OpenML (5) | `add_noise` | 0.690 ± 0.018 | **0.722 ± 0.014** | 0.757 ± 0.008 |
| OpenML (5) | `rotate` | 0.748 ± 0.015 | **0.757 ± 0.012** | 0.718 ± 0.004 |
| Cars | `base` | 0.947 ± 0.005 | **0.953 ± 0.003** | 0.954 ± 0.006 |
| Cars | `drop_half` | 0.940 ± 0.008 | **0.951 ± 0.003** | 0.953 ± 0.005 |
| Cars | `add_noise` | **0.933 ± 0.004** | **0.933 ± 0.002** | 0.947 ± 0.004 |
| Cars | `rotate` | 0.952 ± 0.002 | **0.954 ± 0.002** | 0.950 ± 0.001 |

Fixing `QuantileTransformer` artificially penalized the MLP on `pol` (`0.910 -> 0.992` when `StandardScaler` was allowed), `cpu_act` (`0.965 -> 0.979`), and `cars.csv` (`0.947 -> 0.953`), and caused the apparent `rotate` jump on `pol` (`0.910 -> 0.988`) because `rotate` standardized features before the quantile step. With preprocessing included in the search, `mlp` on `pol` is `0.992` both at baseline and under rotation.

## Headline Conclusions (What Matched vs. What Differed)

- **Baseline: no clear winner on average; it depends on the dataset:** On OpenML `base`, `gbt` (`0.770 ± 0.007`) and `mlp` (`0.758 ± 0.008`) overlap within seed standard deviations (`rf` is `0.760 ± 0.003`). Gradient boosting wins on **3 of 5** OpenML datasets (`cpu_act`, `house_16H`, `wine_quality`), the MLP wins on **2 of 5** (`elevators`, `pol`), and the car data (`cars.csv`) is a tie (`0.954 ± 0.006` `gbt`, `0.954 ± 0.004` `rf`, `0.953 ± 0.003` `mlp`).
- **Why this differs from Grinsztajn et al. (2022):** With `--max_rows 6000` and a 60% training split, our models train on ~3,600 rows—fewer than the roughly 10K regime the paper studies—across only 5 OpenML datasets (+1 car dataset) and `n_iter=20`. We also use `scikit-learn`'s `MLPRegressor` with `quantile`/`standard` search instead of PyTorch tabular architectures with a larger budget; as an untested hypothesis, our 5-dataset sample may also favor smoother or lower-noise numeric tasks where a well-scaled MLP competes closely.
- **`add_noise` hurts the MLP more on average, but with caveats:** On OpenML, `mlp` drops `-0.036` (`0.758 -> 0.722`) vs. `-0.013` for `gbt` (`0.770 -> 0.757`) and `-0.022` for `rf` (`0.760 -> 0.738`), **mostly driven by `house_16H`** (where `mlp` drops from `0.514` to `0.411`, accounting for about 60% of the MLP's average drop; on `elevators`, `mlp` loses less than `gbt`, `-0.009` vs. `-0.012`). On `cars.csv`, noise hurts Random Forest (`-0.019`, `0.954 -> 0.935`) about as much as the MLP (`-0.020`, `0.953 -> 0.933`); only gradient boosting (`-0.007`, `0.954 -> 0.947`) is clearly more robust there.
- **`rotate` hurts trees while leaving the MLP roughly unaffected (matches the paper):** Under random orthogonal rotation, `mlp` is roughly unaffected on OpenML (`0.758 -> 0.757`): `house_16H` drops by `0.012` (`0.514 -> 0.502`), and the other four datasets move by `0.007` or less (`cpu_act` `0.000`, `elevators` `+0.002`, `pol` `0.000`, `wine_quality` `+0.007`), and `cars.csv` moves `+0.001` (`0.953 -> 0.954`). Meanwhile, `gbt` drops `-0.052` (`0.770 -> 0.718`) and `rf` drops `-0.067` (`0.760 -> 0.693`) on OpenML, flipping the overall ranking cleanly in favor of `mlp`.
- **`drop_half` ties all models by hurting trees more than it helps `mlp`:** Dropping the lower-importance half of features leaves `gbt` (`0.744`), `rf` (`0.743`), and `mlp` (`0.742`) virtually tied on OpenML—not because `mlp` improved (`0.758 -> 0.742`, `-0.016`), but because trees dropped slightly more (`gbt` `-0.026`, `rf` `-0.017`).

## Limitations

- Small benchmark scope and budget: **5 OpenML datasets (+1 car dataset), 3 seeds, `sklearn` `MLPRegressor`**, `n_iter=20`, and `max_rows=6000` (~3,600 training rows with single 60/20/20 splits rather than k-fold CV).
- Adding `"prep"` expands the MLP's search grid to `192` configurations (vs. `108` for `rf` and `324` for `gbt`) while still drawing `n_iter=20` samples per model.
- `scikit-learn`'s `MLPRegressor` lacks modern tabular deep learning inductive biases (ResNet skip connections, periodic/piecewise-linear embeddings, FT-Transformer attention, AdamW/cosine scheduling), and `HistGradientBoostingRegressor` substitutes for XGBoost.
