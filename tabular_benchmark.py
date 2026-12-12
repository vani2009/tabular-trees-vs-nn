"""Small-scale reproduction of Grinsztajn, Oyallon & Varoquaux (NeurIPS 2022),
"Why do tree-based models still outperform deep learning on typical tabular data?"

What this script does
  * Compares Random Forest, gradient boosting (HistGradientBoosting) and an MLP
    on regression datasets, using random hyperparameter search.
  * Reports test R^2 of the best-validation configuration as the search budget
    grows (the paper's "performance vs. number of random-search iterations").
  * Repeats the benchmark under three data transformations the paper uses to
    explain the gap: removing uninformative features, adding noise features,
    and randomly rotating the feature space.

Deviations from the paper (state these honestly in your README)
  * Far fewer datasets, smaller search budgets, fewer seeds.
  * scikit-learn MLPRegressor instead of the paper's PyTorch MLP/ResNet/FT-Transformer.
  * HistGradientBoosting instead of XGBoost.

Usage examples
  python tabular_benchmark.py --datasets synthetic --n_iter 5 --seeds 1
  python tabular_benchmark.py --datasets synthetic csv:data/vw.csv:price houses --n_iter 20 --seeds 3
Dataset specs: "synthetic", "csv:<path>:<target column>", or an OpenML dataset name.
Check the paper's appendix / the authors' code for the exact datasets of their benchmark.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.datasets import fetch_openml, make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore")

SPACES = {
    "rf": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 5],
        "max_features": [1.0, 0.5, "sqrt"],
    },
    "gbt": {
        "learning_rate": [0.03, 0.05, 0.1, 0.2],
        "max_iter": [100, 200, 400],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [10, 20, 40],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    "mlp": {
        "hidden_layer_sizes": [(64,), (128,), (128, 128), (256, 128)],
        "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
        "learning_rate_init": [1e-3, 3e-3, 1e-2],
        "batch_size": [128, 256],
        "prep": ["quantile", "standard"],
    },
}
MODELS = list(SPACES)
EXPERIMENTS = ["base", "drop_half", "add_noise", "rotate"]


def load_data(spec, max_rows, seed, log_target):
    rng = np.random.RandomState(seed)
    if spec == "synthetic":
        X, y = make_friedman1(n_samples=min(max_rows, 4000), n_features=20, noise=1.0, random_state=seed)
        X = pd.DataFrame(X)
    elif spec.startswith("csv:"):
        _, path, target = spec.split(":", 2)
        df = pd.read_csv(path).dropna()
        y = df[target]
        X = pd.get_dummies(df.drop(columns=[target]), drop_first=True)
    else:
        data = fetch_openml(name=spec, as_frame=True, parser="auto")
        X = data.data.select_dtypes(include="number")
        y = pd.to_numeric(data.target)
        keep = X.notna().all(axis=1) & y.notna()
        X, y = X[keep], y[keep]
    X = X.to_numpy(dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) > max_rows:
        idx = rng.choice(len(y), max_rows, replace=False)
        X, y = X[idx], y[idx]
    if log_target:
        y = np.log(y)
    return X, y


def apply_experiment(mode, Xtr, Xva, Xte, ytr, rng):
    d = Xtr.shape[1]
    if mode == "base":
        return Xtr, Xva, Xte
    if mode == "drop_half":  # keep the more important half of the features
        rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=0).fit(Xtr, ytr)
        keep = np.argsort(rf.feature_importances_)[::-1][: max(1, d // 2)]
        return Xtr[:, keep], Xva[:, keep], Xte[:, keep]
    if mode == "add_noise":  # append pure-noise columns (50% more features)
        k = max(1, d // 2)
        add = lambda X: np.hstack([X, rng.normal(size=(len(X), k))])
        return add(Xtr), add(Xva), add(Xte)
    if mode == "rotate":  # random orthogonal rotation of the standardized features
        scaler = StandardScaler().fit(Xtr)
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        f = lambda X: scaler.transform(X) @ Q
        return f(Xtr), f(Xva), f(Xte)
    raise ValueError(mode)


def make_model(name, params, n_train):
    if name == "rf":
        core = RandomForestRegressor(random_state=0, n_jobs=-1, **params)
    elif name == "gbt":
        core = HistGradientBoostingRegressor(random_state=0, **params)
    else:
        p = dict(params)
        prep = p.pop("prep")
        scaler = (
            QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n_train))
            if prep == "quantile"
            else StandardScaler()
        )
        core = make_pipeline(scaler, MLPRegressor(early_stopping=True, max_iter=200, random_state=0, **p))
    return TransformedTargetRegressor(regressor=core, transformer=StandardScaler())


def random_search(name, Xtr, ytr, Xva, yva, Xte, yte, n_iter, seed):
    """Return [(t, best validation R2 so far, test R2 of that config)] for t=1..n_iter."""
    best_val, best_test, out = -np.inf, np.nan, []
    n_iter = min(n_iter, int(np.prod([len(v) for v in SPACES[name].values()])))
    for t, params in enumerate(ParameterSampler(SPACES[name], n_iter, random_state=seed), 1):
        model = make_model(name, params, len(ytr)).fit(Xtr, ytr)
        val = r2_score(yva, model.predict(Xva))
        if val > best_val:
            best_val, best_test = val, r2_score(yte, model.predict(Xte))
        out.append((t, best_val, best_test))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["synthetic"])
    ap.add_argument("--n_iter", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--max_rows", type=int, default=6000)
    ap.add_argument("--experiments", nargs="+", default=EXPERIMENTS, choices=EXPERIMENTS)
    ap.add_argument("--log_target", action="store_true", help="log-transform the target (e.g. prices)")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    rows = []
    for spec in args.datasets:
        for seed in range(args.seeds):
            try:
                X, y = load_data(spec, args.max_rows, seed, args.log_target)
            except Exception as e:  # keep going if one dataset fails to download
                print(f"[skip] {spec}: {e}")
                break
            Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, random_state=seed)
            Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed)
            for exp in args.experiments:
                rng = np.random.RandomState(seed)
                A, B, C = apply_experiment(exp, Xtr, Xva, Xte, ytr, rng)
                for name in MODELS:
                    for t, val, test in random_search(name, A, ytr, B, yva, C, yte, args.n_iter, seed):
                        rows.append(dict(dataset=spec, seed=seed, experiment=exp, model=name,
                                         n_iter=t, valid_r2=val, test_r2=test))
                    print(f"{spec} seed={seed} {exp:9s} {name:4s} test R2={test:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    last = df[df.n_iter == df.groupby(["dataset", "seed", "experiment", "model"]).n_iter.transform("max")]
    print("\nMean test R2 at end of search (rows: experiment, columns: model)")
    print(last.pivot_table(index="experiment", columns="model", values="test_r2", aggfunc="mean").round(3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    exps = [e for e in EXPERIMENTS if e in df.experiment.unique()]
    fig, axes = plt.subplots(1, len(exps), figsize=(4.5 * len(exps), 3.5), squeeze=False)
    for ax, exp in zip(axes[0], exps):
        for name in MODELS:
            c = df[(df.experiment == exp) & (df.model == name)].groupby("n_iter").test_r2.mean()
            ax.plot(c.index, c.values, label=name)
        ax.set_title(exp)
        ax.set_xlabel("random-search iterations")
        ax.set_ylabel("test R2 (best by validation)")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig("curves.png", dpi=150)
    print("Saved", args.out, "and curves.png")


if __name__ == "__main__":
    main()
