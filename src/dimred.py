"""PCA and LDA experiments (Section 9 of the specification).

* PCA is fitted on the preprocessed (imputed, scaled, one-hot) training features. The number
  of components is the smallest k that keeps config `pca.variance_to_keep` (95%) of the variance.
* PCA / LDA are pipeline steps placed after preprocessing, so inside every CV fold they are
  fitted on the training part of that fold only (no leakage from validation rows).
* Comparisons use the same 5-fold TimeSeriesSplit as everything else. The test set is not used.
"""
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_validate

from src.config import get_config, path
from src.tasks import TASKS, clean_scores, cv_for, load_split
from src.tuning import load_tuned

# Models compared with and without PCA.
PCA_MODELS = {
    "regression": ["ridge", "xgboost"],
    "classification": ["logistic_regression", "random_forest"],
}
# Classifiers compared on original vs PCA vs LDA features.
LDA_MODELS = ["logistic_regression", "naive_bayes"]


def explained_variance(task):
    """Fit PCA on the preprocessed training matrix; return cumulative variance and chosen k."""
    t = TASKS[task]
    train, _ = load_split()
    X, _ = t["get_X_y"](train)
    prep = t["make_pipeline"](None).named_steps["prep"]
    Z = prep.fit_transform(X)
    pca = PCA(random_state=get_config()["seed"]).fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cum, get_config()["pca"]["variance_to_keep"]) + 1)
    return pca.explained_variance_ratio_, cum, k, Z.shape[1]


def _model(task, key):
    """Tuned configuration when available (fairer comparison), else defaults."""
    t = TASKS[task]
    m = t["models"]()[key]
    tuned = load_tuned(task, key)
    if tuned is not None:
        m.set_params(**tuned["best_params"])
    return m, ("tuned" if tuned else "baseline")


def _cv(task, pipe, X, y):
    t = TASKS[task]
    start = time.perf_counter()
    res = cross_validate(pipe, X, y, cv=cv_for(len(X)), scoring=t["scoring"])
    scores = clean_scores({m: res[f"test_{m}"].mean() for m in t["scoring"]})
    scores["cv_time_s"] = time.perf_counter() - start
    return scores


def run(verbose=True):
    seed = get_config()["seed"]
    train, _ = load_split()
    var_rows, rows = [], []
    curves = {}

    for task in ["regression", "classification"]:
        t = TASKS[task]
        ratio, cum, k, n_in = explained_variance(task)
        curves[task] = (cum, k)
        var_rows.append({"task": task, "n_input_features": n_in, "n_components_95": k,
                         "variance_kept": round(float(cum[k - 1]), 4),
                         "PC1": round(float(ratio[0]), 4), "PC2": round(float(ratio[1]), 4)})
        if verbose:
            print(f"[{task}] {n_in} preprocessed features -> {k} principal components keep "
                  f"{cum[k - 1]:.1%} of the variance")
        X, y = t["get_X_y"](train)

        for key in PCA_MODELS[task]:
            for rep, reducer in [("Original", None),
                                 (f"PCA ({k} comps)", PCA(n_components=k, random_state=seed))]:
                model, config = _model(task, key)
                if verbose:
                    print(f"  {t['names'][key]:<22} {rep} ...", flush=True)
                s = _cv(task, t["make_pipeline"](model, reducer), X, y)
                rows.append({"Task": task, "Model": t["names"][key], "Config": config,
                             "Features": rep, **s})

        if task == "classification":
            for key in LDA_MODELS:
                model, config = _model(task, key)
                if verbose:
                    print(f"  {t['names'][key]:<22} LDA (1 comp) ...", flush=True)
                s = _cv(task, t["make_pipeline"](model, LinearDiscriminantAnalysis(n_components=1)),
                        X, y)
                rows.append({"Task": task, "Model": t["names"][key], "Config": config,
                             "Features": "LDA (1 comp)", **s})
                # original/PCA rows for naive Bayes (logistic regression already done above)
                if key not in PCA_MODELS[task]:
                    for rep, reducer in [("Original", None),
                                         (f"PCA ({k} comps)",
                                          PCA(n_components=k, random_state=seed))]:
                        model, config = _model(task, key)
                        if verbose:
                            print(f"  {t['names'][key]:<22} {rep} ...", flush=True)
                        s = _cv(task, t["make_pipeline"](model, reducer), X, y)
                        rows.append({"Task": task, "Model": t["names"][key], "Config": config,
                                     "Features": rep, **s})

    var_table = pd.DataFrame(var_rows)
    table = pd.DataFrame(rows).round(4)
    var_table.to_csv(os.path.join(path("tables"), "pca_explained_variance.csv"), index=False)
    table.to_csv(os.path.join(path("tables"), "pca_lda_comparison.csv"), index=False)
    _plot_variance(curves)
    _plot_lda(train)
    if verbose:
        print("\n" + var_table.to_string(index=False))
        print("\n" + table.to_string(index=False))
        print("Saved outputs/tables/pca_*.csv, pca_lda_comparison.csv and figures")
    return var_table, table


def _plot_variance(curves):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    target = get_config()["pca"]["variance_to_keep"]
    for ax, (task, (cum, k)) in zip(axes, curves.items()):
        ax.plot(np.arange(1, len(cum) + 1), cum, marker=".", ms=3)
        ax.axhline(target, color="grey", ls="--", lw=1)
        ax.axvline(k, color="red", ls="--", lw=1)
        ax.text(k + 1, 0.5, f"k = {k}\n({cum[k - 1]:.1%})", color="red")
        ax.set_xlabel("number of principal components")
        ax.set_ylabel("cumulative explained variance")
        ax.set_title(f"PCA on {task} features (training period)")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "pca_explained_variance.png"), dpi=120)
    plt.close(fig)


def _plot_lda(train):
    """Distribution of the single LDA component per class (fitted on the training period)."""
    t = TASKS["classification"]
    X, y = t["get_X_y"](train)
    pipe = t["make_pipeline"](None)
    Z = pipe.named_steps["prep"].fit_transform(X)
    z = LinearDiscriminantAnalysis(n_components=1).fit_transform(Z, y).ravel()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for label, name in [(0, "Not canceled"), (1, "Canceled")]:
        ax.hist(z[y.to_numpy() == label], bins=80, alpha=0.55, density=True, label=name)
    ax.set_xlabel("LDA component 1")
    ax.set_title("IsCanceled: LDA projection of the training period")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "lda_projection.png"), dpi=120)
    plt.close(fig)
