"""Task C (Milestone 2): four clustering algorithms, baseline vs optimised.

Algorithms: K-Means, Agglomerative (hierarchical), DBSCAN, Gaussian Mixture.
Features and preprocessing come from src/clustering.py (Milestone 1, no outcome columns).

Rules that make the comparison fair and unsupervised:
* Every algorithm is scored on the SAME fixed random sample of `clustering.eval_sample` rows
  (Silhouette, Davies-Bouldin). K-Means and GMM are fitted on all rows; Agglomerative and
  DBSCAN are fitted on that sample (full agglomerative on 79k rows needs O(n^2) memory).
* Baseline = library defaults. Optimised = grid search scored with internal criteria only.
* A configuration is rejected if any cluster holds < `min_cluster_share` of the points
  (or, for DBSCAN, if noise > `max_noise_share`) - such "clusters" are outliers, not segments.
* Among the valid configurations of an algorithm (all k and all other parameter values), the
  winner has the best average of its Silhouette rank and its Davies-Bouldin rank (pick_best).
  Milestone 1 used the first local Silhouette peak; on the full grid of Milestone 2 that rule
  proved unstable (Silhouette is flat and changes with the K-Means init), so both criteria
  are combined instead.
* IsCanceled is attached only afterwards to describe the clusters (post hoc), never to fit or
  choose anything.
"""
import json
import os
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn import config_context
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline

from src import clustering as clu
from src.config import get_config, path
from src.data import clean_data, load_data

ALGORITHMS = ["kmeans", "agglomerative", "dbscan", "gmm"]
NAMES = {"kmeans": "K-Means", "agglomerative": "Agglomerative (hierarchical)",
         "dbscan": "DBSCAN", "gmm": "Gaussian Mixture"}


# ---------------------------------------------------------------- data + metrics
def prepare():
    cfg = get_config()
    df = clu.add_cluster_features(clean_data(load_data(cfg["data_path"]), verbose=False))
    prep = clu.build_preprocessor().fit(df)
    X = prep.transform(df)
    n = cfg["clustering"]["eval_sample"]
    idx = np.random.RandomState(cfg["seed"]).choice(len(X), size=min(n, len(X)), replace=False)
    return df, prep, X, np.sort(idx)


def score(Xs, labels):
    """Internal criteria on the evaluation sample. Noise (-1) is left out of the metrics."""
    cfg = get_config()["clustering"]
    labels = np.asarray(labels)
    noise = float(np.mean(labels == -1))
    keep = labels != -1
    clusters, counts = np.unique(labels[keep], return_counts=True)
    out = {"n_clusters": len(clusters), "noise_share": round(noise, 4),
           "min_cluster_share": round(float(counts.min() / len(labels)), 4) if len(counts) else 0,
           "silhouette": np.nan, "davies_bouldin": np.nan}
    if len(clusters) >= 2:
        with config_context(working_memory=256):
            out["silhouette"] = float(silhouette_score(Xs[keep], labels[keep]))
        out["davies_bouldin"] = float(davies_bouldin_score(Xs[keep], labels[keep]))
    out["valid"] = bool(len(clusters) >= 2
                        and out["min_cluster_share"] >= cfg["min_cluster_share"]
                        and noise <= cfg["max_noise_share"])
    return out


def pick_best(grid):
    """Best valid configuration by the average of its Silhouette rank and Davies-Bouldin rank.

    Silhouette alone is almost flat (0.13-0.19) and noisy across k on these data, and it
    rewards splitting off one small, far-away group. Davies-Bouldin looks at a different
    aspect (cluster spread vs separation), so a configuration has to do well on both.
    """
    valid = grid[grid["valid"]].copy()
    if valid.empty:
        valid = grid.copy()
    valid["rank_silhouette"] = valid["silhouette"].rank(ascending=False)
    valid["rank_davies_bouldin"] = valid["davies_bouldin"].rank(ascending=True)
    valid["rank_score"] = (valid["rank_silhouette"] + valid["rank_davies_bouldin"]) / 2
    grid["rank_score"] = valid["rank_score"]
    return valid.sort_values(["rank_score", "silhouette"], ascending=[True, False]).iloc[0]


# ---------------------------------------------------------------- algorithms
def run_kmeans(X, idx, seed, ks):
    base = KMeans(random_state=seed).fit(X)                       # defaults: k=8
    baseline = {"params": {"n_clusters": 8, "init": "k-means++", "n_init": "auto"},
                **score(X[idx], base.labels_[idx])}
    rows = []
    for init in ["k-means++", "random"]:
        for k in ks:
            km = KMeans(n_clusters=k, init=init, n_init=10, random_state=seed).fit(X)
            rows.append({"init": init, "k": k, "inertia": km.inertia_,
                         **score(X[idx], km.labels_[idx])})
    grid = pd.DataFrame(rows)
    best = pick_best(grid)
    model = KMeans(n_clusters=int(best["k"]), init=best["init"], n_init=10,
                   random_state=seed).fit(X)
    tuned = {"params": {"n_clusters": int(best["k"]), "init": best["init"], "n_init": 10},
             **score(X[idx], model.labels_[idx])}
    return baseline, tuned, grid, model.labels_, model


def run_agglomerative(X, idx, seed, ks):
    Xs = X[idx]
    Z_ward = linkage(Xs, method="ward")
    base_labels = fcluster(Z_ward, t=2, criterion="maxclust") - 1    # sklearn defaults: k=2, ward
    baseline = {"params": {"n_clusters": 2, "linkage": "ward"}, **score(Xs, base_labels)}
    rows, trees = [], {}
    for method in ["ward", "complete", "average", "single"]:
        Z = Z_ward if method == "ward" else linkage(Xs, method=method)
        trees[method] = Z
        for k in ks:
            lab = fcluster(Z, t=k, criterion="maxclust") - 1
            rows.append({"linkage": method, "k": k, **score(Xs, lab)})
    grid = pd.DataFrame(rows)
    best = pick_best(grid)
    Z = trees[best["linkage"]]
    labels = fcluster(Z, t=int(best["k"]), criterion="maxclust") - 1
    tuned = {"params": {"n_clusters": int(best["k"]), "linkage": best["linkage"]},
             **score(Xs, labels)}
    return baseline, tuned, grid, labels, Z


def run_dbscan(X, idx, seed):
    Xs = X[idx]
    base = DBSCAN().fit(Xs)                                         # defaults: eps=0.5, ms=5
    baseline = {"params": {"eps": 0.5, "min_samples": 5}, **score(Xs, base.labels_)}
    # eps candidates from the k-distance curve (quantiles of the distance to the k-th neighbour)
    rows, kdist = [], {}
    for ms in [5, 10, 20, 40]:
        d = NearestNeighbors(n_neighbors=ms).fit(Xs).kneighbors(Xs)[0][:, -1]
        kdist[ms] = np.sort(d)
        for q in [0.80, 0.85, 0.90, 0.95, 0.97, 0.99]:
            eps = float(np.quantile(d, q))
            lab = DBSCAN(eps=eps, min_samples=ms).fit(Xs).labels_
            rows.append({"min_samples": ms, "eps_quantile": q, "eps": round(eps, 4),
                         **score(Xs, lab)})
    grid = pd.DataFrame(rows)
    best = pick_best(grid)
    labels = DBSCAN(eps=float(best["eps"]), min_samples=int(best["min_samples"])).fit(Xs).labels_
    tuned = {"params": {"eps": float(best["eps"]), "min_samples": int(best["min_samples"])},
             **score(Xs, labels)}
    return baseline, tuned, grid, labels, kdist


def run_gmm(X, idx, seed, ks):
    base = GaussianMixture(n_components=8, random_state=seed).fit(X)
    baseline = {"params": {"n_components": 8, "covariance_type": "full"},
                **score(X[idx], base.predict(X[idx]))}
    rows = []
    for cov in ["full", "diag", "tied", "spherical"]:
        for k in ks:
            g = GaussianMixture(n_components=k, covariance_type=cov, random_state=seed,
                                reg_covar=1e-4).fit(X)
            rows.append({"covariance_type": cov, "k": k, "bic": g.bic(X),
                         **score(X[idx], g.predict(X[idx]))})
    grid = pd.DataFrame(rows)
    best = pick_best(grid)
    g = GaussianMixture(n_components=int(best["k"]), covariance_type=best["covariance_type"],
                        random_state=seed, reg_covar=1e-4).fit(X)
    labels = g.predict(X)
    tuned = {"params": {"n_components": int(best["k"]),
                        "covariance_type": best["covariance_type"], "reg_covar": 1e-4},
             **score(X[idx], labels[idx])}
    return baseline, tuned, grid, labels, g


# ---------------------------------------------------------------- main entry
def run(algorithms=None, verbose=True):
    cfg = get_config()
    seed = cfg["seed"]
    lo, hi = cfg["clustering"]["k_range"]
    ks = list(range(lo, hi + 1))
    algorithms = algorithms or ALGORITHMS
    df, prep, X, idx = prepare()
    if verbose:
        print(f"Clustering matrix: {X.shape}; evaluation sample: {len(idx):,} rows")

    rows, sample_labels, full_labels = [], {}, {}
    for algo in algorithms:
        start = time.perf_counter()
        if verbose:
            print(f"{NAMES[algo]} ...", flush=True)
        if algo == "kmeans":
            b, t, grid, labels, model = run_kmeans(X, idx, seed, ks)
            full_labels[algo], sample_labels[algo] = labels, labels[idx]
            joblib.dump(Pipeline([("prep", prep), ("model", model)]),
                        os.path.join(path("artifacts"), "clustering_kmeans.joblib"))
        elif algo == "agglomerative":
            b, t, grid, labels, Z = run_agglomerative(X, idx, seed, ks)
            sample_labels[algo] = labels
            _plot_dendrogram(Z, t["params"])
        elif algo == "dbscan":
            b, t, grid, labels, kdist = run_dbscan(X, idx, seed)
            sample_labels[algo] = labels
            _plot_kdistance(kdist)
        else:
            b, t, grid, labels, model = run_gmm(X, idx, seed, ks)
            full_labels[algo], sample_labels[algo] = labels, labels[idx]
        elapsed = time.perf_counter() - start
        grid.round(4).to_csv(os.path.join(path("tables"), f"cluster_grid_{algo}.csv"),
                             index=False)
        for config, r in [("baseline", b), ("optimized", t)]:
            rows.append({"Algorithm": NAMES[algo], "Config": config,
                         "Params": json.dumps(r["params"]),
                         **{k: r[k] for k in ["n_clusters", "silhouette", "davies_bouldin",
                                              "min_cluster_share", "noise_share", "valid"]},
                         "Fitted on": "all rows" if algo in ("kmeans", "gmm")
                         else f"{len(idx):,}-row sample",
                         "Time_s": round(elapsed, 1) if config == "optimized" else None})
        if verbose:
            print(f"  baseline : {b['params']}  sil={b['silhouette']:.3f} "
                  f"DB={b['davies_bouldin']:.3f} valid={b['valid']}")
            print(f"  optimized: {t['params']}  sil={t['silhouette']:.3f} "
                  f"DB={t['davies_bouldin']:.3f} k={t['n_clusters']} ({elapsed:.0f}s)")

    table = pd.DataFrame(rows).round(4)
    table.to_csv(os.path.join(path("tables"), "clustering_comparison.csv"), index=False)

    # agreement between algorithms on the shared sample (no labels involved)
    algos = list(sample_labels)
    ari = pd.DataFrame([[adjusted_rand_score(sample_labels[a], sample_labels[b]) for b in algos]
                        for a in algos], index=[NAMES[a] for a in algos],
                       columns=[NAMES[a] for a in algos]).round(3)
    ari.to_csv(os.path.join(path("tables"), "clustering_agreement_ari.csv"))

    # profiles: post-hoc description of the optimised clusters
    sample_df = df.iloc[idx].reset_index(drop=True)
    for algo in algos:
        d, lab = (df, full_labels[algo]) if algo in full_labels else (sample_df, sample_labels[algo])
        prof = clu.profile_clusters(d, lab)
        prof.to_csv(os.path.join(path("tables"), f"cluster_profiles_{algo}.csv"))
    _plot_pca_grid(X[idx], sample_labels, seed)
    if verbose:
        print("\n" + table.drop(columns=["Params"]).to_string(index=False))
        print("\nAgreement between algorithms (Adjusted Rand Index on the sample):")
        print(ari.to_string())
        if "kmeans" in full_labels:
            print("\nK-Means (optimized) cluster profiles:")
            print(pd.read_csv(os.path.join(path("tables"), "cluster_profiles_kmeans.csv"))
                  .to_string(index=False))
        print("Saved outputs/tables/clustering_*.csv, cluster_*.csv and figures")
    return table


# ---------------------------------------------------------------- figures
def _plot_pca_grid(Xs, sample_labels, seed):
    Z = PCA(n_components=2, random_state=seed).fit_transform(Xs)
    n = len(sample_labels)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False)
    for ax, (algo, lab) in zip(axes[0], sample_labels.items()):
        noise = lab == -1
        ax.scatter(Z[~noise, 0], Z[~noise, 1], c=lab[~noise], cmap="tab10", s=4, alpha=0.6)
        if noise.any():
            ax.scatter(Z[noise, 0], Z[noise, 1], c="lightgrey", s=4, alpha=0.6, label="noise")
            ax.legend(loc="best", fontsize=8)
        ax.set_title(f"{NAMES[algo]} (optimized, k={len(set(lab) - {-1})})", fontsize=10)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle("Optimized clusters in PCA 2-D space (shared evaluation sample)")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "clustering_pca_2d_all.png"), dpi=110)
    plt.close(fig)


def _plot_dendrogram(Z, params):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, no_labels=False, leaf_font_size=7)
    k = params["n_clusters"]
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    ax.axhline(cut, color="red", ls="--", lw=1, label=f"cut for k = {k}")
    ax.set_title(f"Dendrogram ({params['linkage']} linkage, 10,000-row sample, last 30 merges)")
    ax.set_ylabel("merge distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "agglomerative_dendrogram.png"), dpi=120)
    plt.close(fig)


def _plot_kdistance(kdist):
    fig, ax = plt.subplots(figsize=(7, 4))
    for ms, d in kdist.items():
        ax.plot(d, label=f"min_samples = {ms}")
    ax.set_xlabel("points sorted by distance")
    ax.set_ylabel("distance to k-th nearest neighbour")
    ax.set_title("DBSCAN k-distance curves (eps candidates)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "dbscan_k_distance.png"), dpi=120)
    plt.close(fig)
