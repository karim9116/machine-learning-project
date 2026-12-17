"""Hyperparameter optimisation with RandomizedSearchCV on the time-series CV of the training set.

The test set is never touched here. Results (search space, metric, every candidate,
best configuration) are written to outputs/tuning/ and outputs/tables/.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, cross_validate

from src.config import get_config, path
from src.tasks import TASKS, clean_scores, cv_for, load_split


def _space_size(space):
    """Number of combinations if every value is a list, else infinity."""
    if all(isinstance(v, list) for v in space.values()):
        return len(ParameterGrid(space))
    return np.inf


def _describe_space(space):
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = v
        else:  # scipy distribution
            out[k] = f"{v.dist.name}{tuple(round(a, 4) for a in v.args)}"
    return out


def _to_builtin(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def baseline_cv(task, model_key):
    """CV scores of the untuned (default) model. Same folds and metrics as tuning."""
    t = TASKS[task]
    train, _ = load_split()
    X, y = t["get_X_y"](train)
    pipe = t["make_pipeline"](t["models"]()[model_key])
    start = time.perf_counter()
    res = cross_validate(pipe, X, y, cv=cv_for(len(X)), scoring=t["scoring"], n_jobs=1)
    scores = clean_scores({m: res[f"test_{m}"].mean() for m in t["scoring"]})
    scores["cv_time_s"] = time.perf_counter() - start
    return scores


def tune(task, model_key, n_iter=None, verbose=True):
    """Randomized search for one model. Returns and saves the best configuration."""
    cfg = get_config()
    t = TASKS[task]
    seed = cfg["seed"]
    n_iter = n_iter or cfg["tuning"]["n_iter"]
    space = t["spaces"][model_key]
    n_iter = int(min(n_iter, _space_size(space)))

    train, _ = load_split()
    X, y = t["get_X_y"](train)
    # Models run single-threaded; the search runs 4 candidates/folds in parallel.
    model = t["models"](n_jobs=1)[model_key]
    pipe = t["make_pipeline"](model)
    params = {f"model__{k}": v for k, v in space.items()}

    search = RandomizedSearchCV(
        pipe, params, n_iter=n_iter, cv=cv_for(len(X)), scoring=t["scoring"],
        refit=False, n_jobs=-1, random_state=seed, error_score="raise",
    )
    if verbose:
        print(f"Tuning {t['names'][model_key]} ({n_iter} candidates x "
              f"{cfg['split']['cv_splits']} time-series folds, metric = {t['select_metric']}) ...")
    start = time.perf_counter()
    search.fit(X, y)
    elapsed = time.perf_counter() - start

    res = pd.DataFrame(search.cv_results_)
    metric = t["select_metric"]
    best = int(res[f"rank_test_{metric}"].idxmin())

    table = pd.DataFrame({
        **{k.replace("param_model__", ""): res[k] for k in res if k.startswith("param_model__")},
        **clean_scores({m: res[f"mean_test_{m}"] for m in t["scoring"]}),
        "fit_time_s": res["mean_fit_time"],
        "rank": res[f"rank_test_{metric}"],
    }).sort_values("rank")
    table.to_csv(os.path.join(path("tables"), f"tuning_{task}_{model_key}_candidates.csv"),
                 index=False)

    best_params = {k.replace("model__", ""): _to_builtin(v)
                   for k, v in res.loc[best, "params"].items()}
    best_scores = clean_scores({m: float(res.loc[best, f"mean_test_{m}"]) for m in t["scoring"]})
    result = {
        "task": task,
        "model": model_key,
        "model_name": t["names"][model_key],
        "optimizer": "RandomizedSearchCV",
        "cv": f"TimeSeriesSplit({cfg['split']['cv_splits']} folds) on training period only",
        "optimization_metric": metric + (" (maximize)" if t["higher_is_better"] else " (minimize)"),
        "n_candidates": n_iter,
        "search_space": _describe_space(space),
        "best_params": best_params,
        "best_cv_scores": best_scores,
        "search_time_s": round(elapsed, 1),
    }
    with open(os.path.join(path("tuning"), f"{task}_{model_key}.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)
    if verbose:
        print(f"  best {metric} = {best_scores[metric]:.4f}  params = {best_params}  "
              f"({elapsed:.0f}s)")
    return result


def load_tuned(task, model_key):
    p = os.path.join(path("tuning"), f"{task}_{model_key}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def tunable_models(task):
    return list(TASKS[task]["spaces"])


def tuning_summary(task):
    """One row per model: search space size, metric, best params and best CV score."""
    rows = []
    for key in tunable_models(task):
        r = load_tuned(task, key)
        if r is None:
            continue
        rows.append({
            "Model": r["model_name"],
            "Optimizer": r["optimizer"],
            "Candidates": r["n_candidates"],
            "Metric": r["optimization_metric"],
            "Search space": json.dumps(r["search_space"]),
            "Best params": json.dumps(r["best_params"]),
            f"Best CV {TASKS[task]['select_metric']}":
                round(r["best_cv_scores"][TASKS[task]["select_metric"]], 4),
            "Search time (s)": r["search_time_s"],
        })
    return pd.DataFrame(rows)
