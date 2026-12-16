"""Final model comparison, selection and test-set evaluation for Tasks A and B.

Protocol (the same for every model):
1. Baseline = library defaults; Tuned = best RandomizedSearchCV configuration (src/tuning.py).
2. Both are scored with the same 5-fold TimeSeriesSplit on the training period.
3. The deployed model is the configuration with the best CV score
   (regression: lowest RMSE, classification: highest PR-AUC). The test set plays no part.
4. Every configuration is then refitted on the whole training period and evaluated ONCE
   on the untouched test set (arrivals from 2017-05-01), only to report it.
5. The selected pipeline (preprocessing + model) is saved with joblib for inference.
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
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src import classification as clf
from src.config import get_config, path
from src.inference import build_schema
from src.tasks import TASKS, clean_scores, cv_for, load_split
from src.tuning import baseline_cv, load_tuned


# ---------------------------------------------------------------- metrics
def regression_metrics(y, pred):
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": r2_score(y, pred),
    }


def classification_metrics(y, proba, threshold=0.5):
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC_AUC": roc_auc_score(y, proba),
        "PR_AUC": average_precision_score(y, proba),
    }


def _predict(task, pipe, X):
    if task == "regression":
        return pipe.predict(X)
    return pipe.predict_proba(X)[:, 1]


def _test_metrics(task, y, out, threshold=0.5):
    if task == "regression":
        return regression_metrics(y, out)
    return classification_metrics(y, out, threshold)


def build(task, model_key, config="tuned", n_jobs=-1):
    """Unfitted pipeline for a model in its baseline or tuned configuration."""
    t = TASKS[task]
    model = t["models"](n_jobs=n_jobs)[model_key]
    if config == "tuned":
        tuned = load_tuned(task, model_key)
        if tuned is None:
            raise FileNotFoundError(
                f"No tuning result for {task}/{model_key}. "
                f"Run: python main.py tune --task {task} --model {model_key}")
        model.set_params(**tuned["best_params"])
    return t["make_pipeline"](model)


# ---------------------------------------------------------------- threshold (Task B)
def oof_probabilities(pipe, X, y, cv):
    """Out-of-fold probabilities on the time-series validation blocks (training period only)."""
    proba = np.full(len(X), np.nan)
    for tr, va in cv.split(X):
        p = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        proba[va] = p.predict_proba(X.iloc[va])[:, 1]
    mask = ~np.isnan(proba)
    return proba[mask], y.to_numpy()[mask]


def best_f1_threshold(proba, y):
    grid = np.round(np.arange(0.20, 0.71, 0.01), 2)
    scores = [f1_score(y, (proba >= g).astype(int)) for g in grid]
    i = int(np.argmax(scores))
    return float(grid[i]), float(scores[i])


# ---------------------------------------------------------------- main entry
def evaluate(task, verbose=True):
    cfg = get_config()
    t = TASKS[task]
    metric = t["select_metric"]
    train, test = load_split()
    X_tr, y_tr = t["get_X_y"](train)
    X_te, y_te = t["get_X_y"](test)

    rows, fitted, outputs = [], {}, {}
    for key in t["models"]():
        configs = ["baseline"] if key in t["reference"] else ["baseline", "tuned"]
        for config in configs:
            if config == "tuned" and load_tuned(task, key) is None:
                print(f"  (skipping tuned {key}: run `python main.py tune --task {task} "
                      f"--model {key}` first)")
                continue
            if verbose:
                print(f"{t['names'][key]:<24} {config:<8} ...", flush=True)
            cv_scores = (baseline_cv(task, key) if config == "baseline"
                         else load_tuned(task, key)["best_cv_scores"])
            pipe = build(task, key, config)
            start = time.perf_counter()
            pipe.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - start
            out = _predict(task, pipe, X_te)
            test_scores = _test_metrics(task, y_te, out)
            params = (load_tuned(task, key)["best_params"] if config == "tuned" else "defaults")
            rows.append({
                "Model": t["names"][key], "key": key, "Config": config,
                **{f"CV_{m}": cv_scores[m] for m in t["scoring"]},
                **{f"Test_{m}": v for m, v in test_scores.items()},
                "Fit_time_s": fit_time,
                "Params": json.dumps(params) if isinstance(params, dict) else params,
            })
            fitted[(key, config)] = pipe
            outputs[(key, config)] = out

    table = pd.DataFrame(rows)

    # ---- selection on CV only (reference models excluded)
    candidates = table[~table["key"].isin(t["reference"])]
    col = f"CV_{metric}"
    best_row = (candidates.loc[candidates[col].idxmax()] if t["higher_is_better"]
                else candidates.loc[candidates[col].idxmin()])
    best_key, best_config = best_row["key"], best_row["Config"]
    table["Selected"] = (table["key"] == best_key) & (table["Config"] == best_config)

    out_table = table.drop(columns=["key"]).round(4)
    out_table.to_csv(os.path.join(path("tables"), f"final_comparison_{task}.csv"), index=False)

    best_pipe = fitted[(best_key, best_config)]
    meta = {
        "task": task,
        "target": t["target"],
        "model": best_key,
        "model_name": t["names"][best_key],
        "config": best_config,
        "params": json.loads(best_row["Params"]) if best_config == "tuned" else "defaults",
        "selection_rule": f"best CV {metric} on the training period "
                          f"({'highest' if t['higher_is_better'] else 'lowest'})",
        "cv_scores": {m: float(best_row[f"CV_{m}"]) for m in t["scoring"]},
        "test_scores": {m: float(best_row[f"Test_{m}"]) for m in t["scoring"]},
        "features": t["features"],
        "train_period": f"{train['ArrivalDate'].min().date()} to {train['ArrivalDate'].max().date()}",
        "test_period": f"{test['ArrivalDate'].min().date()} to {test['ArrivalDate'].max().date()}",
        "n_train": len(train), "n_test": len(test),
        "seed": cfg["seed"],
    }

    if task == "classification":
        cv = cv_for(len(X_tr))
        proba_oof, y_oof = oof_probabilities(build(task, best_key, best_config), X_tr, y_tr, cv)
        thr, f1_cv = best_f1_threshold(proba_oof, y_oof)
        meta["threshold"] = thr
        meta["threshold_rule"] = ("maximize F1 on out-of-fold CV probabilities "
                                  "(training period only)")
        meta["cv_f1_at_threshold"] = f1_cv
        meta["test_scores_at_threshold"] = {
            k: float(v) for k, v in
            classification_metrics(y_te, outputs[(best_key, best_config)], thr).items()}
        _classification_figures(table, outputs, y_te, best_key, best_config, thr)
        meta["ablation"] = ablation(best_key, best_config)
    else:
        _regression_figures(outputs[(best_key, best_config)], y_te, test, t["names"][best_key])

    _comparison_figure(task, table)
    _importance_figure(task, best_pipe, t["names"][best_key])

    build_schema(train)
    joblib.dump(best_pipe, os.path.join(path("artifacts"), f"{task}_model.joblib"))
    for p in (os.path.join(path("artifacts"), f"{task}_model_meta.json"),
              os.path.join(path("tables"), f"selected_{task}_model.json")):
        with open(p, "w") as f:
            json.dump(meta, f, indent=2, default=float)

    if verbose:
        show = ["Model", "Config"] + [f"CV_{m}" for m in t["scoring"]] + \
               [f"Test_{m}" for m in t["scoring"]] + ["Fit_time_s", "Selected"]
        print("\n" + out_table[show].to_string(index=False))
        print(f"\nSelected: {meta['model_name']} ({best_config}) by {meta['selection_rule']}")
        if task == "classification":
            print(f"Decision threshold (F1 on CV): {meta['threshold']:.2f}  "
                  f"test scores at threshold: "
                  + ", ".join(f"{k}={v:.3f}" for k, v in meta["test_scores_at_threshold"].items()))
        print(f"Saved artifacts/{task}_model.joblib and outputs/tables/final_comparison_{task}.csv")
    return out_table, meta


# ---------------------------------------------------------------- ablation (leakage check)
def ablation(model_key, config):
    """CV PR-AUC of the selected classifier without the two features flagged in Milestone 1."""
    train, _ = load_split()
    X, y = clf.get_X_y(train)
    cv = cv_for(len(X))
    model = build("classification", model_key, config).named_steps["model"]
    rows = {}
    for dropped in [None, "DepositType", "ADR"]:
        num = [c for c in clf.NUMERIC_FEATURES if c != dropped]
        cat = [c for c in clf.CATEGORICAL_FEATURES if c != dropped]
        pipe = Pipeline([("prep", clf.build_preprocessor(num, cat)), ("model", clone(model))])
        res = cross_validate(pipe, X[num + cat], y, cv=cv,
                             scoring={"PR_AUC": "average_precision", "ROC_AUC": "roc_auc"})
        rows[dropped or "none (all features)"] = {
            "PR_AUC": float(res["test_PR_AUC"].mean()),
            "ROC_AUC": float(res["test_ROC_AUC"].mean()),
        }
    pd.DataFrame(rows).T.round(4).rename_axis("dropped feature").to_csv(
        os.path.join(path("tables"), "classification_ablation.csv"))
    return rows


# ---------------------------------------------------------------- figures
def _comparison_figure(task, table):
    t = TASKS[task]
    metric = t["select_metric"]
    d = table[~table["key"].isin(t["reference"])]
    models = list(dict.fromkeys(d["Model"]))
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, split in zip(axes, ["CV", "Test"]):
        for i, config in enumerate(["baseline", "tuned"]):
            vals = [d[(d["Model"] == m) & (d["Config"] == config)][f"{split}_{metric}"]
                    .squeeze() if ((d["Model"] == m) & (d["Config"] == config)).any() else np.nan
                    for m in models]
            ax.bar(x + (i - 0.5) * 0.38, vals, width=0.38, label=config,
                   color=["#9aa5b1", "#2b6cb0"][i])
        ax.set_xticks(x, models, rotation=15)
        ax.set_title(f"{split} {metric} ({'higher' if t['higher_is_better'] else 'lower'} = better)")
        lo = np.nanmin(d[f"{split}_{metric}"])
        ax.set_ylim(lo * 0.9 if not t["higher_is_better"] else max(0, lo - 0.05), None)
        ax.legend()
    fig.suptitle(f"{task.capitalize()}: baseline vs tuned")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), f"{task}_baseline_vs_tuned.png"), dpi=120)
    plt.close(fig)


def _regression_figures(pred, y, test, name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.scatter(y, pred, s=4, alpha=0.25)
    lim = [0, max(y.max(), pred.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("Actual ADR")
    ax.set_ylabel("Predicted ADR")
    ax.set_title(f"{name}: test set (arrivals May–Aug 2017)")
    ax = axes[1]
    d = pd.DataFrame({"month": test["ArrivalDate"].dt.to_period("M").astype(str),
                      "actual": y.to_numpy(), "pred": pred})
    m = d.groupby("month")[["actual", "pred"]].mean()
    m.plot(ax=ax, marker="o")
    ax.set_title("Mean ADR per arrival month (test)")
    ax.set_ylabel("ADR")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "regression_test_predictions.png"), dpi=120)
    plt.close(fig)


def _classification_figures(table, outputs, y, best_key, best_config, thr):
    tuned = [(k, c) for (k, c) in outputs if c == "tuned"]
    fig, axes = plt.subplots(1, len(tuned), figsize=(4.2 * len(tuned), 3.8))
    for ax, (k, c) in zip(np.atleast_1d(axes), tuned):
        cm = confusion_matrix(y, (outputs[(k, c)] >= 0.5).astype(int), labels=[0, 1])
        ConfusionMatrixDisplay(cm, display_labels=["Not canc.", "Canceled"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(f"{clf.NAMES[k]} (tuned)", fontsize=10)
    fig.suptitle("IsCanceled – test-set confusion matrices (threshold 0.5)")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "classification_test_confusion_matrices.png"),
                dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    cm = confusion_matrix(y, (outputs[(best_key, best_config)] >= thr).astype(int), labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Not canc.", "Canceled"]).plot(
        ax=ax, colorbar=False, values_format="d")
    ax.set_title(f"Selected: {clf.NAMES[best_key]} ({best_config}), threshold {thr:.2f}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "classification_selected_confusion_matrix.png"),
                dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (k, c) in tuned:
        RocCurveDisplay.from_predictions(y, outputs[(k, c)], ax=axes[0], name=clf.NAMES[k])
        PrecisionRecallDisplay.from_predictions(y, outputs[(k, c)], ax=axes[1],
                                                name=clf.NAMES[k])
    axes[0].set_title("ROC curves (test, tuned models)")
    axes[1].set_title("Precision–recall curves (test, tuned models)")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), "classification_roc_pr_curves.png"), dpi=120)
    plt.close(fig)


def _importance_figure(task, pipe, name, top=15):
    model = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values, label = model.feature_importances_, "importance"
    elif hasattr(model, "coef_"):
        values, label = np.abs(np.ravel(model.coef_)), "|coefficient|"
    else:
        return
    s = pd.Series(values, index=names).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    s.plot.barh(ax=ax)
    ax.set_xlabel(label)
    ax.set_title(f"{task.capitalize()} – top {top} features ({name})")
    fig.tight_layout()
    fig.savefig(os.path.join(path("figures"), f"{task}_feature_importance.png"), dpi=120)
    plt.close(fig)
