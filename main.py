"""CSE382 hotel booking ML project - command line application.

Run `python main.py -h` or `python main.py <command> -h` for help. Typical order:

    python main.py analyze
    python main.py baseline --task all
    python main.py tune --task all --model all
    python main.py evaluate --task all
    python main.py pca
    python main.py cluster --algorithm all
    python main.py predict --task all --interactive
"""
import argparse
import json
import os
import sys
import warnings

# scikit-learn >= 1.10 renames LogisticRegression's C to alpha; C still works (and is the
# only name on older versions), so the FutureWarning is silenced here and in worker processes.
os.environ.setdefault("PYTHONWARNINGS",
                      "ignore::FutureWarning:sklearn.linear_model._logistic")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")

import pandas as pd

from src.config import get_config, path


# ---------------------------------------------------------------- helpers
def _tasks(arg):
    return ["regression", "classification"] if arg == "all" else [arg]


def _models(task, arg, tunable_only=False):
    from src.tasks import TASKS
    from src.tuning import tunable_models
    keys = tunable_models(task) if tunable_only else list(TASKS[task]["models"]())
    if arg == "all":
        return keys
    if arg not in keys:
        sys.exit(f"Unknown model '{arg}' for {task}. Choose from: {', '.join(keys)} or all")
    return [arg]


def _show_csv(name, title=None, drop=()):
    p = os.path.join(path("tables"), name)
    if not os.path.exists(p):
        print(f"(missing {p} - run the command that creates it first)")
        return
    if title:
        print(f"\n=== {title} ===")
    df = pd.read_csv(p)
    print(df.drop(columns=[c for c in drop if c in df.columns]).to_string(index=False))


# ---------------------------------------------------------------- commands
def cmd_analyze(args):
    from src.data import clean_data, load_data
    from src.eda import data_quality, numeric_summary, plot_adr
    df = load_data(get_config()["data_path"])
    print("Raw shape:", df.shape)
    print("Duplicates:", df.duplicated().sum())
    print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])
    data_quality(df)
    clean = clean_data(df)
    numeric_summary(clean)
    plot_adr(clean)
    print(f"IsCanceled rate: {clean['IsCanceled'].mean():.3f}")


def cmd_baseline(args):
    """Untuned (default) models, 5-fold time-series CV on the training period."""
    from src.tasks import TASKS, load_split
    from src.tuning import baseline_cv
    train, test = load_split()
    print(f"Train: {len(train)} rows | Test (held out, not used): {len(test)} rows")
    for task in _tasks(args.task):
        t = TASKS[task]
        rows = []
        for key in _models(task, args.model):
            print(f"[{task}] {t['names'][key]} ...", flush=True)
            rows.append({"Model": t["names"][key], **baseline_cv(task, key)})
        table = pd.DataFrame(rows).round(4)
        name = ("baseline_results.csv" if task == "regression"
                else "classification_baseline_results.csv")
        table.to_csv(os.path.join(path("tables"), name), index=False)
        print("\n" + table.to_string(index=False) + f"\nSaved outputs/tables/{name}\n")


def cmd_tune(args):
    from src.tuning import tune, tuning_summary
    for task in _tasks(args.task):
        for key in _models(task, args.model, tunable_only=True):
            tune(task, key, n_iter=args.n_iter)
        summary = tuning_summary(task)
        summary.to_csv(os.path.join(path("tables"), f"tuning_summary_{task}.csv"), index=False)
        print(f"Saved outputs/tables/tuning_summary_{task}.csv and outputs/tuning/{task}_*.json")


def cmd_evaluate(args):
    from src.experiments import evaluate
    for task in _tasks(args.task):
        print(f"\n##### {task.upper()} #####")
        evaluate(task)


def cmd_train(args):
    """Fit one model (baseline or tuned) on the whole training period and save it."""
    import joblib
    from src.experiments import build
    from src.tasks import TASKS, load_split
    train, _ = load_split()
    for task in _tasks(args.task):
        t = TASKS[task]
        X, y = t["get_X_y"](train)
        for key in _models(task, args.model):
            config = args.config if key not in t["reference"] else "baseline"
            pipe = build(task, key, config).fit(X, y)
            out = os.path.join(path("artifacts"), f"{task}_{key}_{config}.joblib")
            joblib.dump(pipe, out)
            print(f"Trained {t['names'][key]} ({config}) on {len(X)} rows -> {out}")


def cmd_pca(args):
    from src import dimred
    dimred.run()


def cmd_cluster(args):
    from src import cluster_compare
    algos = None if args.algorithm == "all" else [args.algorithm]
    cluster_compare.run(algos)


SECTIONS = {
    "data": [("data_quality.csv", "Data quality (raw H2.csv)")],
    "regression": [("final_comparison_regression.csv", "Regression: baseline vs tuned"),
                   ("tuning_summary_regression.csv", "Regression tuning")],
    "classification": [("final_comparison_classification.csv",
                        "Classification: baseline vs tuned"),
                       ("tuning_summary_classification.csv", "Classification tuning"),
                       ("classification_ablation.csv", "Leakage check: feature ablation")],
    "pca": [("pca_explained_variance.csv", "PCA explained variance"),
            ("pca_lda_comparison.csv", "Original vs PCA vs LDA (CV)")],
    "clustering": [("clustering_comparison.csv", "Clustering: baseline vs optimized"),
                   ("cluster_profiles_kmeans.csv", "K-Means segments (post-hoc cancel rate)")],
}


def _show_selected(task):
    p = os.path.join(path("tables"), f"selected_{task}_model.json")
    if not os.path.exists(p):
        return
    with open(p) as f:
        meta = json.load(f)
    print(f"\n=== Deployed {task} model ===")
    for k in ["model_name", "config", "params", "selection_rule", "cv_scores",
              "test_scores", "threshold", "test_scores_at_threshold"]:
        if k in meta:
            v = meta[k]
            if isinstance(v, dict):
                v = ", ".join(f"{a}={b:.3f}" if isinstance(b, float) else f"{a}={b}"
                              for a, b in v.items())
            print(f"  {k:<26} {v}")


def cmd_results(args):
    """Show saved analysis/comparison/tuning results without recomputing anything."""
    wanted = SECTIONS if args.section == "all" else {args.section: SECTIONS[args.section]}
    for sec, items in wanted.items():
        for name, title in items:
            _show_csv(name, title, drop=("Params", "Search space"))
        if sec in ("regression", "classification"):
            _show_selected(sec)


def _read_booking(args, schema):
    from src.inference import complete, parse_value
    booking = {}
    if args.input:
        with open(args.input) as f:
            booking.update(json.load(f))
    for item in args.set or []:
        if "=" not in item:
            sys.exit(f"--set expects FIELD=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        if k not in schema:
            sys.exit(f"Unknown field '{k}'. Fields: {', '.join(schema)}")
        booking[k] = v
    if args.interactive:
        print("Enter booking information (press Enter to keep the value in brackets).")
        for field, spec in schema.items():
            current = booking.get(field, spec["default"] if field != "ADR" else "")
            hint = ""
            if spec["type"] == "category":
                hint = f"  options: {', '.join(spec['values'][:12])}"
                if len(spec["values"]) > 12:
                    hint += ", ..."
            if field == "ADR":
                hint = "  (leave empty to let the ADR model estimate it)"
            while True:
                text = input(f"  {field} [{current}]{hint}: ").strip()
                if not text:
                    if current != "":
                        booking[field] = current
                    break
                try:
                    booking[field] = parse_value(schema, field, text)
                    break
                except ValueError:
                    print(f"    invalid value for {field} ({spec['type']}), try again")
    full = complete(booking, schema)
    if "ADR" in booking:
        full["ADR"] = float(booking["ADR"])
    return full


def cmd_predict(args):
    from src import inference as inf
    try:
        schema = inf.load_schema()
        booking = _read_booking(args, schema)
        print("\nBooking used:")
        print("  " + ", ".join(f"{k}={v}" for k, v in booking.items()))
        for field, value in booking.items():
            spec = schema.get(field, {})
            if "min" in spec and not spec["min"] <= float(value) <= spec["max"]:
                print(f"  WARNING: {field}={value} is outside the training range "
                      f"[{spec['min']:g}, {spec['max']:g}]; the prediction is an extrapolation.")
            if spec.get("type") == "category" and str(value) not in spec["values"]:
                print(f"  NOTE: {field}={value} was rare or unseen in training; "
                      f"it is treated as an 'infrequent' category.")
        if args.task in ("regression", "all"):
            meta = inf.load_meta("regression")
            adr = inf.predict_adr(booking)
            print(f"\n[ADR regression] model: {meta['model_name']} ({meta['config']}), "
                  f"test MAE {meta['test_scores']['MAE']:.2f}")
            print(f"  Predicted average daily rate: {adr:.2f}")
        if args.task in ("classification", "all"):
            meta = inf.load_meta("classification")
            proba, label, thr, adr, src = inf.predict_cancel(booking)
            print(f"\n[IsCanceled classification] model: {meta['model_name']} "
                  f"({meta['config']}), test PR-AUC {meta['test_scores']['PR_AUC']:.3f}")
            print(f"  ADR used: {adr:.2f} ({src})")
            print(f"  Cancellation probability: {proba:.1%}  (decision threshold {thr:.2f})")
            print("  Prediction: " + ("WILL CANCEL (IsCanceled = 1)" if label
                                      else "will not cancel (IsCanceled = 0)"))
        if args.task in ("cluster", "all"):
            cluster, profile = inf.predict_cluster(booking)
            print(f"\n[Segment] K-Means cluster {cluster}")
            if profile is not None:
                print("  " + ", ".join(f"{k}={v}" for k, v in profile.items()))
    except inf.MissingArtifact as e:
        sys.exit(str(e))


def cmd_info(args):
    """Selected models and where the artifacts are."""
    from src.inference import INPUT_FIELDS
    print("Artifacts folder:", path("artifacts"))
    for f in sorted(os.listdir(path("artifacts"))):
        if not f.startswith("."):
            size = os.path.getsize(os.path.join(path("artifacts"), f)) / 1e6
            print(f"  {f:<45} {size:8.2f} MB")
    _show_selected("regression")
    _show_selected("classification")
    print("\nInput fields for predict:", ", ".join(INPUT_FIELDS))


def cmd_run_all(args):
    ns = argparse.Namespace
    cmd_analyze(ns())
    cmd_baseline(ns(task="all", model="all"))
    cmd_tune(ns(task="all", model="all", n_iter=None))
    cmd_evaluate(ns(task="all"))
    cmd_pca(ns())
    cmd_cluster(ns(algorithm="all"))


# ---------------------------------------------------------------- parser
def build_parser():
    p = argparse.ArgumentParser(description="CSE382 City Hotel (H2) booking ML project")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("analyze", help="data checks + EDA plots").set_defaults(func=cmd_analyze)

    s = sub.add_parser("baseline", help="CV of untuned models (Milestone 1 style)")
    s.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    s.add_argument("--model", default="all")
    s.set_defaults(func=cmd_baseline)

    s = sub.add_parser("tune", help="RandomizedSearchCV on the training period")
    s.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    s.add_argument("--model", default="all")
    s.add_argument("--n-iter", type=int, default=None, help="candidates (default: config.yaml)")
    s.set_defaults(func=cmd_tune)

    s = sub.add_parser("evaluate", help="baseline vs tuned, model selection, final test, "
                                        "save deployed pipelines")
    s.add_argument("--task", choices=["regression", "classification", "all"], default="all")
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("train", help="fit one model on the training period and save it")
    s.add_argument("--task", choices=["regression", "classification", "all"], required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--config", choices=["baseline", "tuned"], default="tuned")
    s.set_defaults(func=cmd_train)

    sub.add_parser("pca", help="PCA and LDA experiments").set_defaults(func=cmd_pca)

    s = sub.add_parser("cluster", help="clustering: baseline vs optimized")
    s.add_argument("--algorithm", choices=["kmeans", "agglomerative", "dbscan", "gmm", "all"],
                   default="all")
    s.set_defaults(func=cmd_cluster)

    s = sub.add_parser("predict", help="predict ADR / cancellation / segment for a booking")
    s.add_argument("--task", choices=["regression", "classification", "cluster", "all"],
                   default="all")
    s.add_argument("--input", help="JSON file with booking fields (see examples/)")
    s.add_argument("--set", action="append", metavar="FIELD=VALUE",
                   help="override one field, e.g. --set LeadTime=120 (repeatable)")
    s.add_argument("--interactive", action="store_true", help="type the fields one by one")
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser("results", help="show saved results tables")
    s.add_argument("--section", default="all", choices=["all", *SECTIONS])
    s.set_defaults(func=cmd_results)

    sub.add_parser("info", help="deployed models and artifacts").set_defaults(func=cmd_info)
    sub.add_parser("run-all", help="run the whole workflow in order").set_defaults(
        func=cmd_run_all)

    # Milestone 1 command name kept as an alias
    sub.add_parser("classify", help="(M1 alias) baseline --task classification").set_defaults(
        func=lambda a: cmd_baseline(argparse.Namespace(task="classification", model="all")))
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
