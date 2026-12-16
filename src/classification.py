"""Task B: predict IsCanceled at the moment the booking is made."""
import os
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
TARGET = "IsCanceled"

# Prediction point: the moment the booking is entered in the system.
NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "TotalNights",
    "Adults", "Children", "Babies", "TotalGuests",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "DaysInWaitingList", "TotalOfSpecialRequests", "ADR",
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType", "Agent", "Company",
]

EXCLUDED = {
    "ReservationStatus": "Direct leakage: Canceled/No-Show/Check-Out is the answer itself.",
    "ReservationStatusDate": "Date of the final status; set after the outcome is known.",
    "AssignedRoomType": "Given at check-in. A different room means the guest arrived "
                        "(cancel rate 5.9% vs 45.3%).",
    "BookingChanges": "Counted until check-in or cancellation; final value is in the future.",
    "RequiredCarParkingSpaces": "Recorded at arrival: every booking with parking > 0 "
                                "has IsCanceled = 0.",
    "Country": "Indirect leakage: nationality is often confirmed only at check-in, so "
               "canceled bookings keep the default 'PRT' (PRT cancel rate 65% vs 27%).",
}


def get_X_y(df):
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES], df[TARGET]


def build_preprocessor(numeric_features=None, categorical_features=None):
    numeric_features = NUMERIC_FEATURES if numeric_features is None else numeric_features
    categorical_features = (CATEGORICAL_FEATURES if categorical_features is None
                            else categorical_features)
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=50, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_features),
        ("cat", categorical, categorical_features),
    ])


NAMES = {
    "dummy": "Dummy (majority)",
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Gaussian Naive Bayes",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

# Reference model: shown in every table but not tuned.
REFERENCE = ["dummy"]


def get_models(n_jobs=-1):
    """Untuned models with library-default hyperparameters (the 'baseline' configuration).

    LogisticRegression only gets max_iter=2000 so that it converges; everything else is default.
    """
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "naive_bayes": GaussianNB(),
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=n_jobs),
        "xgboost": XGBClassifier(random_state=SEED, n_jobs=n_jobs, tree_method="hist",
                                 eval_metric="logloss"),
    }


SEARCH_SPACES = {
    "logistic_regression": {
        "C": loguniform(1e-3, 1e2),
        "class_weight": [None, "balanced"],
    },
    "naive_bayes": {
        "var_smoothing": loguniform(1e-12, 1e-1),
    },
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": ["sqrt", 0.3, 0.5],
        "class_weight": [None, "balanced"],
    },
    "xgboost": {
        "n_estimators": randint(200, 801),
        "learning_rate": loguniform(0.02, 0.3),
        "max_depth": randint(3, 11),
        "min_child_weight": randint(1, 11),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(0.1, 10),
        "scale_pos_weight": [1.0, 1.4],
    },
}


def make_pipeline(model, reducer=None):
    steps = [("prep", build_preprocessor())]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return Pipeline(steps)


def evaluate_cv(pipe, X, y, cv):
    """Time-series CV. Returns mean metrics and the confusion matrix summed over folds."""
    scores, cm = [], np.zeros((2, 2), dtype=int)
    start = time.perf_counter()
    for train_idx, val_idx in cv.split(X):
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        y_val = y.iloc[val_idx]
        pred = pipe.predict(X.iloc[val_idx])
        proba = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        scores.append({
            "Accuracy": accuracy_score(y_val, pred),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred),
            "F1": f1_score(y_val, pred),
            "ROC_AUC": roc_auc_score(y_val, proba),
            "PR_AUC": average_precision_score(y_val, proba),
        })
        cm += confusion_matrix(y_val, pred, labels=[0, 1])
    result = pd.DataFrame(scores).mean().to_dict()
    result["time_s"] = time.perf_counter() - start
    return result, cm


def save_confusion_matrices(matrices, out_dir="outputs/figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 4))
    for ax, (name, cm) in zip(axes, matrices.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Not canceled", "Canceled"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(name)
    fig.suptitle("IsCanceled – confusion matrices (validation folds, summed)")
    fig.tight_layout()
    fig.savefig(f"{out_dir}/classification_confusion_matrices.png", dpi=120)
    plt.close(fig)
