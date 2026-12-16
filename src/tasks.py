"""One place that describes the two supervised tasks, so tuning/evaluation code is shared."""
from functools import lru_cache

from sklearn.metrics import make_scorer, precision_score

from src import classification as clf
from src import features as reg_features
from src import models as reg_models
from src.config import get_config
from src.data import clean_data, load_data
from src.features import add_features
from src.split import get_cv, temporal_split

REG_SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}
CLF_SCORING = {
    "Accuracy": "accuracy",
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": "recall",
    "F1": "f1",
    "ROC_AUC": "roc_auc",
    "PR_AUC": "average_precision",
}
NEGATED = {"MAE", "RMSE"}  # sklearn returns these as negative numbers

TASKS = {
    "regression": {
        "target": "ADR",
        "get_X_y": reg_features.get_X_y,
        "models": reg_models.get_models,
        "names": reg_models.NAMES,
        "reference": reg_models.REFERENCE,
        "spaces": reg_models.SEARCH_SPACES,
        "make_pipeline": reg_models.make_pipeline,
        "scoring": REG_SCORING,
        "select_metric": "RMSE",       # model selection + tuning: lowest CV RMSE
        "higher_is_better": False,
        "features": reg_features.NUMERIC_FEATURES + reg_features.CATEGORICAL_FEATURES,
    },
    "classification": {
        "target": "IsCanceled",
        "get_X_y": clf.get_X_y,
        "models": clf.get_models,
        "names": clf.NAMES,
        "reference": clf.REFERENCE,
        "spaces": clf.SEARCH_SPACES,
        "make_pipeline": clf.make_pipeline,
        "scoring": CLF_SCORING,
        "select_metric": "PR_AUC",     # model selection + tuning: highest CV PR-AUC
        "higher_is_better": True,
        "features": clf.NUMERIC_FEATURES + clf.CATEGORICAL_FEATURES,
    },
}


@lru_cache(maxsize=1)
def load_split():
    """Cleaned data split by arrival date. Test = arrivals from config test_start."""
    cfg = get_config()
    df = add_features(clean_data(load_data(cfg["data_path"]), verbose=False))
    return temporal_split(df, cfg["split"]["test_start"])


def cv_for(n_rows):
    s = get_config()["split"]
    return get_cv(n_rows, n_splits=s["cv_splits"], val_fraction=s["cv_val_fraction"])


def clean_scores(raw, prefix="test_"):
    """sklearn cross_validate/search output -> {metric: positive mean value}."""
    out = {}
    for name in raw:
        sign = -1 if name in NEGATED else 1
        out[name] = sign * raw[name]
    return out
