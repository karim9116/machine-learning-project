"""Task A: regression models (baseline = library defaults) and tuning search spaces."""
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.pipeline import build_preprocessor

SEED = 42

# Readable names for tables and plots.
NAMES = {
    "dummy": "Dummy (mean)",
    "linear_regression": "Linear Regression",
    "ridge": "Ridge Regression",
    "knn": "K-Nearest Neighbors",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

# Reference models: shown in every table but not tuned (no hyperparameters).
REFERENCE = ["dummy", "linear_regression"]


def get_models(n_jobs=-1):
    """Untuned models with library-default hyperparameters (the 'baseline' configuration)."""
    return {
        "dummy": DummyRegressor(strategy="mean"),
        "linear_regression": LinearRegression(),
        "ridge": Ridge(random_state=SEED),
        "knn": KNeighborsRegressor(n_jobs=n_jobs),
        "random_forest": RandomForestRegressor(random_state=SEED, n_jobs=n_jobs),
        "xgboost": XGBRegressor(random_state=SEED, n_jobs=n_jobs, tree_method="hist"),
    }


# Search spaces for RandomizedSearchCV (keys are model parameters).
SEARCH_SPACES = {
    "ridge": {
        "alpha": loguniform(1e-3, 1e3),
    },
    "knn": {
        "n_neighbors": randint(5, 61),
        "weights": ["uniform", "distance"],
    },
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20, 30],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [1.0, 0.5, "sqrt"],
    },
    "xgboost": {
        "n_estimators": randint(200, 801),
        "learning_rate": loguniform(0.02, 0.3),
        "max_depth": randint(3, 11),
        "min_child_weight": randint(1, 11),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(0.1, 10),
    },
}


def make_pipeline(model, reducer=None):
    """Preprocessing (+ optional PCA) + model, so every step is fitted on training folds only."""
    steps = [("prep", build_preprocessor())]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("model", model))
    return Pipeline(steps)
