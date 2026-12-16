"""Milestone 2: tuning, PCA/LDA, clustering and inference checks."""
import numpy as np
import pandas as pd
import pytest

from src import classification as clf
from src import cluster_compare as cc
from src import features as reg
from src import models as reg_models
from src.experiments import best_f1_threshold
from src.tasks import TASKS


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_at_least_three_tuned_models_including_an_ensemble(task):
    spaces = TASKS[task]["spaces"]
    assert len(spaces) >= 3
    assert {"random_forest", "xgboost"} & set(spaces)


def test_country_no_longer_used_in_any_supervised_task():
    assert "Country" not in reg.CATEGORICAL_FEATURES
    assert "Country" not in clf.CATEGORICAL_FEATURES
    assert "Country" in reg.EXCLUDED


def test_reducer_is_a_pipeline_step_after_preprocessing():
    from sklearn.decomposition import PCA
    pipe = reg_models.make_pipeline(reg_models.get_models()["ridge"], PCA(n_components=5))
    assert list(pipe.named_steps) == ["prep", "reduce", "model"]


def test_threshold_search_returns_value_in_grid():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 500)
    proba = np.clip(y * 0.6 + rng.rand(500) * 0.5, 0, 1)
    thr, f1 = best_f1_threshold(proba, y)
    assert 0.2 <= thr <= 0.7 and 0 < f1 <= 1


def test_cluster_score_rejects_tiny_clusters_and_noise():
    rng = np.random.RandomState(0)
    X = rng.randn(1000, 3)
    labels = np.zeros(1000, dtype=int)
    labels[:5] = 1                      # 0.5% cluster -> invalid
    assert not cc.score(X, labels)["valid"]
    labels = np.r_[np.zeros(450), np.ones(450), -np.ones(100)].astype(int)  # 10% noise ok
    assert cc.score(X, labels)["noise_share"] == pytest.approx(0.10)


def test_inference_frame_derives_arrival_columns():
    from src.inference import to_frame
    row = to_frame({"ArrivalDate": "2017-08-15", "StaysInWeekendNights": 1,
                    "StaysInWeekNights": 2, "Adults": 2, "Children": 0, "Babies": 0,
                    "ADR": 100.0})
    assert row.loc[0, "ArrivalDateMonth"] == "August"
    assert row.loc[0, "ArrivalDateWeekNumber"] == 33
    assert row.loc[0, "TotalNights"] == 3 and row.loc[0, "TotalGuests"] == 2


def test_saved_pipelines_predict_without_retraining(clean_df):
    import os
    from src import inference as inf
    if not os.path.exists(os.path.join("artifacts", "regression_model.joblib")):
        pytest.skip("artifacts not built yet (python main.py evaluate --task all)")
    schema = inf.load_schema()
    booking = inf.complete({}, schema)
    assert inf.predict_adr(booking) > 0
    proba, label, thr, *_ = inf.predict_cancel(booking)
    assert 0 <= proba <= 1 and label in (0, 1)
