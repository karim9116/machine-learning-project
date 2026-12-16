"""Predictions for new bookings using the SAVED artifacts (nothing is retrained here).

artifacts/regression_model.joblib      fitted preprocessing + selected ADR model
artifacts/classification_model.joblib  fitted preprocessing + selected IsCanceled model
artifacts/*_model_meta.json            selected model, scores, decision threshold
artifacts/clustering_kmeans.joblib     fitted clustering preprocessing + K-Means
artifacts/input_schema.json            input fields, defaults and allowed category values
"""
import json
import os

import joblib
import pandas as pd

from src.clustering import add_cluster_features
from src.config import path
from src.features import add_features

# Raw booking fields a user can enter (source labels). ArrivalDate replaces the four
# ArrivalDate* columns, which are derived from it exactly as in H2.csv.
INPUT_FIELDS = [
    "ArrivalDate", "LeadTime", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "DepositType", "Agent", "Company", "DaysInWaitingList",
    "CustomerType", "TotalOfSpecialRequests", "ADR",
]
CATEGORICAL_INPUTS = ["Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType",
                      "DepositType", "Agent", "Company", "CustomerType"]


class MissingArtifact(FileNotFoundError):
    pass


def _artifact(name):
    p = os.path.join(path("artifacts"), name)
    if not os.path.exists(p):
        raise MissingArtifact(
            f"{p} not found. Create it first with `python main.py evaluate --task all` "
            f"(supervised models) or `python main.py cluster` (K-Means).")
    return p


def build_schema(train):
    """Defaults (median / most frequent value of the training period) and allowed values."""
    schema = {}
    for col in INPUT_FIELDS:
        if col == "ArrivalDate":
            schema[col] = {"type": "date", "default": "2017-08-15"}
        elif col in CATEGORICAL_INPUTS:
            counts = train[col].value_counts()
            schema[col] = {"type": "category", "default": str(counts.index[0]),
                           "values": [str(v) for v in counts.index[:40]]}
        else:
            kind = "float" if col == "ADR" else "int"
            schema[col] = {"type": kind, "default": float(train[col].median()) if kind == "float"
                           else int(train[col].median()),
                           "min": float(train[col].min()), "max": float(train[col].max())}
    with open(os.path.join(path("artifacts"), "input_schema.json"), "w") as f:
        json.dump(schema, f, indent=2)
    return schema


def load_schema():
    with open(_artifact("input_schema.json")) as f:
        return json.load(f)


def to_frame(booking):
    """User fields -> one-row DataFrame with every column the pipelines expect."""
    b = dict(booking)
    date = pd.Timestamp(b.pop("ArrivalDate"))
    b["ArrivalDateYear"] = date.year
    b["ArrivalDateMonth"] = date.month_name()
    b["ArrivalDateWeekNumber"] = int(date.isocalendar().week)
    b["ArrivalDateDayOfMonth"] = date.day
    df = pd.DataFrame([b])
    return add_cluster_features(add_features(df))


def parse_value(schema, field, text):
    kind = schema[field]["type"]
    if kind == "int":
        return int(float(text))
    if kind == "float":
        return float(text)
    if kind == "date":
        return str(pd.Timestamp(text).date())
    return str(text).strip()


def complete(booking, schema):
    """Fill fields the user did not give with training-period defaults (ADR handled later)."""
    full = {}
    for field, spec in schema.items():
        if field in booking:
            full[field] = parse_value(schema, field, booking[field])
        elif field != "ADR":
            full[field] = spec["default"]
    return full


def load_meta(task):
    with open(_artifact(f"{task}_model_meta.json")) as f:
        return json.load(f)


def predict_adr(booking):
    pipe = joblib.load(_artifact("regression_model.joblib"))
    return float(pipe.predict(to_frame({**booking, "ADR": booking.get("ADR", 0.0)}))[0])


def predict_cancel(booking):
    """Returns (probability, label, threshold, adr_used, adr_source)."""
    meta = load_meta("classification")
    pipe = joblib.load(_artifact("classification_model.joblib"))
    if "ADR" in booking:
        adr, source = float(booking["ADR"]), "given"
    else:  # the price quote is part of the booking; if not given, use the ADR model's estimate
        adr, source = predict_adr(booking), "predicted by the regression model"
    proba = float(pipe.predict_proba(to_frame({**booking, "ADR": adr}))[0, 1])
    thr = meta.get("threshold", 0.5)
    return proba, int(proba >= thr), thr, adr, source


def predict_cluster(booking):
    pipe = joblib.load(_artifact("clustering_kmeans.joblib"))
    if "ADR" not in booking:
        booking = {**booking, "ADR": predict_adr(booking)}
    cluster = int(pipe.predict(to_frame(booking))[0])
    profiles_path = os.path.join(path("tables"), "cluster_profiles_kmeans.csv")
    profile = None
    if os.path.exists(profiles_path):
        prof = pd.read_csv(profiles_path, index_col="Cluster")
        if cluster in prof.index:
            profile = prof.loc[cluster]
    return cluster, profile
