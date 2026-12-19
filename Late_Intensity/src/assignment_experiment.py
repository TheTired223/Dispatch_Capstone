"""Evaluate parcel risk once a proposed assignment is available."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking
from model_training import ranking_metrics

ASSIGNMENT_NUMERIC = ["distance_km", "num_stops_on_route", "driver_experience_months"]
ASSIGNMENT_CATEGORICAL = ["driver_id", "vehicle_type"]


def assigned_features(rows):
    features = booking_features(rows)
    for column in ASSIGNMENT_NUMERIC:
        values = pd.to_numeric(rows[column], errors="coerce")
        features[column] = values.where(values.ge(0) & np.isfinite(values))
    for column in ASSIGNMENT_CATEGORICAL:
        values = rows[column].astype("string").str.strip().str.lower()
        features[column] = values.mask(values.eq("")).fillna("missing")
    return features


def classification_results(splits, scores):
    records = []
    validation = splits["Validation"]["is_late"]
    test = splits["Test"]["is_late"]
    for name, probabilities in scores["Validation"].items():
        precision, recall, thresholds = precision_recall_curve(validation, probabilities)
        p, r = precision[:-1], recall[:-1]
        denominator = 4 * p + r
        f2 = np.divide(5 * p * r, denominator, out=np.zeros_like(p), where=denominator > 0)
        threshold = thresholds[f2.argmax()]
        predicted_late = scores["Test"][name].ge(threshold)
        tn, fp, fn, tp = confusion_matrix(test, predicted_late, labels=[0, 1]).ravel()
        records.append({"Model": name, "Cutoff": threshold, "Predicted late": tp + fp,
                        "Correctly predicted late": tp, "Missed late": fn,
                        "False flags": fp, "Correctly on time": tn,
                        "Recall (%)": 100 * tp / (tp + fn),
                        "Precision (%)": 100 * tp / max(tp + fp, 1)})
    return pd.DataFrame(records)


def compare_assignment(path, *, binary_only=False):
    rows, _ = prepare(load_deliveries(path))
    splits, _ = split_by_booking(rows)
    train = splits["Train"]
    features = assigned_features(rows)
    variants = {
        "Booking only": (NUMERIC, CATEGORICAL),
        "Proposed assignment": (NUMERIC + ASSIGNMENT_NUMERIC, CATEGORICAL + ASSIGNMENT_CATEGORICAL),
    }
    scores = {"Validation": {}, "Test": {}}
    with threadpool_limits(limits=4):
        for name, (numeric, categorical) in variants.items():
            preprocessing = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
            ])
            model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
            model.fit(features.loc[train.index], train["is_late"])
            for split, predictions in scores.items():
                frame = splits[split]
                predictions[name] = pd.Series(model.predict_proba(features.loc[frame.index])[:, 1],
                                              index=frame.index)

    if binary_only:
        return classification_results(splits, scores)

    for split, predictions in scores.items():
        print(f"\n{split}")
        print(ranking_metrics(splits[split], predictions).round(4).to_string())

    test = splits["Test"]
    late_total = int(test["is_late"].sum())
    records = []
    ranked_queues = {}
    for name, prediction in scores["Test"].items():
        ranked = test[["delivery_id", "booking_datetime", "branch", "driver_id",
                       "vehicle_type", "is_late"]].assign(risk_score=prediction)
        ranked = ranked.sort_values(["risk_score", "delivery_id"], ascending=[False, True])
        ranked.insert(0, "rank", range(1, len(ranked) + 1))
        ranked_queues[name] = ranked
        for k in (1000, 2000, 3000, 5000):
            top = ranked.head(k)
            late = int(top["is_late"].sum())
            records.append({"Model": name, "Top parcels": len(top), "Late": late,
                            "On time": len(top) - late, "Precision (%)": 100 * late / len(top),
                            "Recall (%)": 100 * late / late_total})
    print(f"\nHeld-out full queue: {len(test):,} parcels; {late_total:,} actual late")
    print(pd.DataFrame(records).round(2).to_string(index=False))
    return ranked_queues


if __name__ == "__main__":
    compare_assignment(Path(__file__).resolve().parents[1] / "data" / "delivery.db")

