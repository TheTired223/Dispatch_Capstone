"""Estimate delivery delay in minutes before dispatch handoff."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from assignment_experiment import ASSIGNMENT_CATEGORICAL, ASSIGNMENT_NUMERIC, assigned_features
from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking


def delay_minutes(rows):
    return (
        (rows["delivery_datetime"] - rows["promised_delivery_datetime"])
        .dt.total_seconds().div(60).clip(lower=0)
    )


def pipeline(numeric, categorical, estimator):
    encoder = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return make_pipeline(encoder, estimator)


def evaluate(actual, predictions):
    late = actual.gt(0)
    return pd.DataFrame.from_dict({
        name: {
            "MAE (min)": mean_absolute_error(actual, estimate),
            "RMSE (min)": root_mean_squared_error(actual, estimate),
            "MAE on late parcels (min)": mean_absolute_error(actual[late], estimate[late]),
            "Mean predicted delay (min)": estimate.mean(),
        }
        for name, estimate in predictions.items()
    }, orient="index")


def compare_severity(path):
    rows, _ = prepare(load_deliveries(path))
    splits, _ = split_by_booking(rows)
    train = splits["Train"]
    target = delay_minutes(train)
    late = target.gt(0)
    print("Training minutes late (late parcels only)")
    print(target[late].quantile([.25, .50, .75, .90, .99]).round(2).to_string())
    for split in ("Validation", "Test"):
        actual = delay_minutes(splits[split])
        print(f"{split}: {len(actual):,} parcels; {actual.gt(0).sum():,} late; "
              f"mean delay {actual.mean():.2f} min across all parcels")

    scenarios = [
        ("Booking only", booking_features(rows), NUMERIC, CATEGORICAL),
        ("Proposed assignment", assigned_features(rows), NUMERIC + ASSIGNMENT_NUMERIC,
         CATEGORICAL + ASSIGNMENT_CATEGORICAL),
    ]
    with threadpool_limits(limits=4):
        for scenario, features, numeric, categorical in scenarios:
            x_train = features.loc[train.index]
            direct = pipeline(numeric, categorical, HistGradientBoostingRegressor(
                max_leaf_nodes=15, random_state=42
            )).fit(x_train, target)
            risk = pipeline(numeric, categorical, LogisticRegression(max_iter=1000)).fit(x_train, late)
            severity = pipeline(numeric, categorical, HistGradientBoostingRegressor(
                max_leaf_nodes=15, random_state=42
            )).fit(x_train.loc[late], target[late])
            print(f"\n{scenario}")
            for split in ("Validation", "Test"):
                frame = splits[split]
                actual = delay_minutes(frame)
                inputs = features.loc[frame.index]
                conditional = severity.predict(inputs).clip(min=0)
                predictions = {
                    "Always zero": np.zeros(len(frame)),
                    "Training mean": np.full(len(frame), target.mean()),
                    "Direct boosting": direct.predict(inputs).clip(min=0),
                    "Risk x delay if late": risk.predict_proba(inputs)[:, 1] * conditional,
                }
                metrics = evaluate(actual, predictions)
                print(split)
                print(metrics.round(2).to_string())
                is_late = actual.gt(0)
                conditional_mae = mean_absolute_error(actual[is_late], conditional[is_late])
                constant_mae = mean_absolute_error(
                    actual[is_late], np.full(is_late.sum(), target[late].median())
                )
                print(f"Conditional MAE on actual late parcels: {conditional_mae:.2f} min "
                      f"(training late median baseline: {constant_mae:.2f} min)")
                if split == "Validation":
                    winner = metrics["RMSE (min)"].idxmin()
                    print(f"Lowest validation RMSE: {winner}")


if __name__ == "__main__":
    compare_severity(Path(__file__).resolve().parents[1] / "data" / "delivery.db")

