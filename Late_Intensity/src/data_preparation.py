"""Prepare historical outcomes and booking-time parcel features."""
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

TIMES = ["booking_datetime", "promised_delivery_datetime", "delivery_datetime"]
NUMERIC = ["parcel_weight_kg", "log_value", "promise_window_hours",
           "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
CATEGORICAL = ["branch", "parcel_category", "delivery_priority", "payment_method"]
FEATURES = NUMERIC + CATEGORICAL


def load_deliveries(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return pd.read_sql_query("SELECT * FROM deliveries", conn)


def prepare(raw):
    unique = raw.drop_duplicates()
    valid_ids = unique["delivery_id"].notna() & ~unique["delivery_id"].duplicated(keep=False)
    rows = unique.loc[valid_ids].copy()
    for column in TIMES:
        rows[column] = pd.to_datetime(rows[column], format="mixed", errors="coerce")

    booked, promised, delivered = (rows[column] for column in TIMES)
    valid_promise = booked.notna() & promised.ge(booked)
    valid_completion = delivered.notna() & delivered.ge(booked)
    audit = pd.Series({
        "Raw rows": len(raw),
        "Exact duplicates removed": len(raw) - len(unique),
        "Rows with missing or conflicting ID removed": (~valid_ids).sum(),
        "Missing or invalid booking/promise": (~valid_promise).sum(),
        "Missing or unparseable completion": delivered.isna().sum(),
        "Completion before booking": delivered.lt(booked).sum(),
        "Eligible rows": (valid_promise & valid_completion).sum(),
    })
    rows = rows.loc[valid_promise & valid_completion].copy()
    rows["is_late"] = rows["delivery_datetime"].gt(rows["promised_delivery_datetime"]).astype(int)
    return rows, audit


def booking_features(rows):
    features = pd.DataFrame(index=rows.index)
    aliases = {"branch": {"cnetral": "central", "noth": "north"},
               "parcel_category": {"over-sized": "oversized", "refrig.": "refrigerated"}}
    for column in CATEGORICAL:
        values = rows[column].astype("string").str.strip().str.lower()
        features[column] = values.mask(values.eq("")).replace(aliases.get(column, {})).fillna("missing")

    for column in ["parcel_weight_kg", "parcel_value_sgd"]:
        values = pd.to_numeric(rows[column], errors="coerce")
        features[column] = values.where(values.ge(0) & np.isfinite(values))
    features["log_value"] = np.log1p(features.pop("parcel_value_sgd"))
    booking = rows["booking_datetime"]
    features["promise_window_hours"] = (
        rows["promised_delivery_datetime"] - booking
    ).dt.total_seconds() / 3600
    for name, value, period in [
        ("hour", booking.dt.hour + booking.dt.minute / 60, 24),
        ("weekday", booking.dt.dayofweek, 7),
    ]:
        angle = 2 * np.pi * value / period
        features[f"{name}_sin"] = np.sin(angle)
        features[f"{name}_cos"] = np.cos(angle)
    return features[FEATURES]


def split_by_booking(rows):
    day = rows["booking_datetime"].dt.normalize()
    days = day.drop_duplicates().sort_values().tolist()
    validation_start = days[int(len(days) * 0.70)]
    test_start = days[int(len(days) * 0.85)]
    before_validation = day.lt(validation_start)
    validation_period = day.ge(validation_start) & day.lt(test_start)
    known_at_validation = rows["delivery_datetime"].lt(validation_start)
    known_at_test = rows["delivery_datetime"].lt(test_start)
    splits = {
        "Train": rows.loc[before_validation & known_at_validation],
        "Validation": rows.loc[validation_period & known_at_test],
        "Test": rows.loc[day.ge(test_start)],
    }
    withheld = (before_validation & ~known_at_validation).sum()
    withheld += (validation_period & ~known_at_test).sum()
    return splits, withheld

