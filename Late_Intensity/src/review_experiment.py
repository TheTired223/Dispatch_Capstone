"""Compare matched parcel models with and without historical review features."""
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking
from model_training import proxy_batch_metrics, ranking_metrics


def historical_reviews(path, rows):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        raw = pd.read_sql_query(
            "SELECT feedback_id, delivery_id, rating, feedback_datetime, comment FROM feedback", conn
        )
    raw = raw.drop_duplicates()
    raw = raw.loc[raw["feedback_id"].notna() & ~raw["feedback_id"].duplicated(keep=False)].copy()
    raw["feedback_datetime"] = pd.to_datetime(raw["feedback_datetime"], format="mixed", errors="coerce")
    raw["rating"] = pd.to_numeric(raw["rating"], errors="coerce")

    lookup = rows[["delivery_id", "client_id", "delivery_datetime"]].copy()
    lookup["branch"] = booking_features(rows)["branch"]
    reviews = raw.merge(lookup, on="delivery_id", validate="many_to_one")
    reviews = reviews.loc[
        reviews["rating"].isin([1, 2, 3, 4, 5])
        & reviews["feedback_datetime"].ge(reviews["delivery_datetime"])
    ].copy()
    reviews["low_rating"] = reviews["rating"].le(2).astype(int)
    return reviews


def review_features(rows, reviews):
    """Count reviews and calculate low-rating share in the prior 30 days."""
    parcels = rows[["booking_datetime", "client_id"]].copy()
    parcels["branch"] = booking_features(rows)["branch"]
    features = pd.DataFrame(index=rows.index)
    for key in ["branch", "client_id"]:
        history = {
            group: frame.sort_values("feedback_datetime")
            for group, frame in reviews.groupby(key)
        }
        features[f"{key}_review_count"] = 0
        features[f"{key}_low_rating_share"] = np.nan
        for group, bookings in parcels.groupby(key):
            previous = history.get(group)
            if previous is None:
                continue
            times = previous["feedback_datetime"].to_numpy(dtype="datetime64[ns]")
            booked = bookings["booking_datetime"].to_numpy(dtype="datetime64[ns]")
            left = times.searchsorted(booked - np.timedelta64(30, "D"), side="left")
            right = times.searchsorted(booked, side="left")
            counts = right - left
            cumulative = np.r_[0, previous["low_rating"].to_numpy().cumsum()]
            low = cumulative[right] - cumulative[left]
            shares = np.divide(low, counts, out=np.full(len(counts), np.nan), where=counts > 0)
            features.loc[bookings.index, f"{key}_review_count"] = counts
            features.loc[bookings.index, f"{key}_low_rating_share"] = shares
    return features


def compare(path):
    rows, _ = prepare(load_deliveries(path))
    splits, _ = split_by_booking(rows)
    reviews = historical_reviews(path, rows)
    past = review_features(rows, reviews)
    original = booking_features(rows)
    scores = {name: {} for name in ["Validation", "Test"]}
    train = splits["Train"]
    with threadpool_limits(limits=4):
        for name, features in [
            ("Booking features", original),
            ("Booking features + review history", original.join(past)),
        ]:
            numeric = NUMERIC + [column for column in past if column in features]
            preparation = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ])
            model = make_pipeline(preparation, LogisticRegression(max_iter=1000))
            model.fit(features.loc[train.index], train["is_late"])
            for split in scores:
                scores[split][name] = model.predict_proba(features.loc[splits[split].index])[:, 1]
    print(f"Usable timestamped reviews: {len(reviews):,}")
    for split, predictions in scores.items():
        frame = splits[split]
        coverage = past.loc[frame.index, ["branch_review_count", "client_id_review_count"]].gt(0).mean()
        print(f"\n{split} history coverage: depot {coverage.iloc[0]:.1%}; client {coverage.iloc[1]:.1%}")
        print(ranking_metrics(frame, predictions).round(4).to_string())
        print(proxy_batch_metrics(frame, predictions).round(4).to_string(index=False))


if __name__ == "__main__":
    compare(Path(__file__).resolve().parents[1] / "data" / "delivery.db")


