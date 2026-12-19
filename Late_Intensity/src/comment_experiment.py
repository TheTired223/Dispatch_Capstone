"""Evaluate historical comment features for pre-assignment risk."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking
from model_training import proxy_batch_metrics, ranking_metrics
from review_experiment import historical_reviews, review_features


def comment_features(rows, reviews, vectors, prefix):
    """Average comment vectors over the preceding 30 days by depot and client."""
    keys = rows[["booking_datetime", "client_id"]].copy()
    keys["branch"] = booking_features(rows)["branch"]
    result = {}
    for key in ("branch", "client_id"):
        averages = np.zeros((len(rows), vectors.shape[1]))
        histories = reviews.groupby(key).indices
        for group, positions in keys.groupby(key).indices.items():
            history = histories.get(group)
            if history is None:
                continue
            times = reviews["feedback_datetime"].iloc[history].to_numpy(dtype="datetime64[ns]")
            booked = keys["booking_datetime"].iloc[positions].to_numpy(dtype="datetime64[ns]")
            start = times.searchsorted(booked - np.timedelta64(30, "D"))
            end = times.searchsorted(booked, side="left")
            cumulative = np.vstack([np.zeros(vectors.shape[1]), vectors[history].cumsum(axis=0)])
            averages[positions] = (cumulative[end] - cumulative[start]) / np.maximum(end - start, 1)[:, None]
        result.update({f"{prefix}_{key}_{i}": column for i, column in enumerate(averages.T)})
    return pd.DataFrame(result, index=rows.index)


def compare_comments(path):
    rows, _ = prepare(load_deliveries(path))
    splits, _ = split_by_booking(rows)
    train = splits["Train"]
    validation_start = splits["Validation"]["booking_datetime"].min().normalize()
    reviews = historical_reviews(path, rows)
    original = booking_features(rows)
    ratings = review_features(rows, reviews)
    comments = reviews.loc[reviews["comment"].fillna("").str.strip().ne("")].sort_values("feedback_datetime")
    fit_mask = comments["feedback_datetime"].lt(validation_start).to_numpy()
    vectorizer = CountVectorizer(stop_words="english", min_df=5, max_features=2000, ngram_range=(1, 2))
    vectorizer.fit(comments.loc[fit_mask, "comment"])
    counts = vectorizer.transform(comments["comment"])
    has_terms = np.asarray(counts.getnnz(axis=1) > 0)
    print(f"Usable comments: {len(comments):,}; dated before validation: {fit_mask.sum():,}")
    print(f"Training vocabulary: {len(vectorizer.vocabulary_):,} terms")
    with threadpool_limits(limits=4):
        bow = make_pipeline(TfidfTransformer(), TruncatedSVD(n_components=20, random_state=42))
        bow.fit(counts[fit_mask])
        lda = LatentDirichletAllocation(n_components=8, learning_method="batch", max_iter=10, random_state=42)
        lda.fit(counts[fit_mask & has_terms])
        topics = lda.transform(counts)
        terms = vectorizer.get_feature_names_out()
        for i, weights in enumerate(lda.components_, 1):
            print(f"Topic {i}: " + ", ".join(terms[weights.argsort()[-5:][::-1]]))
        extras = {
            "Booking only": None,
            "Ratings history": ratings,
            "Ratings + bag of words": ratings.join(
                comment_features(rows, comments.loc[has_terms], bow.transform(counts[has_terms]), "bow")
            ),
            "Ratings + LDA topics": ratings.join(
                comment_features(rows, comments.loc[has_terms], topics[has_terms], "lda")
            ),
        }
        scores = {"Validation": {}, "Test": {}}
        for name, extra in extras.items():
            features = original if extra is None else original.join(extra)
            nums = NUMERIC + ([] if extra is None else extra.columns.tolist())
            prep = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), nums),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ])
            model = make_pipeline(prep, LogisticRegression(max_iter=1000))
            model.fit(features.loc[train.index], train["is_late"])
            for split in scores:
                scores[split][name] = model.predict_proba(features.loc[splits[split].index])[:, 1]
    for split, predictions in scores.items():
        frame = splits[split]
        print(f"\n{split}")
        print(ranking_metrics(frame, predictions).round(4).to_string())
        print(proxy_batch_metrics(frame, predictions).round(4).to_string(index=False))


if __name__ == "__main__":
    compare_comments(Path(__file__).resolve().parents[1] / "data" / "delivery.db")

