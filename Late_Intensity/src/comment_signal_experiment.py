"""Compare historical sentiment and explicit service-issue features."""
import re
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from comment_experiment import comment_features
from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking
from model_training import proxy_batch_metrics, ranking_metrics
from review_experiment import historical_reviews, review_features

ISSUES = {
    "delay": r"\b(?:late|delays?|delayed|overdue|long wait|behind schedule)\b",
    "damage": r"\b(?:damaged?|broken|crushed|dented|torn|leaking)\b",
    "missing": r"\b(?:missing|lost|never (?:arrived|received|delivered)|wrong address)\b",
    "communication": r"\b(?:no (?:updates?|calls?|notifications?|contact)|unreachable|didn.t call|poor communication)\b",
}


def compare_alternatives(path):
    rows, _ = prepare(load_deliveries(path))
    splits, _ = split_by_booking(rows)
    train = splits["Train"]
    days = train["booking_datetime"].dt.normalize().drop_duplicates().sort_values()
    cutoff = days.iloc[len(days) // 3]
    # Fit the text model on an earlier block, before any booking used to fit the parcel model.
    train = train.loc[train["booking_datetime"].ge(cutoff)]
    reviews = historical_reviews(path, rows)
    comments = reviews.loc[reviews["comment"].fillna("").str.strip().ne("")].sort_values("feedback_datetime")
    early = comments.loc[comments["feedback_datetime"].lt(cutoff)]
    with threadpool_limits(limits=4):
        sentiment = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=20000,
                            sublinear_tf=True),
            LogisticRegression(max_iter=1000),
        )
        sentiment.fit(early["comment"], early["low_rating"])
        negativity = sentiment.predict_proba(comments["comment"])[:, 1:2]
        later = comments["feedback_datetime"].ge(cutoff) & comments["feedback_datetime"].lt(
            splits["Validation"]["booking_datetime"].min().normalize()
        )
        print(f"Comment low-rating prediction on later training comments: "
              f"AP {average_precision_score(comments.loc[later, 'low_rating'], negativity[later.to_numpy(), 0]):.3f}; "
              f"base rate {comments.loc[later, 'low_rating'].mean():.3f}")
        mentions = np.column_stack([
            comments["comment"].str.contains(pattern, flags=re.IGNORECASE, regex=True).to_numpy(dtype=float)
            for pattern in ISSUES.values()
        ])
        original = booking_features(rows)
        ratings = review_features(rows, reviews)
        sentiment_history = comment_features(rows, comments, negativity, "negative")
        issue_history = comment_features(rows, comments, mentions, "issue")
        alternatives = {
            "Booking only": None,
            "Ratings history": ratings,
            "Ratings + learned sentiment": ratings.join(sentiment_history),
            "Ratings + issue mentions": ratings.join(issue_history),
        }
        scores = {"Validation": {}, "Test": {}}
        for name, extra in alternatives.items():
            features = original if extra is None else original.join(extra)
            numeric = NUMERIC + ([] if extra is None else extra.columns.tolist())
            prep = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
            ])
            model = make_pipeline(prep, LogisticRegression(max_iter=1000))
            model.fit(features.loc[train.index], train["is_late"])
            for split, predictions in scores.items():
                predictions[name] = model.predict_proba(features.loc[splits[split].index])[:, 1]
    print(f"Sentiment fit on {len(early):,} comments submitted before {cutoff.date()}")
    print(f"Each parcel model fit on the same {len(train):,} later training parcels")
    print("Issue mentions:", dict(zip(ISSUES, mentions.sum(axis=0).astype(int))))
    for split, predictions in scores.items():
        frame = splits[split]
        print(f"\n{split}")
        print(ranking_metrics(frame, predictions).round(4).to_string())
        print(proxy_batch_metrics(frame, predictions).round(4).to_string(index=False))


if __name__ == "__main__":
    compare_alternatives(Path(__file__).resolve().parents[1] / "data" / "delivery.db")

