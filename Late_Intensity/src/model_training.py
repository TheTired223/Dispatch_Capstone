"""Compare risk models and estimate recall for proxy assignment batches."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_preparation import CATEGORICAL, NUMERIC, booking_features

RULE = "Shortest promise window"


def fit_models(train):
    x_train = booking_features(train)
    models = {}
    for name, classifier in [
        ("Logistic regression", LogisticRegression(max_iter=1000)),
        ("Weighted logistic regression", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ("Histogram gradient boosting", HistGradientBoostingClassifier(random_state=42)),
    ]:
        preparation = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])
        models[name] = make_pipeline(preparation, classifier).fit(x_train, train["is_late"])
    return models


def risk_scores(frame, models):
    features = booking_features(frame)
    scores = {RULE: -features["promise_window_hours"]}
    scores.update({name: model.predict_proba(features)[:, 1] for name, model in models.items()})
    return scores


def ranking_metrics(frame, scores):
    return pd.DataFrame.from_dict({
        name: {"Average precision": average_precision_score(frame["is_late"], values),
               "ROC AUC": roc_auc_score(frame["is_late"], values)}
        for name, values in scores.items()
    }, orient="index").sort_values("Average precision", ascending=False)


def proxy_batch_metrics(frame, scores, fractions=(0.05, 0.10, 0.20, 0.30)):
    """Rank within branch and booking date as a proxy for an assignment batch."""
    base = frame[["delivery_id", "is_late"]].copy()
    base["branch"] = booking_features(frame)["branch"]
    base["day"] = frame["booking_datetime"].dt.normalize()
    actual_late = int(base["is_late"].sum())
    results = []
    for name, values in scores.items():
        ranked = base.assign(score=values).sort_values(
            ["score", "delivery_id"], ascending=[False, True]
        )
        grouped = ranked.groupby(["branch", "day"])
        rank = grouped.cumcount()
        size = grouped["is_late"].transform("size")
        for fraction in fractions:
            chosen = ranked.loc[rank.lt(np.ceil(size * fraction))]
            caught = int(chosen["is_late"].sum())
            results.append({
                "Method": name,
                "Batch fraction": fraction,
                "Prioritised": len(chosen),
                "Actual fraction prioritised": len(chosen) / len(base),
                "Late caught": caught,
                "Actual late": actual_late,
                "Recall": caught / actual_late,
                "Precision": caught / len(chosen),
            })
    return pd.DataFrame(results)

