"""Evaluate additional features for late-delivery classification."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from assignment_experiment import (ASSIGNMENT_CATEGORICAL, ASSIGNMENT_NUMERIC,
                                   assigned_features, classification_results)
from data_preparation import CATEGORICAL, NUMERIC, booking_features, load_deliveries, prepare, split_by_booking


def prior_outcomes(rows, groups):
    """Count completed deliveries and compute a late rate over the prior 30 days."""
    values = pd.DataFrame(index=rows.index)
    completed = rows.sort_values("delivery_datetime")
    for key in groups:
        counts = pd.Series(0, index=rows.index)
        rates = pd.Series(np.nan, index=rows.index)
        history = completed.groupby(groups[key]).indices
        for label, bookings in rows.groupby(groups[key]):
            past = completed.iloc[history[label]]
            times = past["delivery_datetime"].to_numpy(dtype="datetime64[ns]")
            booked = bookings["booking_datetime"].to_numpy(dtype="datetime64[ns]")
            left = times.searchsorted(booked - np.timedelta64(30, "D"))
            right = times.searchsorted(booked, side="left")
            n = right - left
            cumulative = np.r_[0, past["is_late"].to_numpy().cumsum()]
            late = cumulative[right] - cumulative[left]
            counts.loc[bookings.index] = n
            rates.loc[bookings.index] = np.divide(late, n, out=np.full(len(n), np.nan), where=n > 0)
        values[f"{key}_past_volume"] = np.log1p(counts)
        values[f"{key}_past_late_rate"] = rates
    return values


def workload_features(rows, branch, raw):
    """Compute features from the booking stream and recorded promise."""
    arrivals = raw.drop_duplicates()
    valid_id = arrivals["delivery_id"].notna() & ~arrivals["delivery_id"].duplicated(keep=False)
    arrivals = arrivals.loc[valid_id, ["booking_datetime", "branch"]].copy()
    arrivals["booking_datetime"] = pd.to_datetime(arrivals["booking_datetime"], format="mixed", errors="coerce")
    depot = arrivals["branch"].astype("string").str.strip().str.lower()
    arrivals["branch"] = depot.replace({"cnetral": "central", "noth": "north", "": "missing"}).fillna("missing")
    by_depot = arrivals.dropna(subset=["booking_datetime"]).groupby("branch")["booking_datetime"]
    booked = rows["booking_datetime"]
    promised = rows["promised_delivery_datetime"]
    result = pd.DataFrame(index=rows.index)
    for name, positions in rows.groupby(branch).indices.items():
        times = booked.iloc[positions].to_numpy(dtype="datetime64[ns]")
        ordered = np.sort(by_depot.get_group(name).to_numpy(dtype="datetime64[ns]"))
        end = ordered.searchsorted(times, side="left")
        for hours in (1, 24):
            start = ordered.searchsorted(times - np.timedelta64(hours, "h"), side="left")
            result.loc[booked.index[positions], f"depot_bookings_prior_{hours}h"] = np.log1p(end - start)
    angle = 2 * np.pi * (promised.dt.hour + promised.dt.minute / 60) / 24
    result["promise_hour_sin"] = np.sin(angle)
    result["promise_hour_cos"] = np.cos(angle)
    result["promise_on_weekend"] = promised.dt.dayofweek.ge(5).astype(int)
    result["promise_crosses_day"] = promised.dt.normalize().ne(booked.dt.normalize()).astype(int)
    return result


def compare_features(path, *, booking_only=False, workload=False):
    raw = load_deliveries(path)
    rows, _ = prepare(raw)
    splits, _ = split_by_booking(rows)
    if booking_only:
        features = booking_features(rows)
        variants = [
            ("Logistic regression", NUMERIC, CATEGORICAL, LogisticRegression(max_iter=1000)),
            ("Histogram gradient boosting", NUMERIC, CATEGORICAL,
             HistGradientBoostingClassifier(max_leaf_nodes=15, random_state=42)),
            ("Random Forest", NUMERIC, CATEGORICAL,
             RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=20,
                                    n_jobs=4, random_state=42)),
            ("XGBoost", NUMERIC, CATEGORICAL,
             XGBClassifier(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.9,
                           colsample_bytree=0.9, tree_method="hist", eval_metric="logloss",
                           n_jobs=4, random_state=42)),
        ]
    else:
        features = assigned_features(rows)
        features["postal_sector"] = rows["recipient_postal_code"].astype("string").str.strip()
        features["postal_sector"] = features["postal_sector"].where(
            features["postal_sector"].str.fullmatch(r"[0-9]{2}", na=False), "missing"
        )
        groups = features[["branch", "postal_sector", "driver_id"]].replace("missing", np.nan)
        histories = prior_outcomes(rows, groups)
        features = features.join(histories)
        features["stops_per_km"] = features["num_stops_on_route"] / features["distance_km"].where(
            features["distance_km"].ge(1)
        )
        features["km_per_promise_hour"] = features["distance_km"] / features["promise_window_hours"].clip(lower=1)
        enhanced_booking_num = NUMERIC + [c for c in histories if not c.startswith("driver_id_")]
        enhanced_assignment_num = NUMERIC + ASSIGNMENT_NUMERIC + histories.columns.tolist() + [
            "stops_per_km", "km_per_promise_hour"
        ]
        booking_cat = CATEGORICAL + ["postal_sector"]
        assignment_cat = booking_cat + ASSIGNMENT_CATEGORICAL
        variants = [
            ("Booking baseline", NUMERIC, CATEGORICAL, LogisticRegression(max_iter=1000)),
            ("Booking + history", enhanced_booking_num, booking_cat, LogisticRegression(max_iter=1000)),
            ("Booking + history, boosted", enhanced_booking_num, booking_cat,
             HistGradientBoostingClassifier(max_leaf_nodes=15, random_state=42)),
            ("Assignment baseline", NUMERIC + ASSIGNMENT_NUMERIC, CATEGORICAL + ASSIGNMENT_CATEGORICAL,
             LogisticRegression(max_iter=1000)),
            ("Assignment + history and route", enhanced_assignment_num, assignment_cat,
             LogisticRegression(max_iter=1000)),
            ("Assignment + history and route, boosted", enhanced_assignment_num, assignment_cat,
             HistGradientBoostingClassifier(max_leaf_nodes=15, random_state=42)),
        ]
        for label, numeric, categorical in [
            ("Booking + history", enhanced_booking_num, booking_cat),
            ("Assignment + history and route", enhanced_assignment_num, assignment_cat),
        ]:
            variants.extend([
                (f"{label}, Random Forest", numeric, categorical,
                 RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=20,
                                        n_jobs=4, random_state=42)),
                (f"{label}, XGBoost", numeric, categorical,
                 XGBClassifier(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.9,
                               colsample_bytree=0.9, tree_method="hist", eval_metric="logloss",
                               n_jobs=4, random_state=42)),
            ])
    if workload:
        if booking_only:
            raise ValueError("The workload comparison includes both scoring points.")
        extra = workload_features(rows, features["branch"], raw)
        features = features.join(extra)
        features["stops_per_promise_hour"] = features["num_stops_on_route"] / features[
            "promise_window_hours"
        ].clip(lower=1)
        extra_names = extra.columns.tolist()
        variants = [item for item in variants if item[0] in {
            "Booking baseline", "Booking + history", "Assignment + history and route"
        }]
        variants.extend([
            ("Booking + workload and timing", NUMERIC + extra_names, CATEGORICAL,
             LogisticRegression(max_iter=1000)),
            ("Booking + history, workload and timing", enhanced_booking_num + extra_names, booking_cat,
             LogisticRegression(max_iter=1000)),
            ("Assignment + workload and timing",
             enhanced_assignment_num + extra_names + ["stops_per_promise_hour"], assignment_cat,
             LogisticRegression(max_iter=1000)),
        ])
    train = splits["Train"]
    scores = {"Validation": {}, "Test": {}}
    with threadpool_limits(limits=4):
        for name, numeric, categorical, classifier in variants:
            prep = ColumnTransformer([
                ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                          StandardScaler()), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ])
            model = make_pipeline(prep, classifier).fit(features.loc[train.index], train["is_late"])
            for split, predictions in scores.items():
                frame = splits[split]
                predictions[name] = pd.Series(model.predict_proba(features.loc[frame.index])[:, 1],
                                              index=frame.index)
    report = classification_results(splits, scores)
    y_val = splits["Validation"]["is_late"]
    f2 = []
    for name, cutoff in zip(report["Model"], report["Cutoff"]):
        flagged = scores["Validation"][name].ge(cutoff)
        tp = y_val[flagged].sum()
        f2.append(5 * tp / (4 * y_val.sum() + flagged.sum()))
    report.insert(1, "Validation F2", f2)

    if booking_only:
        return report

    # Hold the validation alert rate near that of the previous assignment model.
    reference = "Assignment + history and route" if workload else "Assignment baseline"
    baseline_cutoff = report.set_index("Model").at[reference, "Cutoff"]
    flag_rate = scores["Validation"][reference].ge(baseline_cutoff).mean()
    matched = []
    y_test = splits["Test"]["is_late"]
    for name, validation in scores["Validation"].items():
        cutoff = validation.quantile(1 - flag_rate, interpolation="higher")
        flagged = scores["Test"][name].ge(cutoff)
        tp = y_test[flagged].sum()
        matched.append({"Model": name, "Predicted late": flagged.sum(), "Correctly predicted late": tp,
                        "False flags": flagged.sum() - tp, "Recall (%)": 100 * tp / y_test.sum()})
    print("Validation F2 cutoff for each model")
    print(report.drop(columns="Correctly on time").round(4).to_string(index=False))
    print(f"\nCutoffs targeting {flag_rate:.1%} flagged on validation")
    print(pd.DataFrame(matched).round(2).to_string(index=False))


if __name__ == "__main__":
    compare_features(Path(__file__).resolve().parents[1] / "data" / "delivery.db")

