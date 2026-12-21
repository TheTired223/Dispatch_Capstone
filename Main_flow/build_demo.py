"""Regenerate the synthetic dispatch demo from the historical training partition."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
from src.data_preparation import DataPreparation

sys.path.insert(0, str(ROOT.parent / "Late_Intensity/src"))
from model_training import ModelTraining


def simulate(train, n=100):
    # Preserve relationships within parcel and route groups. Recombine by branch.
    rng = np.random.default_rng(42)
    parcel = ["branch", "parcel_category", "delivery_priority", "parcel_weight_kg",
              "parcel_value_sgd", "is_special_parcel"]
    route = ["recipient_postal_code", "distance_km", "num_stops_on_route",
             "vehicle_type", "driver_experience_months", "is_rookie_driver"]
    pool = train.dropna(subset=parcel + route)
    demo = pool.sample(n, random_state=42)[parcel].reset_index(drop=True)
    routes = [pool.loc[pool.branch.eq(b), route].sample(1, random_state=int(rng.integers(10**8)))
              for b in demo.branch]
    demo = demo.join(pd.concat(routes, ignore_index=True))
    for col in ["distance_km", "parcel_weight_kg", "parcel_value_sgd"]:
        demo[col] = (demo[col] * rng.uniform(.95, 1.05, n)).round(2)
    demo["stops_per_km"] = demo.num_stops_on_route / (demo.distance_km + .1)
    demo["booking_hour"] = rng.choice(train.booking_hour, n)
    demo["booking_dayofweek"] = rng.choice(train.booking_dayofweek, n)
    demo["Parcel"] = [f"ME-{i:03}" for i in range(1, n+1)]
    return demo


def build():
    prep = DataPreparation()
    raw = prep.load_deliveries(ROOT / "data/delivery.db")
    train, val, _ = prep.split_data(prep.clean_data(raw))
    demo = simulate(train)
    report = demo[["Parcel", "branch", "parcel_category", "delivery_priority", "distance_km",
                   "num_stops_on_route", "vehicle_type", "driver_experience_months"]].copy()
    trainer = ModelTraining(prep).fit(train, val)
    for stage, name in trainer.models:
        pred = trainer.predict(demo, stage, name)
        report[f"{stage} {name}"] = pred.flag
        report[f"{stage} {name} rank"] = pred.score.rank(ascending=False, method="min").astype(int)

    late = train.loc[train.is_late.eq(1)]
    promised = pd.to_datetime(raw.drop_duplicates().set_index("delivery_id").promised_delivery_datetime, format="mixed")
    minutes = (late.delivery_datetime - late.delivery_id.map(promised)).dt.total_seconds() / 60
    stage = "After assignment"
    num, cat = prep.feature_sets[stage]
    def fit(estimator, rows, y):
        encoder = prep.create_preprocessor(stage).set_params(columns__sparse_threshold=0)
        return make_pipeline(encoder, estimator).fit(rows[num+cat], y)
    duration = fit(HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=12, random_state=42), late, minutes)
    severe = fit(HistGradientBoostingClassifier(max_leaf_nodes=12, random_state=42), train,
                 minutes.ge(minutes.quantile(.90)).reindex(train.index, fill_value=False))
    report["Minutes"] = duration.predict(demo[num+cat]).round().astype(int)
    report["Severity rank"] = pd.Series(severe.predict_proba(demo[num+cat])[:, 1]).rank(ascending=False, method="min").astype(int)
    report["Severe threshold"] = round(minutes.quantile(.90))
    report.to_csv(ROOT / "demo_predictions.csv", index=False)
    print(report.head(2).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        build()
