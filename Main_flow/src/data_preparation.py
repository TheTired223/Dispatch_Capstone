"""MoveEasy delivery preparation from other_models/eda.ipynb, sections 2, 5.2 and 7.2."""
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BEFORE_NUM = ["distance_km", "parcel_weight_kg", "parcel_value_sgd",
              "booking_hour", "booking_dayofweek", "is_special_parcel"]
BEFORE_CAT = ["branch", "parcel_category", "delivery_priority", "recipient_postal_code"]
FEATURE_SETS = {
    "Before assignment": (BEFORE_NUM, BEFORE_CAT),
    "After assignment": (
        BEFORE_NUM + ["num_stops_on_route", "driver_experience_months", "stops_per_km",
                      "is_rookie_driver"],
        BEFORE_CAT + ["vehicle_type"],
    ),
}


class DataPreparation:
    """Clean MoveEasy deliveries and construct training-fitted preprocessing pipelines."""

    def __init__(self, config=None):
        self.feature_sets = (config or {}).get("feature_sets", FEATURE_SETS)

    @staticmethod
    def load_deliveries(path):
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return pd.read_sql_query("SELECT * FROM deliveries", conn)

    class GroupMedianImputer(BaseEstimator, TransformerMixin):
        """Fill NaNs in `cols` with the median of their group (learned on training data)."""
        def __init__(self, group_col, cols):
            self.group_col = group_col
            self.cols = cols

        def fit(self, X, y=None):
            self.group_medians_ = X.groupby(self.group_col)[self.cols].median()
            self.overall_medians_ = X[self.cols].median()
            return self

        def transform(self, X):
            X = X.copy()
            for c in self.cols:
                X[c] = (X[c].fillna(X[self.group_col].map(self.group_medians_[c]))
                            .fillna(self.overall_medians_[c]))
            return X

    def prepare(self, path):
        """Load historical deliveries, clean them and return chronological partitions."""
        cleaned = self.clean_data(self.load_deliveries(path))
        return self.split_data(cleaned)

    def create_preprocessor(self, stage):
        numeric, categorical = self.feature_sets[stage]
        return self.build_preprocessor(numeric, categorical)

    @staticmethod
    def clean_datetimes(df):
        dt_cols = ['booking_datetime', 'pickup_datetime', 'promised_delivery_datetime', 'delivery_datetime']
        df = df.copy()
        df[dt_cols] = df[dt_cols].apply(pd.to_datetime, format='mixed', errors='coerce')
        valid = ((df['booking_datetime'] <= df['pickup_datetime']) &
                 (df['pickup_datetime'] <= df['delivery_datetime']) &
                 (df['booking_datetime'] <= df['promised_delivery_datetime']))
        return df.loc[valid].copy()

    def clean_data(self, deliveries_df):
        """Keep model inputs, the historical label and fields needed for splitting and auditing."""
        df = self.clean_datetimes(deliveries_df.drop_duplicates())
        if df["delivery_id"].duplicated().any():
            raise ValueError("Conflicting delivery IDs after deduplication")

        df['is_late'] = (df['delivery_datetime'] > df['promised_delivery_datetime']).astype(int)

        typo_fixes = {'cnetral': 'central', 'noth': 'north'}
        df['branch'] = df['branch'].str.strip().str.lower().replace(typo_fixes)

        df['parcel_category'] = (
            df['parcel_category']
            .str.strip()
            .str.lower()
            .str.replace(r'[^a-z]', '', regex=True)
            .replace({
                r'^fragile.*':  'fragile',
                r'^over.*':     'oversized',
                r'^refrig.*':   'refrigerated',
                r'^standard.*': 'standard',
            }, regex=True)
        )

        df['vehicle_type'] = df['vehicle_type'].str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)

        num_cols = ['distance_km', 'parcel_weight_kg', 'parcel_value_sgd', 'num_stops_on_route', 'driver_experience_months']
        df[num_cols] = df[num_cols].apply(pd.to_numeric, errors='coerce')

        df.loc[df['parcel_weight_kg'] <= 0, 'parcel_weight_kg'] = np.nan                  # includes the -1 placeholder
        df.loc[df['parcel_value_sgd'] < 0, 'parcel_value_sgd'] = np.nan
        df.loc[df['num_stops_on_route'] < 1, 'num_stops_on_route'] = np.nan               # a route has at least 1 stop
        df.loc[df['driver_experience_months'] < 0, 'driver_experience_months'] = np.nan
        df = self._engineer_features(df)
        # Actual pickup is used only for historical timeline validation.
        fields = ["delivery_id", "booking_datetime", "delivery_datetime", "is_late"]
        for numeric, categorical in self.feature_sets.values():
            fields.extend(numeric + categorical)
        return df.loc[:, list(dict.fromkeys(fields))].copy()

    @staticmethod
    def _engineer_features(df):
        df['booking_hour']      = df['booking_datetime'].dt.hour
        df['booking_dayofweek'] = df['booking_datetime'].dt.dayofweek
        df['stops_per_km']      = df['num_stops_on_route'] / (df['distance_km'] + 0.1)
        df['is_rookie_driver']  = (df['driver_experience_months'] < 12).astype(float).where(df['driver_experience_months'].notna())
        df['is_special_parcel'] = df['parcel_category'].isin(['refrigerated', 'oversized', 'fragile']).astype(int)
        return df

    @staticmethod
    def split_data(cleaned):
        """Split 80/10/10 by booking time and withhold labels unavailable at each boundary."""
        data = cleaned.sort_values(["booking_datetime", "delivery_id"])
        validation_start = int(len(data) * .8)
        test_start = int(len(data) * .9)
        train = data.iloc[:validation_start]
        validation = data.iloc[validation_start:test_start]
        test = data.iloc[test_start:]
        train = train.loc[train.delivery_datetime.lt(validation.booking_datetime.min())]
        validation = validation.loc[validation.delivery_datetime.lt(test.booking_datetime.min())]
        if train.is_late.nunique() < 2 or validation.empty or test.empty:
            raise ValueError("Need both training classes and nonempty validation and test periods")
        return train, validation, test

    @staticmethod
    def build_preprocessor(numeric, categorical):
        """Fit category medians before applying the column-specific transformers."""
        numbers = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        categories = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ])
        return Pipeline([
            ("group_impute", DataPreparation.GroupMedianImputer("parcel_category", ["parcel_weight_kg", "parcel_value_sgd"])),
            ("columns", ColumnTransformer([
                ("numeric", numbers, numeric),
                ("category", categories, categorical),
            ])),
        ])
