"""Baseline training, hyperparameter search, and evaluation for late-delivery models."""
import ast
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

try:  # Supports both `import src.model_training` and running from the src folder.
    from .data_preparation import DataPreparation
except ImportError:  # pragma: no cover - exercised when src is on sys.path
    from data_preparation import DataPreparation

def build_models(weight):
    """Fixed settings for reproducing the existing demo and severity analysis."""

    models = {
        "XGBoost": XGBClassifier(n_estimators=696, max_depth=3, learning_rate=.02633,
            min_child_weight=17, subsample=.6988, colsample_bytree=.6688, gamma=4.715,
            reg_lambda=.322, scale_pos_weight=weight, tree_method="hist", n_jobs=2, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=25,
                                                n_jobs=2, random_state=42),
    }
    return models


class ModelTraining:
    """Train and compare baseline and tuned models for both dispatch feature stages.

    Parameters
    ----------
    data_preparation:
        The project preparation object. Its feature sets and preprocessing pipeline
        are used directly so this class does not duplicate feature preparation.
    config:
        Optional overrides for CV folds, randomized-search iterations, worker count,
        workload fraction, and output path.
    """

    def __init__(self, data_preparation=None, config=None):
        self.data_preparation = data_preparation or DataPreparation()
        self.config = {
            "cv_splits": 2,
            "random_search_iterations": 2,
            "n_jobs": 2,
            "workload_fraction": 0.40,
            "results_path": None,
        }
        if config:
            self.config.update(config)
        self.best_models_ = {}
        self.tuning_results_ = None

    @property
    def feature_sets(self):
        """Feature groups defined by :class:`DataPreparation`."""
        return self.data_preparation.feature_sets

    def _model_specs(self, y_train):
        """Return fresh baseline estimators and search spaces for this training set."""
        late_count = int((y_train == 1).sum())
        on_time_count = int((y_train == 0).sum())
        if late_count == 0 or on_time_count == 0:
            raise ValueError("Training data must contain both late and on-time deliveries")
        positive_weight = on_time_count / late_count

        specs = {
            "Logistic regression": (
                LogisticRegression(class_weight="balanced", max_iter=1000),
                {"classifier__C": [.01, .1, 1, 10]},
            ),
            "Random Forest": (
                RandomForestClassifier(
                    class_weight="balanced", random_state=42, n_jobs=1
                ),
                {
                    "classifier__n_estimators": [100, 200],
                    "classifier__min_samples_leaf": [10, 25],
                    "classifier__max_features": ["sqrt", .8],
                },
            ),
            "XGBoost": (
                XGBClassifier(
                    scale_pos_weight=positive_weight,
                    tree_method="hist",
                    n_jobs=1,
                    random_state=42,
                ),
                {
                    "classifier__n_estimators": [300, 600],
                    "classifier__max_depth": [3, 4],
                    "classifier__learning_rate": [.03, .06],
                },
            ),
        }
        return specs

    @staticmethod
    def _validate_splits(train, validation, test=None):
        for name, frame in (("train", train), ("validation", validation)):
            if frame.empty:
                raise ValueError(f"{name} split is empty")
            if frame["is_late"].nunique() < 2:
                raise ValueError(f"{name} split must contain both target classes")
        if test is not None:
            if test.empty:
                raise ValueError("test split is empty")
            if test["is_late"].nunique() < 2:
                raise ValueError("test split must contain both target classes")

    def _pipeline(self, stage, classifier):
        return Pipeline([
            ("preprocessor", self.data_preparation.create_preprocessor(stage)),
            ("classifier", classifier),
        ])

    def train_baseline_models(self, train, validation, progress=True):
        """Fit untuned models on train and report validation average precision.

        Returns a pair of dictionaries/DataFrame: fitted baseline pipelines keyed by
        ``(stage, model_name)`` and validation metrics.
        """
        self._validate_splits(train, validation)
        models = {}
        records = []
        specs = self._model_specs(train["is_late"])

        with threadpool_limits(limits=1):
            for stage, (numeric, categorical) in self.feature_sets.items():
                fields = numeric + categorical
                for name, (estimator, _) in specs.items():
                    if progress:
                        print(f"Fitting baseline {name} ({stage})...", flush=True)
                    model = self._pipeline(stage, clone(estimator))
                    model.fit(train[fields], train["is_late"])
                    score = model.predict_proba(validation[fields])[:, 1]
                    models[(stage, name)] = model
                    records.append({
                        "Stage": stage,
                        "Model": name,
                        "Validation PR AUC": average_precision_score(
                            validation["is_late"], score
                        ),
                    })
                    if progress:
                        print(f"Finished baseline {name} ({stage})", flush=True)
        results = pd.DataFrame(records).sort_values(
            ["Stage", "Validation PR AUC"], ascending=[True, False]
        )
        return models, results

    def tune_models(self, train, progress=True):
        """Tune each model with chronological CV using training rows only.

        Logistic regression exhaustively checks its four ``C`` values. The tree
        models use randomized search. The fitted best estimators are stored on
        ``best_models_`` and returned with a table of CV scores and parameters.
        """
        if train.empty or train["is_late"].nunique() < 2:
            raise ValueError("Training data must contain both target classes")
        folds = int(self.config["cv_splits"])
        if folds < 2:
            raise ValueError("cv_splits must be at least 2")

        self.best_models_ = {}
        records = []
        specs = self._model_specs(train["is_late"])
        # Only use outcomes available when the next booking period begins.
        splitter = []
        for earlier, later in TimeSeriesSplit(n_splits=folds).split(train):
            start = train.iloc[later].booking_datetime.min()
            known = train.iloc[earlier].delivery_datetime.lt(start).to_numpy()
            splitter.append((earlier[known], later))
        n_jobs = int(self.config["n_jobs"])
        n_iter = int(self.config["random_search_iterations"])
        if n_jobs < 1 or n_iter < 1:
            raise ValueError("n_jobs and random_search_iterations must be positive")

        with threadpool_limits(limits=1):
            for stage, (numeric, categorical) in self.feature_sets.items():
                fields = numeric + categorical
                for name, (estimator, param_grid) in specs.items():
                    is_logistic = name == "Logistic regression"
                    search_name = "GridSearchCV" if is_logistic else "RandomizedSearchCV"
                    if progress:
                        print(f"Tuning {name} ({stage}) with {search_name}...")

                    pipeline = self._pipeline(stage, estimator)
                    search_args = {
                        "cv": splitter,
                        "scoring": "average_precision",
                        "n_jobs": n_jobs,
                        "pre_dispatch": n_jobs,
                        "refit": True,
                    }
                    if is_logistic:
                        search = GridSearchCV(pipeline, param_grid, **search_args)
                    else:
                        search = RandomizedSearchCV(
                            pipeline,
                            param_grid,
                            n_iter=n_iter,
                            random_state=42,
                            **search_args,
                        )
                    search.fit(train[fields], train["is_late"])
                    self.best_models_[(stage, name)] = search.best_estimator_
                    records.append({
                        "Stage": stage,
                        "Model": name,
                        "Features": fields,
                        "Search": search_name,
                        "CV average precision": search.best_score_,
                        "Best parameters": search.best_params_,
                    })
                    if progress:
                        print(
                            f"Finished {name} ({stage}); best CV average "
                            f"precision: {search.best_score_:.4f}"
                        )

        self.tuning_results_ = pd.DataFrame(records)
        results_path = self.config.get("results_path")
        if results_path:
            output_path = Path(results_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self.tuning_results_.to_csv(output_path, index=False)
        return self.best_models_, self.tuning_results_

    def fit_models_with_saved_params(self, train, tuning_results, progress=True):
        """Fit train-only models using a saved tuning-results table.

        ``tuning_results`` can be the DataFrame returned by :meth:`tune_models` or
        a DataFrame loaded from the project's ``tuning_results.csv``. Search is
        skipped; each estimator is configured with the recorded best parameters
        and fitted once on the training split.
        """
        if train.empty or train["is_late"].nunique() < 2:
            raise ValueError("Training data must contain both target classes")
        required = {"Stage", "Model", "Best parameters"}
        missing = required.difference(tuning_results.columns)
        if missing:
            raise ValueError(
                "Saved tuning results are missing required columns: "
                + ", ".join(sorted(missing))
            )

        specs = self._model_specs(train["is_late"])
        saved = {
            (row["Stage"], row["Model"]): row["Best parameters"]
            for _, row in tuning_results.iterrows()
        }
        if "Features" in tuning_results.columns:
            saved_features = {
                (row["Stage"], row["Model"]): row["Features"]
                for _, row in tuning_results.iterrows()
            }
        else:
            saved_features = None
            warnings.warn(
                "Saved tuning results do not record the feature columns. "
                "Run with --tune to verify parameters against the current feature sets.",
                RuntimeWarning,
            )
        self.best_models_ = {}

        with threadpool_limits(limits=1):
            for stage, (numeric, categorical) in self.feature_sets.items():
                fields = numeric + categorical
                for name, (estimator, _) in specs.items():
                    key = (stage, name)
                    if key not in saved:
                        raise ValueError(
                            f"No saved parameters for {stage} / {name}. "
                            "Run with --tune to create current tuning results."
                        )
                    if saved_features is not None:
                        recorded_features = saved_features[key]
                        if isinstance(recorded_features, str):
                            try:
                                recorded_features = ast.literal_eval(recorded_features)
                            except (ValueError, SyntaxError) as error:
                                raise ValueError(
                                    f"Could not parse saved feature columns for {stage} / {name}"
                                ) from error
                        if list(recorded_features) != fields:
                            raise ValueError(
                                f"Saved tuning features do not match current features for "
                                f"{stage} / {name}. Run with --tune to retune this setup."
                            )
                    params = saved[key]
                    if isinstance(params, str):
                        try:
                            params = ast.literal_eval(params)
                        except (ValueError, SyntaxError) as error:
                            raise ValueError(
                                f"Could not parse saved parameters for {stage} / {name}"
                            ) from error
                    if not isinstance(params, dict):
                        raise ValueError(
                            f"Saved parameters for {stage} / {name} must be a dictionary"
                        )
                    model = self._pipeline(stage, clone(estimator))
                    model.set_params(**params)
                    model.fit(train[fields], train["is_late"])
                    self.best_models_[key] = model
                    if progress:
                        print(f"Fitted {name} ({stage}) from saved parameters")

        self.tuning_results_ = tuning_results.loc[tuning_results["Model"].isin(specs)].copy()
        return self.best_models_

    def evaluate_models(self, models, validation, test):
        """Evaluate supplied fitted models; derive each test threshold from validation."""
        for name, frame in (("validation", validation), ("test", test)):
            if frame.empty:
                raise ValueError(f"{name} split is empty")
            if frame["is_late"].nunique() < 2:
                raise ValueError(f"{name} split must contain both target classes")
        fraction = float(self.config["workload_fraction"])
        if not 0 < fraction < 1:
            raise ValueError("workload_fraction must be between 0 and 1")
        threshold_quantile = 1 - fraction
        records = []
        for (stage, name), model in models.items():
            numeric, categorical = self.feature_sets[stage]
            fields = numeric + categorical
            val_score = model.predict_proba(validation[fields])[:, 1]
            test_score = model.predict_proba(test[fields])[:, 1]
            threshold = np.quantile(val_score, threshold_quantile)
            flag = test_score >= threshold
            records.append({
                "Stage": stage,
                "Model": name,
                "Status": "Evaluated",
                "Validation PR AUC": average_precision_score(
                    validation["is_late"], val_score
                ),
                "Test PR AUC": average_precision_score(test["is_late"], test_score),
                "Test precision": precision_score(
                    test["is_late"], flag, zero_division=0
                ),
                "Test recall": recall_score(test["is_late"], flag, zero_division=0),
                "Threshold": threshold,
                "Test flagged": int(flag.sum()),
            })
        return pd.DataFrame(records).sort_values(
            ["Stage", "Test PR AUC"], ascending=[True, False]
        )

    def run(self, train, validation, test, progress=True):
        """Run baseline comparison, tuning, and final evaluation.

        The test split is only used for scoring, never for fitting or tuning.
        Returns a dictionary containing baseline models/results and tuned
        models/search results/evaluation results.
        """
        self._validate_splits(train, validation, test)
        baseline_models, baseline_results = self.train_baseline_models(train, validation, progress=progress)
        best_models, tuning_results = self.tune_models(train, progress=progress)
        tuned_results = self.evaluate_models(best_models, validation, test)
        return {
            "baseline_models": baseline_models,
            "baseline_results": baseline_results,
            "best_models": best_models,
            "tuning_results": tuning_results,
            "tuned_results": tuned_results,
        }
