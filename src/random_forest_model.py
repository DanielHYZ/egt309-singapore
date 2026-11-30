# %% [markdown]
# # Random Forest model for predicting `maintenance_required` (EGT309)
#
# This is a normal Python script split into **cells** with `# %%` markers, so you can run it
# top to bottom (`python random_forest_model.py`) or one cell at a time in VS Code, Spyder or
# PyCharm ("Run Cell"). It is not a notebook, so it satisfies the "no interactive notebook for
# the pipeline" rule.
#
# Cleaning follows the EDA decisions:
# * `vibration` -> `abs(vibration)` (random sign flips)
# * `temperature_missing` indicator column (14% of temperatures are missing)
# * median imputation, fitted on the training split only (inside the Pipeline)
# * stratified split + class weights (only ~20% of rows are positive)
#
# Only the five sensor readings are used as inputs. The derived columns (machine_status,
# anomaly_flag, failure_type, predicted_remaining_life, downtime_risk) reproduce the target
# exactly, i.e. they leak it, so they are left out.
#
# The classes (cells 3-5) are import-safe: `from random_forest_model import
# RandomForestMaintenanceModel` does not retrain anything. The run cells (6-11) only execute
# when the file is run directly.

# %% 1. Imports
import logging
import sqlite3
import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# %% 2. Settings (move these into your shared config file if the group uses one)
RANDOM_STATE = 42
TARGET = "maintenance_required"
SENSOR_FEATURES = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]

# Data source: a CSV file, or a SQLite .db file (then TABLE_NAME is used)
DATA_PATH = "data/proj_machine_readings.csv"
TABLE_NAME = "machine_readings"
USE_CALENDAR_FEATURES = False       # True adds hour and weekday from `timestamp`
TEST_SIZE = 0.2
MODEL_PATH = Path("saved_model/random_forest.joblib")

RF_PARAMS = {                       # fixed settings, not tuned
    "n_estimators": 200,
    "class_weight": "balanced_subsample",   # handles the 80/20 imbalance
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
PARAM_SPACE = {                     # searched by RandomizedSearchCV
    "max_depth": [4, 6, 10, 16],
    "min_samples_leaf": [1, 5, 20, 50],
    "max_features": ["sqrt", 0.6, 1.0],
}
TUNING = {
    "n_iter": 8,                    # random-search candidates
    "cv_folds": 3,
    "scoring": "average_precision", # PR-AUC, suited to imbalanced data
    "sample_size": 30_000,          # tune on a stratified subsample for speed (None = all rows)
}
THRESHOLD_BETA = 1.0                # F-beta used to choose the alert threshold (1.0 = F1)


# %% 3. Cleaning / feature engineering
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless cleaning step (nothing is learned, so there is no leakage).

    abs_columns               : take the absolute value (negative vibration is a sign flip).
    missing_indicator_columns : add ``<col>_missing`` = 1 where the value is NaN.
    calendar_features         : optionally replace ``timestamp`` with ``hour`` and ``weekday``.
    """

    def __init__(self, abs_columns=("vibration",), missing_indicator_columns=("temperature",),
                 calendar_features=False, timestamp_column="timestamp"):
        self.abs_columns = abs_columns
        self.missing_indicator_columns = missing_indicator_columns
        self.calendar_features = calendar_features
        self.timestamp_column = timestamp_column

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.abs_columns:
            X[col] = X[col].abs()
        for col in self.missing_indicator_columns:
            X[f"{col}_missing"] = X[col].isna().astype(int)
        if self.calendar_features:
            ts = pd.to_datetime(X[self.timestamp_column])
            X["hour"] = ts.dt.hour
            X["weekday"] = ts.dt.weekday
            X = X.drop(columns=self.timestamp_column)
        return X


# %% 4. The model: tune -> choose threshold -> fit -> evaluate -> save
class RandomForestMaintenanceModel:
    """Random Forest alert model for predicting ``maintenance_required``."""

    def __init__(self, feature_columns: Optional[List[str]] = None,
                 calendar_features: bool = False, rf_params: Optional[dict] = None,
                 param_space: Optional[dict] = None, tuning: Optional[dict] = None,
                 beta: float = THRESHOLD_BETA, random_state: int = RANDOM_STATE):
        self.calendar_features = calendar_features
        self.feature_columns = list(feature_columns or SENSOR_FEATURES)
        if calendar_features:
            self.feature_columns.append("timestamp")
        self.rf_params = rf_params or RF_PARAMS
        self.param_space = param_space or PARAM_SPACE
        self.tuning = tuning or TUNING
        self.beta = beta
        self.random_state = random_state

        self.pipeline_: Optional[Pipeline] = None
        self.best_params_: Dict = {}
        self.cv_score_: float = float("nan")
        self.threshold_: float = 0.5

    # ---- building blocks ------------------------------------------------- #
    def _build_pipeline(self) -> Pipeline:
        return Pipeline([
            ("features", FeatureBuilder(calendar_features=self.calendar_features)),
            ("impute", SimpleImputer(strategy="median")),   # fitted on training data only
            ("model", RandomForestClassifier(**self.rf_params)),
        ])

    def _select_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise KeyError(f"Columns missing from the data: {missing}")
        return df[self.feature_columns]

    def _tune(self, pipeline: Pipeline, X, y, cv) -> None:
        """Random search on a stratified subsample; stores best params and CV score."""
        sample = self.tuning.get("sample_size")
        if sample and len(X) > sample:
            X, _, y, _ = train_test_split(X, y, train_size=sample, stratify=y,
                                          random_state=self.random_state)
        grid_size = int(np.prod([len(v) for v in self.param_space.values()]))
        search = RandomizedSearchCV(
            pipeline,
            param_distributions={f"model__{k}": v for k, v in self.param_space.items()},
            n_iter=min(self.tuning["n_iter"], grid_size), scoring=self.tuning["scoring"],
            cv=cv, random_state=self.random_state, refit=False)
        search.fit(X, y)
        self.best_params_, self.cv_score_ = search.best_params_, float(search.best_score_)
        logger.info("Best params: %s (CV %s = %.4f)", self.best_params_,
                    self.tuning["scoring"], self.cv_score_)

    def _best_threshold(self, y_true, proba) -> float:
        """Probability cut-off that maximises F-beta."""
        precision, recall, thresholds = precision_recall_curve(y_true, proba)
        p, r = precision[:-1], recall[:-1]
        denom = self.beta ** 2 * p + r
        fbeta = np.divide((1 + self.beta ** 2) * p * r, denom,
                          out=np.zeros_like(denom), where=denom > 0)
        return float(thresholds[int(np.argmax(fbeta))])

    # ---- public API ------------------------------------------------------ #
    def fit(self, df: pd.DataFrame, y) -> "RandomForestMaintenanceModel":
        """Train on a DataFrame that contains the feature columns (extra columns are ignored)."""
        X = self._select_columns(df)
        cv = StratifiedKFold(self.tuning["cv_folds"], shuffle=True, random_state=self.random_state)
        pipeline = self._build_pipeline()

        self._tune(pipeline, X, y, cv)
        pipeline.set_params(**self.best_params_)

        # Threshold from out-of-fold predictions, so the test set is never used for it
        oof = cross_val_predict(clone(pipeline), X, y, cv=cv, method="predict_proba")[:, 1]
        self.threshold_ = self._best_threshold(y, oof)
        logger.info("Alert threshold: %.3f (maximises F%g on out-of-fold predictions)",
                    self.threshold_, self.beta)

        self.pipeline_ = pipeline.fit(X, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability that maintenance is required."""
        return self.pipeline_.predict_proba(self._select_columns(df))[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """0/1 maintenance alert using the tuned threshold."""
        return (self.predict_proba(df) >= self.threshold_).astype(int)

    def evaluate(self, df: pd.DataFrame, y) -> Dict[str, float]:
        """ROC-AUC and PR-AUC (threshold-free) plus precision/recall/F1 at the tuned threshold."""
        proba = self.predict_proba(df)
        pred = (proba >= self.threshold_).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        metrics = {
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "threshold": self.threshold_,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        logger.info("\n%s", classification_report(y, pred, target_names=["no maintenance",
                                                                          "maintenance"],
                                                   zero_division=0))
        return metrics

    def feature_importance(self, df: pd.DataFrame, y, n_repeats: int = 5,
                           sample_size: int = 10_000) -> pd.DataFrame:
        """Permutation importance: drop in PR-AUC when one input column is shuffled."""
        X = self._select_columns(df)
        if len(X) > sample_size:
            X = X.sample(sample_size, random_state=self.random_state)
            y = y.loc[X.index]
        result = permutation_importance(self.pipeline_, X, y, scoring="average_precision",
                                        n_repeats=n_repeats, random_state=self.random_state)
        return (pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                              "std": result.importances_std})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    # ---- persistence ----------------------------------------------------- #
    def save(self, path=MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=MODEL_PATH) -> "RandomForestMaintenanceModel":
        """Load a saved model, also when it was saved from a session that ran this file directly."""
        main = sys.modules["__main__"]
        for cls in (RandomForestMaintenanceModel, FeatureBuilder):
            if not hasattr(main, cls.__name__):
                setattr(main, cls.__name__, cls)
        return joblib.load(path)


# %% 5. Data loading helper
def load_data(source, table: str = TABLE_NAME) -> pd.DataFrame:
    """Read a CSV, or a SQLite database table, into a DataFrame."""
    source = Path(source)
    if source.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        with sqlite3.connect(source) as conn:
            return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
    return pd.read_csv(source)


# %% [markdown]
# ## Run the pipeline
# The cells below only execute when this file is run directly (not when it is imported).

# %% 6. Load the data
if __name__ == "__main__":
    df = load_data(DATA_PATH)
    print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Positive rate: {df[TARGET].mean():.3f}")

# %% 7. Stratified train/test split
if __name__ == "__main__":
    input_cols = SENSOR_FEATURES + (["timestamp"] if USE_CALENDAR_FEATURES else [])
    X_train, X_test, y_train, y_test = train_test_split(
        df[input_cols], df[TARGET], test_size=TEST_SIZE, stratify=df[TARGET],
        random_state=RANDOM_STATE)
    print(f"Train {len(X_train):,} rows | test {len(X_test):,} rows | "
          f"positive rate train {y_train.mean():.3f}, test {y_test.mean():.3f}")

# %% 8. Train: tune hyper-parameters, choose the alert threshold, fit
if __name__ == "__main__":
    model = RandomForestMaintenanceModel(calendar_features=USE_CALENDAR_FEATURES)
    model.fit(X_train, y_train)

# %% 9. Evaluate on the held-out test set
if __name__ == "__main__":
    metrics = model.evaluate(X_test, y_test)
    print(pd.Series(metrics).round(4).to_string())

# %% 10. Which features matter? (permutation importance)
if __name__ == "__main__":
    importance = model.feature_importance(X_test, y_test)
    print(importance.round(4).to_string(index=False))

# %% 11. Save the model
if __name__ == "__main__":
    print(f"Model saved to {model.save()}")
