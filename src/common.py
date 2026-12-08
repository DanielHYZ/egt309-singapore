"""
Shared code for all three models (EGT309 Project 1).

Every model file imports from here instead of keeping its own copy, so loading,
cleaning, splitting, the alert threshold and the metrics are identical for
Random Forest, Gradient Boosting and Decision Tree. That makes the results
table a fair comparison: same rows, same cleaning, same scoring.

Contents
--------
CONFIG           the settings from config.yaml, loaded once when this file is imported
load_config      read config.yaml (paths, seed, test size, each model's grid)
resolve          turn a path from config.yaml into a full path from the repo root
load_data        read the CSV (or a SQLite table) into a DataFrame
FeatureBuilder   cleaning step used as the first step of every Pipeline
split_data       one stratified train/test split, same seed for every model
make_folds       the cross-validation folds used for tuning, same type for every model
best_threshold   probability cut-off that maximises F-beta
compute_metrics  PR-AUC, ROC-AUC, precision, recall, F1 and confusion matrix
"""

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

logger = logging.getLogger(__name__)

# Repo root = the folder above src/. Paths in config.yaml are relative to it, so the
# scripts work whether they are run from the repo root, from src/ or inside Docker.
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path=CONFIG_PATH) -> dict:
    """Read config.yaml into a dict, e.g. cfg["data"]["target"] or cfg["random_state"]."""
    # safe_load turns YAML into dicts/lists, and `null` into None
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path) -> Path:
    """Turn a path from config.yaml into a full path from the repo root."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


# The settings every model reads, e.g. CONFIG["random_state"] or CONFIG["gradient_boosting"]
CONFIG = load_config()


def load_data(source, table: str = "machine_readings") -> pd.DataFrame:
    """Read a CSV, or a SQLite database table, into a DataFrame.

    Moved here from random_forest_model.py (Brendan) so every model loads data the same way.
    """
    source = resolve(source)
    if source.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        with sqlite3.connect(source) as conn:
            return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
    return pd.read_csv(source)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless cleaning step (nothing is learned, so there is no leakage).

    Moved here from random_forest_model.py (Brendan).

    abs_columns               : take the absolute value (negative vibration is a sign flip).
    missing_indicator_columns : add ``<col>_missing`` = 1 where the value is NaN.
    calendar_features         : optionally replace ``timestamp`` with ``hour`` and ``weekday``.
    """

    def __init__(self, abs_columns=("vibration",), missing_indicator_columns=("temperature",),
                 calendar_features=False, timestamp_column="timestamp"):
        """Store the settings; scikit-learn needs them kept under the same names."""
        self.abs_columns = abs_columns
        self.missing_indicator_columns = missing_indicator_columns
        self.calendar_features = calendar_features
        self.timestamp_column = timestamp_column

    def fit(self, X, y=None):
        """Nothing to learn; returns self so the step works inside a Pipeline."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy of X: absolute values, missing flags, optional calendar columns."""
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


def split_data(df: pd.DataFrame, cfg: dict, columns=None):
    """Stratified train/test split used by every model.

    Only the sensor columns (or ``columns``, if given) are kept as inputs, so the leaked
    columns (machine_status, failure_type, anomaly_flag, downtime_risk,
    predicted_remaining_life) never reach a model.

    Stratified = the ~20% positive rate is the same in train and test.
    A random split is safe here: the maintenance rate is flat over time (19.4-19.9% in
    every fifth of the timeline) and consecutive rows are unrelated (autocorrelation ~0).

    Returns X_train, X_test, y_train, y_test.
    """
    columns = list(columns or cfg["data"]["sensors"])
    target = cfg["data"]["target"]
    return train_test_split(df[columns], df[target], test_size=cfg["test_size"],
                            stratify=df[target], random_state=cfg["random_state"])


def make_folds(cfg: dict, n_splits: int) -> StratifiedKFold:
    """Cross-validation folds for tuning, inside the training set only.

    Not the same as split_data: split_data holds back the test set once; these folds cut
    the TRAINING rows into n_splits parts so each hyper-parameter setting is scored on rows
    it did not train on. Shuffled and stratified, so every fold has ~20% positives.
    """
    return StratifiedKFold(n_splits, shuffle=True, random_state=cfg["random_state"])


def best_threshold(y_true, proba, beta: float = 1.0) -> float:
    """Return the probability cut-off that maximises F-beta.

    precision_recall_curve tries every possible cut-off and gives the precision and
    recall at each one; we compute F-beta for all of them and keep the best.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # The last precision/recall pair has no threshold attached, so drop it
    p, r = precision[:-1], recall[:-1]
    b2 = beta ** 2
    denom = b2 * p + r
    # F-beta = (1 + b^2) * P * R / (b^2 * P + R); where the denominator is 0, use 0
    fbeta = np.divide((1 + b2) * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(fbeta))])


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Score predicted probabilities against the true labels.

    Returns a dict with:
    * pr_auc, roc_auc : threshold-free scores from the probabilities
    * precision, recall, f1 : for the "maintenance" class at ``threshold``
    * threshold : the cut-off used
    * tn, fp, fn, tp : the confusion matrix counts
    """
    # 0/1 predictions using the given cut-off
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    logger.info("\n%s", classification_report(
        y_true, pred, target_names=["no maintenance", "maintenance"], zero_division=0))
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),  # alerts that were right
        "recall": recall_score(y_true, pred, zero_division=0),        # real cases caught
        "f1": f1_score(y_true, pred, zero_division=0),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
