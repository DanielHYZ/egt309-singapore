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
setup_logging    turn on INFO log messages (call once in each model file)
load_data        read the CSV (or a SQLite table) into a DataFrame
FeatureBuilder   cleaning step used as the first step of every Pipeline
split_data       one stratified train/test split, same seed for every model
make_folds       the cross-validation folds used for tuning, same type for every model
best_threshold   probability cut-off that maximises F-beta
oof_threshold    the alert threshold, chosen on out-of-fold predictions of the training rows
compute_metrics  PR-AUC, ROC-AUC, accuracy, precision, recall, F1 and confusion matrix
compute_feature_importance  permutation importance, same settings for every model
save_result_files  metrics CSV, feature-importance CSV and confusion-matrix PNG per model

Typical order a model file calls these in
-----------------------------------------
setup_logging -> load_data -> split_data -> build Pipeline(FeatureBuilder, model)
-> tune with make_folds -> oof_threshold -> compute_metrics on the test set
-> compute_feature_importance -> save_result_files
"""

# --- Standard library -------------------------------------------------------
import logging                 # progress / result messages instead of print()
import sqlite3                 # only used if the data source is a .db file
from pathlib import Path       # OS-independent file paths (Windows, Linux, Docker)

# --- Third-party libraries --------------------------------------------------
import numpy as np
import pandas as pd
import yaml                    # reads config.yaml
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator, TransformerMixin   # base classes for a custom Pipeline step
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

# One logger per module; its messages are tagged with this module's name ("common")
logger = logging.getLogger(__name__)

# Repo root = the folder above src/. Paths in config.yaml are relative to it, so the
# scripts work whether they are run from the repo root, from src/ or inside Docker.
#   __file__            -> .../egt309-singapore/src/common.py
#   .parent             -> .../egt309-singapore/src
#   .parent.parent      -> .../egt309-singapore   (the repo root)
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


# =============================================================================
# 1. Configuration and setup
# =============================================================================

def load_config(path=CONFIG_PATH) -> dict:
    """Read config.yaml into a dict, e.g. cfg["data"]["target"] or cfg["random_state"]."""
    # safe_load turns YAML into dicts/lists, and `null` into None
    # (safe_load, unlike load, cannot run arbitrary Python code hidden in the file)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path) -> Path:
    """Turn a path from config.yaml into a full path from the repo root."""
    path = Path(path)
    # Absolute paths are used as they are; relative ones are joined onto the repo root
    return path if path.is_absolute() else ROOT / path


def setup_logging(level=logging.INFO) -> None:
    """Show log messages as "13:45:02 INFO Best params: ...". Call once in each model file.

    Without it Python hides INFO messages, including the classification report that
    compute_metrics logs and the alert threshold that oof_threshold logs.
    """
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")


# The settings every model reads, e.g. CONFIG["random_state"] or CONFIG["gradient_boosting"].
# This line runs once, the first time any file does `import common` / `from common import ...`.
CONFIG = load_config()


# =============================================================================
# 2. Loading and cleaning the data
# =============================================================================

def load_data(source, table: str = "machine_readings") -> pd.DataFrame:
    """Read a CSV, or a SQLite database table, into a DataFrame.

    Moved here from random_forest_model.py (Brendan) so every model loads data the same way.
    """
    source = resolve(source)
    # Pick the reader from the file extension: database files go through SQLite ...
    if source.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        # Read the whole table with one SQL query. The table name is in double quotes
        # so names with spaces still work.
        with sqlite3.connect(source) as conn:
            return pd.read_sql_query(f'SELECT * FROM "{table}"', conn)
    # ... anything else is treated as a CSV file
    return pd.read_csv(source)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless cleaning step (nothing is learned, so there is no leakage).

    Moved here from random_forest_model.py (Brendan).

    abs_columns               : take the absolute value (negative vibration is a sign flip).
    missing_indicator_columns : add ``<col>_missing`` = 1 where the value is NaN.
    calendar_features         : optionally replace ``timestamp`` with ``hour`` and ``weekday``.

    Why the two base classes:
    * BaseEstimator gives get_params/set_params, which clone() needs: RandomizedSearchCV
      and cross_val_predict copy the whole Pipeline for every fold.
    * TransformerMixin gives fit_transform for free (it just calls fit, then transform).
    Because it is the first step of the Pipeline, the exact same cleaning is applied to
    training rows, CV folds and the test set automatically.
    """

    def __init__(self, abs_columns=("vibration",), missing_indicator_columns=("temperature",),
                 calendar_features=False, timestamp_column="timestamp"):
        """Store the settings; scikit-learn needs them kept under the same names."""
        # Rule from scikit-learn: __init__ only stores arguments, no checks or calculations,
        # otherwise cloning the step (which RandomizedSearchCV does) can break.
        self.abs_columns = abs_columns
        self.missing_indicator_columns = missing_indicator_columns
        self.calendar_features = calendar_features
        self.timestamp_column = timestamp_column

    def fit(self, X, y=None):
        """Nothing to learn; returns self so the step works inside a Pipeline."""
        # A "stateful" step (like a scaler) would learn means/stds here from the training
        # data. This step learns nothing, so it cannot leak test information into training.
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy of X: absolute values, missing flags, optional calendar columns."""
        # Work on a copy so the caller's DataFrame is never modified
        X = X.copy()

        # Step 1: negative readings are sign errors, so flip them to positive
        for col in self.abs_columns:
            X[col] = X[col].abs()

        # Step 2: add a 0/1 flag column for missing values, e.g. temperature_missing.
        # The NaN itself stays: RF and DT fill it later with the training median
        # (SimpleImputer in their Pipelines) and GB handles NaN itself. The flag keeps
        # "this reading was missing" as information the model can use.
        for col in self.missing_indicator_columns:
            X[f"{col}_missing"] = X[col].isna().astype(int)

        # Step 3 (optional): models cannot use a raw timestamp string, so turn it into
        # numbers (hour 0-23, weekday 0=Mon..6=Sun) and drop the original column
        if self.calendar_features:
            ts = pd.to_datetime(X[self.timestamp_column])
            X["hour"] = ts.dt.hour
            X["weekday"] = ts.dt.weekday
            X = X.drop(columns=self.timestamp_column)
        return X


# =============================================================================
# 3. Splitting the data
# =============================================================================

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
    # Inputs: the column list passed in, or else the sensor list from config.yaml
    columns = list(columns or cfg["data"]["sensors"])
    # Output: the label we predict (maintenance needed or not)
    target = cfg["data"]["target"]
    # Same test_size and random_state for every model -> every model gets the same test rows
    return train_test_split(df[columns], df[target], test_size=cfg["test_size"],
                            stratify=df[target], random_state=cfg["random_state"])


def make_folds(cfg: dict, n_splits: int) -> StratifiedKFold:
    """Cross-validation folds for tuning, inside the training set only.

    Not the same as split_data: split_data holds back the test set once; these folds cut
    the TRAINING rows into n_splits parts so each hyper-parameter setting is scored on rows
    it did not train on. Shuffled and stratified, so every fold has ~20% positives.
    """
    # Fixed random_state -> the folds are the same on every run, so results are repeatable
    return StratifiedKFold(n_splits, shuffle=True, random_state=cfg["random_state"])


# =============================================================================
# 4. Choosing the alert threshold
# =============================================================================
# A model outputs a probability (0.0-1.0) that a machine needs maintenance. We raise an
# alert when the probability is >= a threshold. The default 0.5 is not ideal when only
# ~20% of rows are positive, so we pick the threshold that gives the best F-beta score.

def best_threshold(y_true, proba, beta: float = 1.0) -> float:
    """Return the probability cut-off that maximises F-beta.

    precision_recall_curve tries every possible cut-off and gives the precision and
    recall at each one; we compute F-beta for all of them and keep the best.

    beta > 1 weights recall more (catch more failures, accept more false alarms);
    beta < 1 weights precision more; beta = 1 is the ordinary F1 score.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # The last precision/recall pair has no threshold attached, so drop it
    p, r = precision[:-1], recall[:-1]
    b2 = beta ** 2
    denom = b2 * p + r
    # F-beta = (1 + b^2) * P * R / (b^2 * P + R); where the denominator is 0, use 0
    # (np.divide with `where` avoids a divide-by-zero warning)
    fbeta = np.divide((1 + b2) * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
    # argmax = position of the highest F-beta; return the threshold at that position
    return float(thresholds[int(np.argmax(fbeta))])


def oof_threshold(pipeline, X, y, cv, beta: float = CONFIG["threshold_beta"]) -> float:
    """Alert threshold from out-of-fold predictions on the training rows.

    Each row is scored by a copy of the pipeline that never trained on it,
    so the test set is never used to pick the threshold.
    """
    # cross_val_predict trains its own copy of the pipeline for each fold, so the pipeline
    # passed in is not changed, whether or not it has been fitted already.
    # predict_proba returns two columns [P(no maintenance), P(maintenance)];
    # [:, 1] keeps only the probability of "maintenance".
    oof_proba = cross_val_predict(pipeline, X, y, cv=cv, method="predict_proba")[:, 1]
    threshold = best_threshold(y, oof_proba, beta)
    logger.info("Alert threshold: %.3f (maximises F%g on out-of-fold predictions)",
                threshold, beta)
    return threshold


# =============================================================================
# 5. Evaluating a model
# =============================================================================

def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Score predicted probabilities against the true labels.

    Returns a dict with:
    * pr_auc, roc_auc : threshold-free scores from the probabilities
    * accuracy : share of all readings classified correctly at ``threshold`` (misleading on
      its own: always answering "no maintenance" already scores about 0.80)
    * precision, recall, f1 : for the "maintenance" class at ``threshold``
    * threshold : the cut-off used
    * tn, fp, fn, tp : the confusion matrix counts
    """
    # 0/1 predictions using the given cut-off
    pred = (np.asarray(proba) >= threshold).astype(int)
    # confusion_matrix gives [[tn, fp], [fn, tp]]; ravel flattens it to tn, fp, fn, tp.
    # labels=[0, 1] keeps the 2x2 shape even if one class never appears in the predictions.
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    # Human-readable per-class table in the log (precision/recall/f1/support)
    logger.info("\n%s", classification_report(
        y_true, pred, target_names=["no maintenance", "maintenance"], zero_division=0))
    # zero_division=0: if the model makes no positive predictions, score 0 instead of warning
    return {
        # Threshold-free: use the raw probabilities, judge the ranking of rows
        "pr_auc": average_precision_score(y_true, proba),             # main metric (imbalanced data)
        "roc_auc": roc_auc_score(y_true, proba),
        # Threshold-based: use the 0/1 predictions
        "accuracy": accuracy_score(y_true, pred),                     # all readings right
        "precision": precision_score(y_true, pred, zero_division=0),  # alerts that were right
        "recall": recall_score(y_true, pred, zero_division=0),        # real cases caught
        "f1": f1_score(y_true, pred, zero_division=0),                # balance of the two above
        "threshold": float(threshold),
        # int()/float() turn NumPy numbers into plain Python ones, so the dict prints
        # cleanly (NumPy 2 would otherwise show e.g. np.int64(5) instead of 5)
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def compute_feature_importance(pipeline, X: pd.DataFrame, y, cfg: dict) -> pd.DataFrame:
    """Permutation importance: how much the score drops when one input column is shuffled.

    Shuffling a column keeps its values but breaks their link to the target, so a big drop
    means the model relies on that column and a drop near 0 means it ignores it. Every model
    calls this with the same settings (the feature_importance section of config.yaml), so
    their tables can be compared directly.

    pipeline : a fitted Pipeline (cleaning + model); the raw input columns of X are shuffled
    X, y     : rows the model did not train on, normally the test set

    Returns a DataFrame with feature, importance (mean drop over the repeats) and std
    (spread over the repeats), most important first.
    """
    fi_cfg = cfg["feature_importance"]
    # Permutation importance re-scores the model many times, so on a large test set we
    # optionally use a smaller sample to keep it fast (sample_size: null = use all rows)
    sample = fi_cfg.get("sample_size")
    if sample and len(X) > sample:
        # Stratified, so the sample keeps the ~20% positive rate that PR-AUC depends on
        X, _, y, _ = train_test_split(X, y, train_size=sample, stratify=y,
                                      random_state=cfg["random_state"])
    # Each column is shuffled n_repeats times; averaging the repeats smooths out luck
    result = permutation_importance(pipeline, X, y, scoring=fi_cfg["scoring"],
                                    n_repeats=fi_cfg["n_repeats"],
                                    random_state=cfg["random_state"])
    # One row per input column, biggest score drop at the top
    return (pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                          "std": result.importances_std})
            .sort_values("importance", ascending=False, ignore_index=True))


# =============================================================================
# 6. Saving the results
# =============================================================================

def save_result_files(name: str, metrics: dict, importance: pd.DataFrame, output_dir) -> Path:
    """Write the result files every model produces, in the same format for all three.

    <name>_metrics.csv             one row: the dict from compute_metrics
    <name>_feature_importance.csv  the table from compute_feature_importance
    <name>_confusion_matrix.png    test-set confusion matrix at the alert threshold

    name is the file prefix, e.g. "random_forest"; the chart title is made from it.
    The confusion matrix is drawn from the tn/fp/fn/tp counts in ``metrics``, so the PNG
    always matches the CSV. Model-specific charts (such as a tree diagram) stay in the
    model's own file. Returns the output folder.
    """
    output_dir = resolve(output_dir)
    # Create the folder (and any missing parent folders); no error if it already exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # The metrics dict becomes a one-row table: one column per metric
    pd.DataFrame([metrics]).to_csv(output_dir / f"{name}_metrics.csv", index=False)
    importance.to_csv(output_dir / f"{name}_feature_importance.csv", index=False)

    # Rebuild the 2x2 matrix in scikit-learn's layout:
    #                     predicted no   predicted yes
    #   actual no      [[     tn      ,      fp      ],
    #   actual yes      [     fn      ,      tp      ]]
    counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    # A bare Figure (not pyplot): nothing pops up and no GUI backend is needed
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    # values_format="d" prints whole numbers (e.g. 1234, not 1.2e+03)
    ConfusionMatrixDisplay(counts, display_labels=["No maintenance", "Maintenance"]).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    # "random_forest" -> "Random Forest — held-out test set"
    ax.set_title(f"{name.replace('_', ' ').title()} — held-out test set")
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=150)
    return output_dir
