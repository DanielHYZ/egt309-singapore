# %% [markdown]
# # Random Forest model for predicting `maintenance_required` (EGT309)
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
# The class (cell 3) is import-safe: `from random_forest_model import
# RandomForestMaintenanceModel` does not retrain anything. The run cells (4-10) only execute
# when the file is run directly. Loading, cleaning and the alert threshold come from common.py.

# %% 1. Imports
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")  # Save charts as PNG without needing a GUI.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

# Shared code, imported (not copied) so every model does these steps the same way
from common import CONFIG, FeatureBuilder, best_threshold, load_data, resolve, split_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# %% 2. Settings (all tunable values live in config.yaml, not inside the code below)
RF_CFG = CONFIG["random_forest"]            # this model's section of config.yaml
RANDOM_STATE = CONFIG["random_state"]       # same seed as the other models -> same train/test rows
TARGET = CONFIG["data"]["target"]
SENSOR_FEATURES = CONFIG["data"]["sensors"]

# Data source: a CSV file, or a SQLite .db file (then TABLE_NAME is used)
DATA_PATH = CONFIG["data"]["path"]
TABLE_NAME = CONFIG["data"]["table"]
USE_CALENDAR_FEATURES = RF_CFG["calendar_features"]   # True adds hour and weekday from `timestamp`
MODEL_PATH = resolve(RF_CFG["model_path"])
PLOT_PATH = MODEL_PATH.with_name("random_forest_results.png")   # saved next to the model

RF_PARAMS = {**RF_CFG["params"], "random_state": RANDOM_STATE}  # fixed settings, not tuned
PARAM_SPACE = RF_CFG["param_space"]         # searched by RandomizedSearchCV
TUNING = RF_CFG["tuning"]                   # n_iter, cv_folds, scoring, sample_size
THRESHOLD_BETA = CONFIG["threshold_beta"]   # F-beta used to choose the alert threshold
                                            # (1.0 = F1, 2.0 = recall counts twice as much)


# %% 3. The model: tune -> choose threshold -> fit -> evaluate -> save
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
        self.threshold_ = best_threshold(y, oof, self.beta)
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

    def save_plots(self, df: pd.DataFrame, y, importance: pd.DataFrame, path=PLOT_PATH) -> Path:
        """Save one PNG: feature importance (left) and the precision-recall curve (right).

        ``importance`` is the table returned by ``feature_importance``. The red dot on the
        curve is the alert threshold the model actually uses.
        """
        proba = self.predict_proba(df)
        precision, recall, _ = precision_recall_curve(y, proba)
        pred = (proba >= self.threshold_).astype(int)

        fig, (ax_imp, ax_pr) = plt.subplots(1, 2, figsize=(13, 4.8))

        # Left: which columns matter (a bigger drop in PR-AUC when shuffled = more important)
        ranked = importance.sort_values("importance")
        ax_imp.barh(ranked["feature"], ranked["importance"], xerr=ranked["std"], color="#4C78A8")
        ax_imp.set_xlabel("drop in PR-AUC when the column is shuffled")
        ax_imp.set_title("Random Forest: which sensors matter?")

        # Right: the trade-off between catching cases (recall) and false alarms (precision)
        ax_pr.plot(recall, precision, color="#4C78A8",
                   label=f"model (PR-AUC = {average_precision_score(y, proba):.3f})")
        ax_pr.axhline(float(np.mean(y)), color="grey", ls="--", label="random guessing")
        ax_pr.scatter([recall_score(y, pred)], [precision_score(y, pred, zero_division=0)],
                      color="#E45756", zorder=3, label=f"alert threshold = {self.threshold_:.2f}")
        ax_pr.set_xlabel("recall (share of real cases caught)")
        ax_pr.set_ylabel("precision (share of alerts that were right)")
        ax_pr.set_title("Random Forest: precision vs recall (test set)")
        ax_pr.set_ylim(0, 1.05)
        ax_pr.legend(loc="lower left")

        fig.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path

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
        # FeatureBuilder is pickled as common.FeatureBuilder, so only this class needs the shim
        if not hasattr(main, "RandomForestMaintenanceModel"):
            setattr(main, "RandomForestMaintenanceModel", RandomForestMaintenanceModel)
        return joblib.load(path)


# %% [markdown]
# ## Run the pipeline
# The cells below only execute when this file is run directly (not when it is imported).

# %% 4. Load the data
if __name__ == "__main__":
    df = load_data(DATA_PATH, TABLE_NAME)
    print(f"{df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Positive rate: {df[TARGET].mean():.3f}")

# %% 5. Stratified train/test split
if __name__ == "__main__":
    input_cols = SENSOR_FEATURES + (["timestamp"] if USE_CALENDAR_FEATURES else [])
    # common.split_data: same rows, seed, size and stratification as the other models
    X_train, X_test, y_train, y_test = split_data(df, CONFIG, columns=input_cols)
    print(f"Train {len(X_train):,} rows | test {len(X_test):,} rows | "
          f"positive rate train {y_train.mean():.3f}, test {y_test.mean():.3f}")

# %% 6. Train: tune hyper-parameters, choose the alert threshold, fit
if __name__ == "__main__":
    model = RandomForestMaintenanceModel(calendar_features=USE_CALENDAR_FEATURES)
    model.fit(X_train, y_train)

# %% 7. Evaluate on the held-out test set
if __name__ == "__main__":
    metrics = model.evaluate(X_test, y_test)
    print(pd.Series(metrics).round(4).to_string())

# %% 8. Which features matter? (permutation importance)
if __name__ == "__main__":
    importance = model.feature_importance(X_test, y_test)
    print(importance.round(4).to_string(index=False))

# %% 9. Plot the results (saved as a PNG next to the model)
if __name__ == "__main__":
    print(f"Plots saved to {model.save_plots(X_test, y_test, importance)}")

# %% 10. Save the model
if __name__ == "__main__":
    print(f"Model saved to {model.save()}")
