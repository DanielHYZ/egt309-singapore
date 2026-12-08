"""EGT309 Decision Tree classifier for machine-maintenance prediction.

The class-based interface mirrors the team's Random Forest and Gradient
Boosting models: fit -> predict/evaluate -> feature_importance.

Input: config.yaml -> data.path -> data/proj_machine_readings.csv (default).
Preprocessing: use the team's existing FeatureBuilder (absolute vibration,
missing-temperature flag) and median imputation fitted on training folds.
Derived columns that may leak the target are deliberately excluded.

From the repository root (VS Code terminal):
    python src/decision_tree_model.py

For a quick smoke test:
    python src/decision_tree_model.py --max-rows 2000 --n-iter 2

Configuration is loaded via the same common.py helper used by the team.
The fitted pipeline and decision threshold are saved to a .joblib file.
CSV summaries and PNG visualizations are also written to saved_model/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")  # Generate PNG images even without an open desktop window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Make custom sklearn transformers importable across Python processes. This is
# necessary for loading a joblib model saved when this file runs as a script.
PROJECT_ROOT = (Path(__file__).resolve().parent.parent if
                Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Compatibility transformer for previously saved Decision Tree pipelines."""

    def fit(self, X, y=None):
        """Return self; there are no parameters to learn from the data."""
        return self

    def transform(self, X):
        """Return cleaned sensor columns and a temperature-missing indicator."""
        X = X.copy()
        X["vibration"] = X["vibration"].abs()
        X["temperature_missing"] = X["temperature"].isna().astype(int)
        return X


from src.common import (
    FeatureBuilder as SharedFeatureBuilder,
    best_threshold, compute_metrics, load_config, load_data, make_folds,
    resolve as repo_path, split_data,
)


# Joblib must be able to import this class by a stable Python module name.
# Both `python src/decision_tree_model.py` and `python -m src.decision_tree_model` work.
FeatureBuilder.__module__ = "src.decision_tree_model" if Path(__file__).resolve().parent.name == "src" else "decision_tree_model"
if __name__ == "__main__":
    sys.modules.setdefault(FeatureBuilder.__module__, sys.modules[__name__])


class DecisionTreeMaintenanceModel:
    """Train, tune and evaluate a Decision Tree maintenance-alert classifier.

    The class intentionally exposes methods similar to the team's other
    classifiers so that a future ``pipeline.py`` can call all three models.

    Args:
        dt_params: Fixed DecisionTreeClassifier settings.
        param_space: Candidate values for hyperparameter tuning.
        tuning: Search configuration (n_iter, cv_folds, scoring).
        beta: F-beta preference when selecting an alert threshold; 1 means F1.
        random_state: Seed used for tuning and cross-validation.
        feature_columns: Input sensor column names from config.yaml.
        config: Optional shared settings dictionary for pipeline integration.

    Attributes:
        pipeline_: Fitted cleaning + Decision Tree pipeline, or None before fit.
        best_params_: Selected hyperparameters after tuning.
        cv_score_: Best mean cross-validation score.
        threshold_: Probability threshold for issuing maintenance alerts.
    """

    def __init__(self, dt_params=None, param_space=None, tuning=None,
                 beta=None, random_state=None, feature_columns=None, config=None):
        # Read team-wide settings through common.py, or accept pipeline-provided config.
        config = load_config() if config is None else config
        self.config = config
        section = config["decision_tree"]
        self.random_state = int(config["random_state"] if random_state is None else random_state)
        self.beta = float(config.get("threshold_beta", 1.0) if beta is None else beta)
        self.feature_columns = list(config["data"]["sensors"] if feature_columns is None else feature_columns)
        self.dt_params = dict(section.get("params", {}) if dt_params is None else dt_params)
        self.dt_params.setdefault("random_state", self.random_state)
        self.param_space = dict(section["param_space"] if param_space is None else param_space)
        self.tuning = dict(section["tuning"] if tuning is None else tuning)
        self.pipeline_: Pipeline | None = None
        self.best_params_: dict = {}
        self.cv_score_: float | None = None
        self.threshold_: float = 0.5

    def _build_pipeline(self) -> Pipeline:
        """Create the preprocessing and classifier pipeline before training.

        ``FeatureBuilder`` fixes vibration signs and creates a missing-value
        indicator. The median imputer learns only from the training fold.
        This prevents using validation/test medians during model training.
        """
        return Pipeline([
            ("features", SharedFeatureBuilder()),
            ("impute", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(**self.dt_params)),
        ])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DecisionTreeMaintenanceModel":
        """Tune the tree and fit it using training data ONLY.

        Args:
            X: Training DataFrame with five sensor columns; other columns ignored.
            y: Binary maintenance labels matching those rows.

        Returns:
            The fitted DecisionTreeMaintenanceModel instance.

        Notes:
            RandomizedSearchCV tests candidate tree settings using stratified
            cross-validation and average precision (PR-AUC). A separate set of
            out-of-fold training predictions selects the alert threshold.
        """
        X = X[self.feature_columns]
        cv = make_folds({"random_state": self.random_state}, self.tuning["cv_folds"])
        base = self._build_pipeline()
        space = {f"model__{key}": values for key, values in self.param_space.items()}
        available = int(np.prod([len(v) for v in space.values()]))
        search = RandomizedSearchCV(
            base, param_distributions=space,
            n_iter=min(self.tuning["n_iter"], available),
            scoring=self.tuning["scoring"], cv=cv,
            random_state=self.random_state, refit=True, n_jobs=-1,
        )
        search.fit(X, y)
        self.pipeline_ = search.best_estimator_
        self.best_params_ = search.best_params_
        self.cv_score_ = float(search.best_score_)

        # Out-of-fold probabilities do not use the held-out final test set.
        out_of_fold = cross_val_predict(clone(self.pipeline_), X, y, cv=cv,
                                        method="predict_proba", n_jobs=-1)[:, 1]
        self.threshold_ = best_threshold(y, out_of_fold, self.beta)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the predicted probability of maintenance for each reading."""
        if self.pipeline_ is None:
            raise RuntimeError("Train the model with fit() before predicting.")
        return self.pipeline_.predict_proba(X[self.feature_columns])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return 0/1 maintenance alerts using the tuned probability threshold."""
        return (self.predict_proba(X) >= self.threshold_).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Evaluate the trained model on unseen test data.

        Returns:
            Accuracy, precision, recall, F1, PR-AUC, ROC-AUC, threshold,
            and confusion-matrix counts (TN, FP, FN, TP).

        Recall is important because a missed maintenance case (FN) can cause
        unexpected machine downtime. PR-AUC helps assess the minority class.
        """
        probability = self.predict_proba(X)
        prediction = (probability >= self.threshold_).astype(int)
        print("\nClassification report:\n" + classification_report(
            y, prediction, labels=[0, 1], target_names=["no maintenance", "maintenance"],
            zero_division=0,
        ))
        return {
            "accuracy": accuracy_score(y, prediction),
            **compute_metrics(y, probability, self.threshold_),
        }

    def feature_importance(self, X: pd.DataFrame, y: pd.Series,
                           n_repeats: int = 3, sample_size: int = 4000) -> pd.DataFrame:
        """Measure changes in PR-AUC when each original feature is shuffled.

        Args:
            X: Held-out test feature DataFrame.
            y: Corresponding test labels.
            n_repeats: Number of times to shuffle each feature.
            sample_size: Maximum observations to use for faster reporting.

        Returns:
            DataFrame ranking the five sensor features by permutation importance.
        """
        if self.pipeline_ is None:
            raise RuntimeError("Fit the model first.")
        X = X[self.feature_columns]
        if len(X) > sample_size:
            X = X.sample(n=sample_size, random_state=self.random_state)
            y = y.loc[X.index]
        scores = permutation_importance(self.pipeline_, X, y,
                                        scoring="average_precision", n_repeats=n_repeats,
                                        random_state=self.random_state)
        return pd.DataFrame({"feature": self.feature_columns,
                             "importance": scores.importances_mean,
                             "std": scores.importances_std}).sort_values(
                                 "importance", ascending=False, ignore_index=True)

    def save_results(self, X_test: pd.DataFrame, y_test: pd.Series,
                     metrics: dict, output_dir: Path | None = None,
                     model_path: Path | None = None) -> None:
        """Save fitted pipeline, learned threshold, CSV summaries and PNG graphs.

        Files:
            decision_tree_metrics.csv, decision_tree_feature_importance.csv,
            decision_tree_confusion_matrix.png, decision_tree_structure.png,
            decision_tree.joblib (the pipeline and chosen threshold).
        """
        if self.pipeline_ is None:
            raise RuntimeError("Fit the model first.")
        section = self.config["decision_tree"]
        output_dir = repo_path(output_dir or section.get("output_dir", "saved_model"))
        model_path = repo_path(model_path or section["model_path"])
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([metrics]).to_csv(output_dir / "decision_tree_metrics.csv", index=False)
        importance = self.feature_importance(X_test, y_test)
        importance.to_csv(output_dir / "decision_tree_feature_importance.csv", index=False)

        prediction = self.predict(X_test)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(y_test, prediction, display_labels=["No", "Yes"],
                                                cmap="Blues", colorbar=False, ax=ax)
        ax.set_title("Decision Tree — Maintenance Prediction")
        fig.tight_layout()
        fig.savefig(output_dir / "decision_tree_confusion_matrix.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(18, 8))
        plotted_features = self.feature_columns + ["temperature_missing"]
        plot_tree(self.pipeline_.named_steps["model"], max_depth=3,
                  feature_names=plotted_features, class_names=["No", "Yes"],
                  filled=True, rounded=True, fontsize=8, ax=ax)
        ax.set_title("Decision Tree — First Four Levels (Truncated View)")
        fig.tight_layout()
        fig.savefig(output_dir / "decision_tree_structure.png", dpi=150)
        plt.close(fig)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline_,
                     "threshold": self.threshold_,
                     "feature_columns": self.feature_columns}, model_path)
        print(f"\nCSV metrics and PNG charts saved to: {output_dir}")
        print(f"Fitted Decision Tree and threshold saved to: {model_path}")


def main() -> None:
    """Load the machine readings, train the class-based model and show results.

    This direct-run function is optional for integration: another script can
    import ``DecisionTreeMaintenanceModel`` without immediately training it.
    """
    parser = argparse.ArgumentParser(description="EGT309 Decision Tree model")
    parser.add_argument("--data", type=Path, default=None, help="Override CSV or SQLite input path")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Use only the first N rows for quick testing")
    parser.add_argument("--n-iter", type=int, default=None,
                        help="Override number of tuning combinations")
    parser.add_argument("--no-save-results", action="store_true",
                        help="Only print results; do not write joblib, CSV or PNG")
    args = parser.parse_args()

    config = load_config()
    if "decision_tree" not in config:
        raise ValueError("Missing decision_tree section in config.yaml")
    data_cfg = config["data"]
    sensors = list(data_cfg["sensors"])
    target = data_cfg["target"]
    source = repo_path(args.data if args.data is not None else data_cfg["path"])
    if not source.is_file():
        raise FileNotFoundError(
            f"Configured dataset not found: {source}\n"
            "Check data.path in the repository-root config.yaml."
        )
    df = load_data(source, data_cfg.get("table", "machine_readings"))
    if args.max_rows is not None:
        if args.max_rows < 50:
            parser.error("--max-rows must be at least 50")
        df = df.head(args.max_rows).copy()
    missing = [c for c in [target, *sensors] if c not in df]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    if not df[target].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")

    X_train, X_test, y_train, y_test = split_data(df, config)
    print(f"Loaded {len(df):,} observations from {source}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    settings = dict(config["decision_tree"]["tuning"])
    if args.n_iter is not None:
        settings["n_iter"] = args.n_iter
    model = DecisionTreeMaintenanceModel(tuning=settings, config=config)
    model.fit(X_train, y_train)
    print(f"\nBest hyperparameters: {model.best_params_}")
    print(f"CV PR-AUC: {model.cv_score_:.4f}")
    metrics = model.evaluate(X_test, y_test)
    print("\n=== Decision Tree test metrics ===")
    print(pd.Series(metrics).round(4).to_string())
    print("\nPermutation feature importance:")
    print(model.feature_importance(X_test, y_test).round(4).to_string(index=False))
    if not args.no_save_results:
        model.save_results(X_test, y_test, metrics)


if __name__ == "__main__":
    main()
