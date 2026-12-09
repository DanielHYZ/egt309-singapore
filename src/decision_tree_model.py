"""EGT309 Decision Tree classifier for machine-maintenance prediction.

The class-based interface mirrors the team's Random Forest and Gradient
Boosting models: fit -> predict/evaluate -> feature_importance.

Input: config.yaml -> data.path -> data/proj_machine_readings.csv (default).
Preprocessing: use the team's existing FeatureBuilder (absolute vibration,
missing-temperature flag) and median imputation fitted on training folds.
Only the five configured sensor columns enter the pipeline. Derived columns
can reveal how the maintenance label was created, inflating test scores.

From the repository root (VS Code terminal):
    python src/decision_tree_model.py


Configuration is loaded via the same common.py helper used by the team.
The fitted pipeline and decision threshold are saved to a .joblib file.
CSV summaries and PNG visualizations are also written to saved_model/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")  # Generate PNG images even without an open desktop window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (
    FeatureBuilder,
    compute_feature_importance, compute_metrics, load_config, load_data, make_folds,
    oof_threshold, resolve as repo_path, save_result_files, setup_logging, split_data,
)


class DecisionTreeMaintenanceModel:
    """Train, tune and evaluate a Decision Tree maintenance-alert classifier.

    An instance keeps the fitted pipeline, search results and alert threshold
    together so prediction and evaluation use the same learned settings.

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
        """Set up an instance. Training starts when the caller invokes fit().

        None means use the shared configuration. Copy the lists and dictionaries
        so local overrides, such as setting the tree seed, leave the caller's
        configuration intact.
        """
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

        The EDA supports using vibration magnitude. Record whether temperature
        was missing before filling it so the tree can distinguish imputed values.
        The median is robust to extremes. Putting imputation inside the pipeline
        makes each cross-validation fit learn medians from its own training rows.
        A tree learns feature cutoffs directly and needs no scaling.
        """
        return Pipeline([
            ("features", FeatureBuilder()),
            ("impute", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(**self.dt_params)),
        ])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DecisionTreeMaintenanceModel":
        """Tune and fit the tree using only the training split.

        Args:
            X: Training DataFrame with five sensor columns; other columns ignored.
            y: Binary maintenance labels matching those rows.

        Returns:
            The fitted DecisionTreeMaintenanceModel instance.

        Notes:
            Random search limits the number of settings to try. Stratification
            keeps the maintenance share similar across folds. Average precision
            (reported as PR-AUC) scores the ranking of the minority class
            before an alert threshold is selected. The best pipeline is refit
            on all training rows. Fold-held-out training predictions are then
            used to choose the alert threshold by maximizing F-beta.
        """
        X = X[self.feature_columns]
        cv = make_folds({"random_state": self.random_state}, self.tuning["cv_folds"])
        base = self._build_pipeline()
        # The model__ prefix directs each search setting to the named tree step.
        space = {f"model__{key}": values for key, values in self.param_space.items()}
        # Each setting can be paired with every option for the other settings.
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

        # Each training row gets a score from a fold model fitted without that row.
        self.threshold_ = oof_threshold(self.pipeline_, X, y, cv, self.beta)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return one maintenance probability per row.

        Select the sensor columns in training order. The pipeline returns two
        probability columns for labels 0 and 1, so [:, 1] takes the second
        column for every row.
        """
        if self.pipeline_ is None:
            raise RuntimeError("Train the model with fit() before predicting.")
        return self.pipeline_.predict_proba(X[self.feature_columns])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Flag scores at or above the tuned cutoff and convert booleans to 0/1."""
        return (self.predict_proba(X) >= self.threshold_).astype(int)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """Evaluate the trained model on unseen test data.

        Returns:
            Accuracy, precision, recall, F1, PR-AUC, ROC-AUC, threshold,
            and confusion-matrix counts (TN, FP, FN, TP).

        Recall is important because a missed maintenance case (FN) can cause
        unexpected machine downtime. PR-AUC helps assess the minority class.
        The classification report is logged by common.compute_metrics.
        """
        return compute_metrics(y, self.predict_proba(X), self.threshold_)

    def feature_importance(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Measure changes in PR-AUC when each original feature is shuffled.

        Shuffling breaks the link between a sensor and the rest of each row.
        A larger score drop indicates that the fitted pipeline relies more on
        that input on this dataset. The shared scoring and repeat settings
        let us compare results across models.

        Args:
            X: Held-out test feature DataFrame.
            y: Corresponding test labels.

        Returns:
            DataFrame ranking the five sensor features by permutation importance.
        """
        if self.pipeline_ is None:
            raise RuntimeError("Fit the model first.")
        return compute_feature_importance(self.pipeline_, X[self.feature_columns], y,
                                          self.config)

    def save_results(self, X_test: pd.DataFrame, y_test: pd.Series,
                     metrics: dict, output_dir: Path | None = None,
                     model_path: Path | None = None) -> None:
        """Save fitted pipeline, learned threshold, CSV summaries and PNG graphs.

        Files:
            decision_tree_metrics.csv, decision_tree_feature_importance.csv,
            decision_tree_confusion_matrix.png (common.save_result_files, same
            format as the other models), decision_tree_structure.png,
            decision_tree.joblib (pipeline, chosen threshold and input columns).

        The chart shows the root and the next three levels for readability.
        The joblib file preserves the full fitted pipeline and the separate
        cutoff needed to turn future probabilities into maintenance alerts.
        """
        if self.pipeline_ is None:
            raise RuntimeError("Fit the model first.")
        section = self.config["decision_tree"]
        model_path = repo_path(model_path or section["model_path"])
        importance = self.feature_importance(X_test, y_test)
        output_dir = save_result_files("decision_tree", metrics, importance,
                                       output_dir or section.get("output_dir", "saved_model"))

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
    """Run the command-line workflow from data loading to reporting.

    Parse overrides for the input path, quick runs and saving. Validate the
    required columns and binary target before splitting the data. Fit and tune
    on the training split, then report metrics and importance on the test split.
    """
    setup_logging()  # shows the tuning, threshold and classification-report log messages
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


# Execute training when this file is run directly. Importers can use the class.
if __name__ == "__main__":
    main()
