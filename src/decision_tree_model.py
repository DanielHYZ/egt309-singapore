"""EGT309 Decision Tree classifier for machine-maintenance prediction.

The class-based interface mirrors the team's Random Forest and Gradient
Boosting models: fit -> predict/evaluate -> feature_importance.

Input: data/proj_machine_readings.csv (the original sensor readings).
Preprocessing: use the team's existing FeatureBuilder (absolute vibration,
missing-temperature flag) and median imputation fitted on training folds.
Derived columns that may leak the target are deliberately excluded.

From the repository root (VS Code terminal):
    python src/decision_tree_model.py

For a quick smoke test:
    python src/decision_tree_model.py --max-rows 2000 --n-iter 2

The model is NOT serialized: no joblib.dump or .pkl file is generated.
CSV summaries and PNG visualizations are written to saved_model/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Generate PNG images even without an open desktop window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Keep this script self-contained: unlike Random Forest, it does not need
# joblib. When building the final shared pipeline, move this class into a
# common preprocessing module and import it from all three models.
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Apply the same stateless cleaning rules used in the team's EDA.

    Vibration sign errors are corrected with absolute values. A missing
    temperature indicator records which readings need median imputation.
    """

    def fit(self, X, y=None):
        """Return self; there are no parameters to learn from the data."""
        return self

    def transform(self, X):
        """Return cleaned sensor columns and a temperature-missing indicator."""
        X = X.copy()
        X["vibration"] = X["vibration"].abs()
        X["temperature_missing"] = X["temperature"].isna().astype(int)
        return X


def load_data(path: Path) -> pd.DataFrame:
    """Load the original CSV; preprocessing happens inside CV training folds."""
    return pd.read_csv(path)


RANDOM_STATE = 42
TARGET = "maintenance_required"
SENSOR_FEATURES = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
TEST_SIZE = 0.2
PROJECT_ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "src" else Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "proj_machine_readings.csv"
OUTPUT_DIR = PROJECT_ROOT / "saved_model"

# Keep settings in one place; a future shared config can replace these values.
DT_PARAMS = {"class_weight": "balanced", "random_state": RANDOM_STATE}
PARAM_SPACE = {
    "criterion": ["gini", "entropy"],
    "max_depth": [4, 6, 10, 16, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 5, 20],
    "ccp_alpha": [0.0, 0.0001, 0.001],
}
TUNING = {"n_iter": 8, "cv_folds": 3, "scoring": "average_precision"}
THRESHOLD_BETA = 1.0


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

    Attributes:
        pipeline_: Fitted cleaning + Decision Tree pipeline, or None before fit.
        best_params_: Selected hyperparameters after tuning.
        cv_score_: Best mean cross-validation score.
        threshold_: Probability threshold for issuing maintenance alerts.
    """

    def __init__(self, dt_params=None, param_space=None, tuning=None,
                 beta: float = THRESHOLD_BETA, random_state: int = RANDOM_STATE):
        self.dt_params = dict(DT_PARAMS if dt_params is None else dt_params)
        self.param_space = dict(PARAM_SPACE if param_space is None else param_space)
        self.tuning = dict(TUNING if tuning is None else tuning)
        self.beta = beta
        self.random_state = random_state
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
            ("features", FeatureBuilder()),
            ("impute", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(**self.dt_params)),
        ])

    def _choose_threshold(self, y_true, probabilities: np.ndarray) -> float:
        """Choose the probability cut-off maximizing F-beta on training folds.

        Args:
            y_true: Actual maintenance labels from out-of-fold predictions.
            probabilities: Their predicted probabilities of maintenance (class 1).

        Returns:
            The selected probability threshold between 0 and 1.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
        if not len(thresholds):
            return 0.5
        p, r = precision[:-1], recall[:-1]
        beta_squared = self.beta ** 2
        denominator = beta_squared * p + r
        score = np.divide((1 + beta_squared) * p * r, denominator,
                          out=np.zeros_like(p), where=denominator > 0)
        return float(thresholds[np.argmax(score)])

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
        X = X[SENSOR_FEATURES]
        cv = StratifiedKFold(n_splits=self.tuning["cv_folds"],
                             shuffle=True, random_state=self.random_state)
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
        self.threshold_ = self._choose_threshold(y, out_of_fold)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the predicted probability of maintenance for each reading."""
        if self.pipeline_ is None:
            raise RuntimeError("Train the model with fit() before predicting.")
        return self.pipeline_.predict_proba(X[SENSOR_FEATURES])[:, 1]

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
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        print("\nClassification report:\n" + classification_report(
            y, prediction, labels=[0, 1], target_names=["no maintenance", "maintenance"],
            zero_division=0,
        ))
        return {
            "accuracy": accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0),
            "pr_auc": average_precision_score(y, probability),
            "roc_auc": roc_auc_score(y, probability),
            "threshold": self.threshold_,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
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
        X = X[SENSOR_FEATURES]
        if len(X) > sample_size:
            X = X.sample(n=sample_size, random_state=self.random_state)
            y = y.loc[X.index]
        scores = permutation_importance(self.pipeline_, X, y,
                                        scoring="average_precision", n_repeats=n_repeats,
                                        random_state=self.random_state)
        return pd.DataFrame({"feature": SENSOR_FEATURES,
                             "importance": scores.importances_mean,
                             "std": scores.importances_std}).sort_values(
                                 "importance", ascending=False, ignore_index=True)

    def save_results(self, X_test: pd.DataFrame, y_test: pd.Series,
                     metrics: dict, output_dir: Path = OUTPUT_DIR) -> None:
        """Save evaluation CSVs and PNG graphs, but NOT a serialized model.

        Files:
            decision_tree_metrics.csv, decision_tree_feature_importance.csv,
            decision_tree_confusion_matrix.png, decision_tree_structure.png.
        """
        if self.pipeline_ is None:
            raise RuntimeError("Fit the model first.")
        output_dir = Path(output_dir)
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
        plotted_features = SENSOR_FEATURES + ["temperature_missing"]
        plot_tree(self.pipeline_.named_steps["model"], max_depth=3,
                  feature_names=plotted_features, class_names=["No", "Yes"],
                  filled=True, rounded=True, fontsize=8, ax=ax)
        ax.set_title("Decision Tree — First Four Levels (Truncated View)")
        fig.tight_layout()
        fig.savefig(output_dir / "decision_tree_structure.png", dpi=150)
        plt.close(fig)
        print(f"\nCSV metrics and PNG charts saved to: {output_dir}")


def main() -> None:
    """Load the machine readings, train the class-based model and show results.

    This direct-run function is optional for integration: another script can
    import ``DecisionTreeMaintenanceModel`` without immediately training it.
    """
    parser = argparse.ArgumentParser(description="EGT309 Decision Tree model")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Input CSV path")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Use only the first N rows for quick testing")
    parser.add_argument("--n-iter", type=int, default=TUNING["n_iter"],
                        help="Number of random hyperparameter combinations")
    parser.add_argument("--no-save-results", action="store_true",
                        help="Only print results, do not generate CSV/PNG files")
    args = parser.parse_args()

    df = load_data(args.data)
    if args.max_rows is not None:
        if args.max_rows < 50:
            parser.error("--max-rows must be at least 50")
        df = df.head(args.max_rows).copy()
    missing = [c for c in [TARGET, *SENSOR_FEATURES] if c not in df]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1")

    X_train, X_test, y_train, y_test = train_test_split(
        df[SENSOR_FEATURES], df[TARGET], test_size=TEST_SIZE,
        stratify=df[TARGET], random_state=RANDOM_STATE,
    )
    print(f"Loaded {len(df):,} observations from {args.data}")
    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    model = DecisionTreeMaintenanceModel(tuning={**TUNING, "n_iter": args.n_iter})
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
