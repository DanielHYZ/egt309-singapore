"""EGT309 | Decision Tree classifier for predictive machine maintenance.

Goal:
    Predict `maintenance_required` (0 = no, 1 = yes) from sensor readings.

Data source:
    `proj_machine_readings.csv`, either beside this script, in a `data/`
    directory, or selected using `--choose-file` in desktop VS Code.

Cleaning matches the team's EDA notebook:
    * Use the absolute magnitude of vibration measurements.
    * Add an indicator showing where temperature was missing.
    * Fill missing temperature using a median learned from *training* data.

Training:
    Use an 80/20 chronological split and optionally select Decision Tree
    hyperparameters by time-series cross-validation, maximizing F1.

Outputs (saved_model/):
    decision_tree_metrics.csv, decision_tree_feature_importance.csv,
    decision_tree_confusion_matrix.png,
    decision_tree_structure.png.

Examples (run in the VS Code terminal):
    python decision_tree.py --choose-file --skip-tuning
    python decision_tree.py --choose-file --n-iter 30
    python decision_tree.py --data "C:/Users/Me/Downloads/proj_machine_readings.csv"

Note:
    These are local Python commands; GitHub, Git Bash and Docker are optional.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts as PNG without needing a GUI.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

TARGET = "maintenance_required"
SENSORS = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
FEATURES = SENSORS + ["temperature_missing"]
CSV_NAME = "proj_machine_readings.csv"
SCRIPT_DIR = Path(__file__).resolve().parent
# Also support this script being placed inside an existing project's src/ folder.
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
DEFAULT_OUTPUT = PROJECT_DIR / "saved_model"


def find_csv_file(csv_path: Path | None = None, choose_file: bool = False) -> Path:
    """Locate the input CSV without needing a GitHub connection.

    Args:
        csv_path: Optional file specified with ``--data``.
        choose_file: If True, open a Windows file selection dialog.

    Returns:
        Path to the dataset file.

    Raises:
        FileNotFoundError: If no matching CSV was found.
        RuntimeError: If a graphical file picker cannot be opened.

    Presentation point:
        Data ingestion is independent of the model, so the same CSV can
        be used by both Random Forest and Decision Tree.
    """
    if choose_file:
        try:
            from tkinter import Tk, filedialog
            root = Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilename(
                title="Select proj_machine_readings.csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            root.destroy()
        except (ImportError, RuntimeError, OSError) as exc:
            raise RuntimeError("File picker unavailable. Use --data PATH instead.") from exc
        if not selected:
            raise SystemExit("No dataset selected.")
        result = Path(selected)
    elif csv_path is not None:
        result = csv_path.expanduser().resolve()
    else:
        candidates = [
            SCRIPT_DIR / CSV_NAME,
            PROJECT_DIR / "data" / CSV_NAME,
            PROJECT_DIR / CSV_NAME,
            Path.home() / "Downloads" / CSV_NAME,
        ]
        result = next((path for path in candidates if path.is_file()), None)
        if result is None:
            raise FileNotFoundError(
                "Could not find the CSV. Put it next to decision_tree.py, "
                "or run with --choose-file or --data PATH."
            )
    if not result.is_file():
        raise FileNotFoundError(f"CSV does not exist: {result}")
    return result


def load_and_clean_data(path: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Read machine readings and apply the teammate's safe EDA cleaning steps.

    Args:
        path: CSV file path.
        max_rows: If supplied, retain the first N time-ordered observations
            to test the workflow quickly. None uses the entire dataset.

    Returns:
        DataFrame sorted by timestamp, with absolute vibration values and a
        binary temperature-missing indicator. Missing temperatures remain
        missing until the training pipeline's imputer runs.

    Raises:
        ValueError: If essential columns are absent or label values are bad.

    Why:
        The training pipeline learns the temperature median from the
        training fold only, preventing leakage into validation/test data.
    """
    data = pd.read_csv(path)
    required = ["timestamp", TARGET, *SENSORS]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Required CSV columns missing: {missing}")

    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise")
    data = data.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if max_rows is not None:
        if max_rows < 100:
            raise ValueError("--max-rows must be at least 100")
        data = data.iloc[:max_rows].copy()

    for sensor in SENSORS:
        data[sensor] = pd.to_numeric(data[sensor], errors="raise")
    data["temperature_missing"] = data["temperature"].isna().astype("int8")
    data["vibration"] = data["vibration"].abs()

    if data[TARGET].isna().any() or not data[TARGET].isin([0, 1]).all():
        raise ValueError("maintenance_required must be 0 or 1 for every row")
    if data[SENSORS].drop(columns="temperature").isna().any().any():
        raise ValueError("Unexpected missing values in non-temperature sensors")
    if len(data) < 100:
        raise ValueError("At least 100 records are needed for this workflow")
    return data


def make_model(random_state: int = 42) -> Pipeline:
    """Build a Decision Tree and safe numerical imputation pipeline.

    Args:
        random_state: Seed to keep fitted results reproducible.

    Returns:
        Scikit-learn Pipeline containing a median imputer followed by a
        DecisionTreeClassifier with balanced class weights.

    Why Decision Tree:
        The model learns readable if/else decision rules and naturally
        captures nonlinear interactions between sensor measurements.
        Class weighting helps account for less frequent maintenance cases.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            random_state=random_state,
            class_weight="balanced",
        )),
    ])


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    skip_tuning: bool,
    n_iter: int,
    cv_splits: int,
    random_state: int,
    n_jobs: int,
) -> tuple[Pipeline, str, float | None]:
    """Train a baseline tree or tune its hyperparameters on training data.

    Args:
        X_train: Training sensor features.
        y_train: Training maintenance labels (0/1).
        skip_tuning: Train one fixed baseline if True.
        n_iter: Number of randomly sampled parameter combinations.
        cv_splits: Number of time-ordered cross-validation folds.
        random_state: Reproducible random seed.
        n_jobs: Number of CPU cores for tuning (-1 uses all available).

    Returns:
        (fitted pipeline, selected settings description, best validation F1).
        The final element is None if tuning was skipped.

    Why time-series cross-validation:
        Validation periods occur after their respective training periods,
        avoiding training on future observations to predict the past.
    """
    pipeline = make_model(random_state)
    if skip_tuning:
        params = {
            "classifier__max_depth": 12,
            "classifier__min_samples_leaf": 5,
            "classifier__min_samples_split": 10,
        }
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        return pipeline, f"Baseline: {params}", None

    if n_iter < 1 or cv_splits < 2:
        raise ValueError("n_iter must be >=1 and cv_splits must be >=2")
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions={
            "classifier__criterion": ["gini", "entropy"],
            "classifier__max_depth": [4, 6, 8, 12, 16, 20, None],
            "classifier__min_samples_split": [2, 5, 10, 20, 50],
            "classifier__min_samples_leaf": [1, 2, 5, 10, 20],
            "classifier__max_features": [None, "sqrt", 0.8],
            "classifier__ccp_alpha": [0.0, 0.0001, 0.001],
        },
        n_iter=n_iter,
        scoring="f1",
        cv=TimeSeriesSplit(n_splits=cv_splits),
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
        verbose=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, str(search.best_params_), float(search.best_score_)


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, pd.Series, str]:
    """Evaluate predictions on the held-out final 20% of readings.

    Args:
        model: Fitted preprocessing and Decision Tree pipeline.
        X_test: Features from the unseen test period.
        y_test: Actual 0/1 maintenance labels.

    Returns:
        (metric dictionary, predicted labels, classification report).

    Presentation point:
        Recall answers 'Of the machines needing maintenance, how many did
        the model identify?' Precision answers 'How often was an alert right?'
        F1 balances precision and recall.
    """
    predicted = model.predict(X_test)
    scores = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "roc_auc": (roc_auc_score(y_test, scores)
                    if y_test.nunique() == 2 else float("nan")),
    }
    report = classification_report(y_test, predicted, zero_division=0)
    return metrics, pd.Series(predicted, index=y_test.index), report


def save_results(
    model: Pipeline,
    features: list[str],
    y_test: pd.Series,
    predicted: pd.Series,
    metrics: dict,
    settings: str,
    output: Path,
) -> None:
    """Export evaluation metrics and presentation figures (not the model).

    Args:
        model: Final trained classifier Pipeline (used to make plots only).
        features: Input feature names in the fitted order.
        y_test: True maintenance labels for the test readings.
        predicted: Predicted maintenance labels for the test readings.
        metrics: Accuracy, precision, recall, F1 and ROC-AUC scores.
        settings: Baseline or chosen hyperparameter settings.
        output: Destination for model and result files.

    Returns:
        None. Writes CSV metrics and PNG diagrams, but no model or TXT file.

    Presentation point:
        Feature importance describes how much features contribute to
        splitting within this tree; it does NOT establish causation.
        The structure diagram displays only the first three levels of
        the fitted tree to remain readable.
    """
    output.mkdir(parents=True, exist_ok=True)
    tree = model.named_steps["classifier"]
    importance = pd.Series(tree.feature_importances_, index=features).sort_values(ascending=False)

    pd.DataFrame([metrics]).to_csv(output / "decision_tree_metrics.csv", index=False)
    pd.DataFrame({"feature": importance.index, "importance": importance.values}).to_csv(
        output / "decision_tree_feature_importance.csv", index=False
    )

    ConfusionMatrixDisplay(
        confusion_matrix(y_test, predicted, labels=[0, 1]),
        display_labels=["No maintenance", "Maintenance"],
    ).plot(cmap="Blues", values_format="d")
    plt.title("Decision Tree — held-out test readings")
    plt.tight_layout()
    plt.savefig(output / "decision_tree_confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(17, 8))
    plot_tree(
        tree, feature_names=features,
        class_names=["No maintenance", "Maintenance"],
        filled=True, rounded=True, max_depth=3, fontsize=8,
    )
    plt.title("Decision Tree — first 4 levels only")
    plt.tight_layout()
    plt.savefig(output / "decision_tree_structure.png", dpi=140, bbox_inches="tight")
    plt.close()

    print("\nFeature importance (higher means more influential in tree splits):")
    print(importance.to_string())
    print(f"\nSaved evaluation CSVs and charts in: {output}")


def main() -> None:
    """Execute the full Decision Tree machine maintenance prediction workflow.

    Steps:
        1. Find and load the machine sensor CSV.
        2. Apply the teammate's EDA cleaning transformations.
        3. Split readings chronologically (80% training, 20% testing).
        4. Train the tree; optionally tune hyperparameters by F1 score.
        5. Evaluate on unseen readings and display performance metrics.
        6. Save charts, metrics and feature importances (no .pkl or .txt).

    Returns:
        None. Prints training progress and saves CSVs/PNGs to disk.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="CSV file location")
    parser.add_argument("--choose-file", action="store_true", help="Select CSV using a file picker")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Where to save evaluation results and charts")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Use only first N time-ordered rows to test quickly")
    parser.add_argument("--skip-tuning", action="store_true", help="Train baseline only")
    parser.add_argument("--n-iter", type=int, default=20,
                        help="Number of random hyperparameter settings to test")
    parser.add_argument("--cv-splits", type=int, default=3,
                        help="Number of time-series validation folds")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="Parallel tuning workers (-1 uses all CPUs)")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = find_csv_file(args.data, args.choose_file)
    print(f"Reading dataset: {data_path}")
    data = load_and_clean_data(data_path, args.max_rows)
    split_point = int(len(data) * 0.8)
    train, test = data.iloc[:split_point], data.iloc[split_point:]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Rows: {len(data):,} | train: {len(train):,} | test: {len(test):,}")
    print(f"Training class 1: {y_train.mean():.1%} | Testing class 1: {y_test.mean():.1%}")
    print(f"Train period: {train['timestamp'].min()} to {train['timestamp'].max()}")
    print(f"Test period:  {test['timestamp'].min()} to {test['timestamp'].max()}")

    model, settings, cv_f1 = train_model(
        X_train, y_train, args.skip_tuning, args.n_iter,
        args.cv_splits, args.random_state, args.n_jobs,
    )
    print(f"\nChosen hyperparameters: {settings}")
    if cv_f1 is not None:
        print(f"Best cross-validation F1: {cv_f1:.4f}")

    metrics, predicted, report = evaluate_model(model, X_test, y_test)
    print("\n=== Decision Tree TEST metrics ===")
    for name, value in metrics.items():
        print(f"{name:>10}: {value:.4f}")
    print("\n" + report)
    save_results(model, FEATURES, y_test, predicted, metrics,
                 settings, args.output)
    print("Note: sensor feature importance is descriptive, not proof of causation.")


if __name__ == "__main__":
    main()
