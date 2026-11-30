"""
Gradient Boosting model for predicting ``maintenance_required`` (EGT309 Project 1).

What this file does
-------------------
1. Loads the machine readings (CSV or SQLite) with ``load_data``.
2. Splits them 80/20 into train and test sets, stratified on the target.
3. Builds a pipeline: ``FeatureBuilder`` (cleaning) -> ``HistGradientBoostingClassifier``.
4. Tunes the boosting hyper-parameters with ``RandomizedSearchCV`` on the training set only.
5. Chooses the alert threshold from out-of-fold predictions on the training set.
6. Evaluates the tuned model on the untouched test set.
7. Saves the fitted pipeline and its threshold to ``saved_model/gradient_boosting.joblib``.

Design choices (kept the same as random_forest_model.py so the models compare fairly)
------------------------------------------------------------------------------------
* Inputs: the five sensor readings only. The derived columns (machine_status, anomaly_flag,
  failure_type, predicted_remaining_life, downtime_risk) reproduce the target, so they leak it.
* Cleaning: ``FeatureBuilder`` takes abs(vibration) (negative values are sign flips) and adds a
  ``temperature_missing`` flag.
* No imputer: HistGradientBoostingClassifier handles missing values itself, by learning at
  every split which side the missing rows should go to.
* Imbalance (~20% positive): ``class_weight="balanced"`` makes each missed maintenance case
  cost more during training, without throwing any rows away.
* Alert threshold: instead of a fixed 0.5 cut-off, the probability cut-off that maximises
  F-beta is chosen from cross-validated predictions, so the test set is never used for it.

Run from the project root:  python src/gradient_boosting_model.py
"""

# %% 1. Imports
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

# Shared cleaning step and data loader, imported (not copied) so the code is not repeated
from random_forest_model import FeatureBuilder, load_data

# Log messages show the time and level, e.g. "13:45:02 INFO Best params: ..."
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# %% 2. Settings (all tunable values live here, not inside the code below)
RANDOM_STATE = 69                   # same seed as the other models -> same train/test rows
TARGET = "maintenance_required"     # 0 = no maintenance needed, 1 = maintenance needed
SENSOR_FEATURES = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
DATA_PATH = "data/proj_machine_readings.csv"
TEST_SIZE = 0.2                     # 20% of rows held back for the final test
MODEL_PATH = Path("saved_model/gradient_boosting.joblib")

GB_PARAMS = {                       # fixed settings, not tuned
    "class_weight": "balanced",     # handles the 80/20 imbalance
    "early_stopping": True,         # stop adding trees when the validation score stops improving
    "random_state": RANDOM_STATE,
}
PARAM_SPACE = {                     # searched by RandomizedSearchCV
    #   learning_rate    : how big a step each new tree takes (small = slower but safer)
    #   max_depth        : how deep each tree may grow (None = no limit)
    #   max_iter         : how many trees to build, one after another
    #   min_samples_leaf : fewest rows allowed in a leaf (bigger = less overfitting)
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 8, None],
    "max_iter": [100, 200, 300, 500],  # an upper limit: early stopping may stop sooner
    "min_samples_leaf": [10, 20, 50, 100],
}
TUNING = {
    "n_iter": 10,                   # number of random combinations to try
    "cv_folds": 3,                  # cross-validation folds per combination
    "scoring": "average_precision", # PR-AUC: suits imbalanced data, threshold-free
}
THRESHOLD_BETA = 1.0                # F-beta used to choose the alert threshold:
                                    # 1.0 = precision and recall equally important (F1),
                                    # 2.0 = recall counts twice as much (F2)


# %% 3. The model
class GradientBoostingMaintenanceModel:
    """
    Gradient Boosting alert model for predicting ``maintenance_required``.

    Boosting builds trees one after another; each new tree focuses on the rows the
    previous trees got wrong, so the model mainly reduces bias (underfitting).

    Parameters
    ----------
    gb_params : dict, optional
        Fixed settings passed to HistGradientBoostingClassifier. Defaults to GB_PARAMS.
    param_space : dict, optional
        Hyper-parameter values to search. Defaults to PARAM_SPACE.
    tuning : dict, optional
        Search settings (n_iter, cv_folds, scoring). Defaults to TUNING.
    beta : float
        F-beta used to choose the alert threshold. Defaults to THRESHOLD_BETA.
    random_state : int
        Seed for the cross-validation folds and the random search.

    Attributes (set by ``fit``)
    ---------------------------
    pipeline_ : sklearn Pipeline
        The tuned pipeline, refitted on all the training data.
    best_params_ : dict
        The winning hyper-parameter combination.
    threshold_ : float
        Probability at or above which a reading raises a maintenance alert.
    """

    def __init__(self, gb_params=None, param_space=None, tuning=None,
                 beta=THRESHOLD_BETA, random_state=RANDOM_STATE):
        """Store the settings. Nothing is trained until ``fit`` is called."""
        self.gb_params = gb_params or GB_PARAMS
        self.param_space = param_space or PARAM_SPACE
        self.tuning = tuning or TUNING
        self.beta = beta
        self.random_state = random_state
        self.pipeline_ = None       # trailing underscore = only exists after fitting
        self.best_params_ = {}
        self.threshold_ = 0.5       # replaced by the tuned value in fit()

    def _build_pipeline(self) -> Pipeline:
        """
        Return an untrained pipeline: cleaning step, then the boosting model.

        Putting both steps in one Pipeline means cross-validation repeats the
        cleaning inside every fold, so no information leaks from the validation fold.
        """
        # No SimpleImputer step: HistGradientBoostingClassifier accepts NaN directly and, at
        # every split, learns whether rows with a missing value do better going left or right.
        # The step names matter: the search refers to "model__learning_rate" etc.
        return Pipeline([
            ("features", FeatureBuilder()),
            ("model", HistGradientBoostingClassifier(**self.gb_params)),
        ])

    def _best_threshold(self, y_true, proba) -> float:
        """
        Return the probability cut-off that maximises F-beta.

        precision_recall_curve tries every possible cut-off and gives the precision and
        recall at each one; we compute F-beta for all of them and keep the best.
        """
        precision, recall, thresholds = precision_recall_curve(y_true, proba)
        # The last precision/recall pair has no threshold attached, so drop it
        p, r = precision[:-1], recall[:-1]
        b2 = self.beta ** 2
        denom = b2 * p + r
        # F-beta = (1 + b^2) * P * R / (b^2 * P + R); where the denominator is 0, use 0
        fbeta = np.divide((1 + b2) * p * r, denom, out=np.zeros_like(denom), where=denom > 0)
        return float(thresholds[int(np.argmax(fbeta))])

    def fit(self, X: pd.DataFrame, y) -> "GradientBoostingMaintenanceModel":
        """
        Tune the hyper-parameters with random search on the training data, keep the best,
        then choose the alert threshold.

        Parameters
        ----------
        X : DataFrame containing the sensor columns (extra columns are ignored).
        y : the 0/1 target for the same rows.

        Returns
        -------
        self, so calls can be chained: ``model = GradientBoostingMaintenanceModel().fit(X, y)``
        """
        X = X[SENSOR_FEATURES]
        # Stratified folds keep the ~20% positive rate in every fold
        cv = StratifiedKFold(self.tuning["cv_folds"], shuffle=True,
                             random_state=self.random_state)
        search = RandomizedSearchCV(
            self._build_pipeline(),
            # "model__" prefix = "this setting belongs to the pipeline step named model"
            param_distributions={f"model__{k}": v for k, v in self.param_space.items()},
            n_iter=self.tuning["n_iter"], scoring=self.tuning["scoring"], cv=cv,
            random_state=self.random_state)
        search.fit(X, y)
        self.best_params_ = search.best_params_     # keys keep the "model__" prefix
        self.pipeline_ = search.best_estimator_     # already refitted on all of X (refit=True)
        logger.info("Best params: %s (CV %s = %.4f)", self.best_params_,
                    self.tuning["scoring"], search.best_score_)

        # Out-of-fold predictions: each training row is predicted by a model that did NOT
        # train on it, so the threshold is chosen on "unseen" data without touching the test set.
        # cross_val_predict trains fresh copies of the best pipeline, one per fold.
        oof_proba = cross_val_predict(self.pipeline_, X, y, cv=cv,
                                      method="predict_proba")[:, 1]
        self.threshold_ = self._best_threshold(y, oof_proba)
        logger.info("Alert threshold: %.3f (maximises F%g on out-of-fold predictions)",
                    self.threshold_, self.beta)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability that maintenance is required, for each row of X."""
        return self.pipeline_.predict_proba(X[SENSOR_FEATURES])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """0/1 maintenance alert for each row of X, using the tuned threshold."""
        return (self.predict_proba(X) >= self.threshold_).astype(int)

    def evaluate(self, X: pd.DataFrame, y) -> dict:
        """
        Score the fitted model on data it has not seen (the test set).

        Returns a dict with:
        * pr_auc, roc_auc : threshold-free scores from the predicted probabilities
        * precision, recall, f1 : for the "maintenance" class at the tuned threshold
        * threshold : the cut-off used
        * tn, fp, fn, tp : the confusion matrix counts
        """
        # Probability of class 1 (maintenance needed) for each row
        proba = self.predict_proba(X)
        # 0/1 predictions using the tuned cut-off
        pred = (proba >= self.threshold_).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        logger.info("\n%s", classification_report(
            y, pred, target_names=["no maintenance", "maintenance"], zero_division=0))
        return {
            "pr_auc": average_precision_score(y, proba),
            "roc_auc": roc_auc_score(y, proba),
            "precision": precision_score(y, pred, zero_division=0),  # alerts that were right
            "recall": recall_score(y, pred, zero_division=0),        # real cases caught
            "f1": f1_score(y, pred, zero_division=0),
            "threshold": self.threshold_,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }

    def save(self, path=MODEL_PATH) -> Path:
        """Save the fitted pipeline together with its threshold, creating the folder if needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline_, "threshold": self.threshold_}, path)
        return path

    @classmethod
    def load(cls, path=MODEL_PATH) -> "GradientBoostingMaintenanceModel":
        """Load a model saved with ``save`` so it can predict without retraining."""
        saved = joblib.load(path)
        model = cls()
        model.pipeline_, model.threshold_ = saved["pipeline"], saved["threshold"]
        return model


# %% 4. Run: load -> split -> train -> evaluate -> save
# Only runs when the file is executed directly, not when it is imported elsewhere
if __name__ == "__main__":
    df = load_data(DATA_PATH)
    # Same split as random_forest_model.py: same rows, seed, size and stratification
    X_train, X_test, y_train, y_test = train_test_split(
        df[SENSOR_FEATURES], df[TARGET], test_size=TEST_SIZE,
        stratify=df[TARGET], random_state=RANDOM_STATE)

    model = GradientBoostingMaintenanceModel().fit(X_train, y_train)
    print(pd.Series(model.evaluate(X_test, y_test)).round(4).to_string())
    print(f"Model saved to {model.save()}")
