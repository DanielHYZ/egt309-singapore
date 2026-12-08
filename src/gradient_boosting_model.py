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
7. Ranks the sensors by permutation importance on the test set.
8. Writes the result files to ``saved_model/``: metrics CSV, feature-importance CSV and
   confusion-matrix PNG (the same three files as the other models).
9. Saves the fitted pipeline and its threshold to ``saved_model/gradient_boosting.joblib``.

Design choices (kept the same as the other models so they compare fairly)
-------------------------------------------------------------------------
* Shared code: loading, cleaning, the train/test split, the CV folds, the alert threshold,
  the metrics, feature importance, the result files and the logging setup all come from
  common.py, so every model does them the same way.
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
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

# Shared code, imported (not copied) so every model does these steps the same way
from common import (CONFIG, FeatureBuilder, compute_feature_importance, compute_metrics,
                    load_data, make_folds, oof_threshold, resolve, save_result_files,
                    setup_logging, split_data)

# Log messages show the time and level, e.g. "13:45:02 INFO Best params: ..."
setup_logging()
logger = logging.getLogger(__name__)

# %% 2. Settings (all tunable values live in config.yaml, not inside the code below)
GB_CFG = CONFIG["gradient_boosting"]        # this model's section of config.yaml
RANDOM_STATE = CONFIG["random_state"]       # same seed as the other models -> same train/test rows
SENSOR_FEATURES = CONFIG["data"]["sensors"]
MODEL_PATH = resolve(GB_CFG["model_path"])

GB_PARAMS = {**GB_CFG["params"], "random_state": RANDOM_STATE}  # fixed settings, not tuned
PARAM_SPACE = GB_CFG["param_space"]         # searched by RandomizedSearchCV
TUNING = GB_CFG["tuning"]                   # n_iter, cv_folds, scoring
THRESHOLD_BETA = CONFIG["threshold_beta"]   # F-beta used to choose the alert threshold
                                            # (1.0 = F1, 2.0 = recall counts twice as much)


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
        # Stratified folds keep the ~20% positive rate in every fold (same folds as the others)
        cv = make_folds({"random_state": self.random_state}, self.tuning["cv_folds"])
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
        self.threshold_ = oof_threshold(self.pipeline_, X, y, cv, self.beta)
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

        Returns the dict from common.compute_metrics: pr_auc, roc_auc, then accuracy,
        precision, recall and f1 at the tuned threshold, the threshold itself and
        tn, fp, fn, tp.
        """
        return compute_metrics(y, self.predict_proba(X), self.threshold_)

    def feature_importance(self, X: pd.DataFrame, y) -> pd.DataFrame:
        """
        Rank the sensors by permutation importance on data the model has not seen (the test set).

        Each sensor column is shuffled in turn and the drop in PR-AUC is measured: a big drop
        means the model relies on that sensor. Uses common.compute_feature_importance with the
        settings in config.yaml, so the table compares directly with the other models.

        Returns a DataFrame with feature, importance and std, most important first.
        """
        return compute_feature_importance(self.pipeline_, X[SENSOR_FEATURES], y, CONFIG)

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


# %% 4. Run: load -> split -> train -> evaluate -> feature importance -> save
# Only runs when the file is executed directly, not when it is imported elsewhere
if __name__ == "__main__":
    df = load_data(CONFIG["data"]["path"], CONFIG["data"]["table"])
    # common.split_data: same rows, seed, size and stratification as the other models
    X_train, X_test, y_train, y_test = split_data(df, CONFIG)

    model = GradientBoostingMaintenanceModel().fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    print(pd.Series(metrics).round(4).to_string())
    importance = model.feature_importance(X_test, y_test)
    print(importance.round(4).to_string(index=False))
    print(f"Result files saved to "
          f"{save_result_files('gradient_boosting', metrics, importance, MODEL_PATH.parent)}")
    print(f"Model saved to {model.save()}")
