# egt309-singapore

Predictive maintenance for EGT309 Project 1: predict `maintenance_required` (0 = no, 1 = yes) from machine sensor readings, so that an alert can be raised before unscheduled downtime.

## Group
Group name: <team name>
Members: Daniel <full name>, Brendan <full name>, Jayden <full name>

## Who wrote what
| File | Author |
|---|---|
| eda.ipynb | Brendan |
| src/random_forest_model.py | Brendan |
| src/decision_tree_model.py | Jayden |
| src/gradient_boosting_model.py | Daniel |
| src/common.py (shared code; `load_data` and `FeatureBuilder` moved from random_forest_model.py) | Daniel |
| config.yaml (shared settings and Gradient Boosting by Daniel, Random Forest by Brendan, Decision Tree by Jayden) | Daniel, Brendan, Jayden |
| Dockerfile, docker-compose.yaml, run.sh, .gitignore, .gitattributes (development environment and pipeline) | Daniel |
| Project folder structure | Jayden |

## Development environment (Docker)
Requires Docker Desktop. From the project root:
```
docker build -t egt309-dev .
docker run --rm -it -p 8888:8888 -v "${PWD}:/app" egt309-dev
```
Open the `http://127.0.0.1:8888/lab?token=...` link printed in the terminal.
`-v` mounts the project folder into the container, so edits are saved to your own copy.
(On Mac/Linux/WSL use `"$(pwd):/app"`.)

Or with Docker Compose (`docker-compose.yaml`, same image, port and folder mount):
```
docker compose up --build
```
This starts JupyterLab. To run the models with Compose, see Running the pipeline below.

## Data
`data/proj_machine_readings.csv` is included in the repository: 100,000 readings (one per minute, 50 machines, 1 Jan to 11 Mar 2025), 13 columns.

## Running the pipeline
From the project root, with Docker Compose:
```
docker compose run --rm pipeline
docker compose run --rm pipeline python src/gradient_boosting_model.py
```
- The first command runs `run.sh`: all three models, one after another, stopping at the first error. Anyone can reproduce every result with this one command.
- The second runs just one model (or `random_forest_model.py` / `decision_tree_model.py`). Anything after `pipeline` replaces the default `bash run.sh` command.

Fitted models and outputs are written to `saved_model/` (kept out of git). Every model writes the same three result files in the same format: `<model>_metrics.csv`, `<model>_feature_importance.csv` and `<model>_confusion_matrix.png`. The random forest and decision tree also draw a tree diagram.
Settings are in `config.yaml`: the shared ones (data path, seed, test size, alert-threshold beta, feature-importance settings) and one section per model, which that model reads.
`src/common.py` also holds the code the models share (loading, cleaning, the stratified train/test split, the CV folds, the out-of-fold alert threshold, the metrics, permutation feature importance, the result files and the logging setup), so they are trained and scored on the same rows in the same way.

## Key EDA findings
- **Target:** 19.7% of readings need maintenance (about 1 in 5), so plain accuracy is misleading.
- **Missing values:** only `temperature` (14%). The gaps are not linked to the target, machine, status or time (all chi-square p > 0.3).
- **Negative vibration (6.7%):** the absolute values have the same distribution as the positive readings (KS p = 0.58), so they are sign flips.
- **Leakage in the derived columns:** each of these means maintenance in 100% of rows:
  `machine_status = 2` (failure), any `failure_type` other than Normal, `anomaly_flag = 1`, `downtime_risk > 0`.
  They describe a failure or anomaly that has already been detected, so they are not used as inputs.
  `predicted_remaining_life` looks useful overall (AUC 0.765 on its own), but among non-anomaly rows its AUC is only 0.586, so it adds almost nothing beyond the sensors and is also left out.
- **Two kinds of positive case:** 45.3% of readings needing maintenance are anomaly-flagged "obvious" cases; the rest look like normal readings. This limits recall for every model (see Evaluation metrics).
- **Only two sensors carry signal:** every reading above 90 °C (6.8% of observed temperatures) or above 80 mm/s of vibration (2.3% of readings) is an anomaly. `humidity`, `pressure` and `energy_consumption` are flat and uniform, show no link to the target, and the five sensors are essentially uncorrelated with each other (|r| ≤ 0.01).
- **No machine, calendar or time effect:** the maintenance rate does not depend on `machine_id`, hour or weekday (chi-square p = 0.24, 0.35 and 0.72) and is flat over the timeline (19.4% to 19.9% in every fifth, lag-1 autocorrelation 0.001). So a stratified random split is safe and calendar features are left out.
- **Recall limit:** a sensors-only rule (temperature > 90 or vibration > 80) has precision 1.000 but recall only 0.406, because more than half of the maintenance cases look like normal readings. Recall of about 0.4 is therefore the limit for any model that sees only the sensors.

## Feature engineering
Inputs: the five sensors (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`) plus:
- `vibration` replaced by its absolute value (sign flips are recoverable).
- `temperature_missing` (0/1) flag, so a model can still use the fact that the reading was missing.
- Missing `temperature` filled with the median learned from the training data only (random forest, decision tree). Gradient boosting handles missing values natively, so it skips this step.

## Models and tuning
All models use class weighting for the 80/20 imbalance.

**Gradient boosting** (`HistGradientBoostingClassifier`): builds trees one after another, each correcting the previous ones' mistakes, so it mainly reduces bias; strong on tabular data and handles missing temperature natively. Tuned with RandomizedSearchCV (10 combinations, 3-fold stratified CV, scored on PR-AUC) over `learning_rate`, `max_depth`, `max_iter` and `min_samples_leaf`. Early stopping halted at about 126 trees, so a `max_iter` above that has no effect. The alert threshold is chosen to maximise F1 on out-of-fold training predictions, never on the test set. Permutation importance on the test set shows that `temperature` (0.290) and `vibration` (0.162) carry almost all the signal; shuffling each of the other sensors changes PR-AUC by less than 0.003.

**Random forest** (`RandomForestClassifier`): builds 200 decision trees, each trained on a random resample of the rows and allowed to consider only a random share of the columns at every split, then averages their votes. Averaging many different trees mainly reduces variance (overfitting), which is the weakness of a single decision tree. We chose it because the EDA shows the maintenance signal is threshold-like (for example, every reading above 90 °C is an anomaly), which trees capture without any scaling (the first split of a tree in the forest is `temperature` at about 90 °C, the next is `vibration` at about 80); because it tolerates the columns that carry no signal (`humidity`, `pressure` and `energy_consumption` are not linked to the target); and because it gives feature importance, which the problem statement asks for. It uses `class_weight="balanced_subsample"` for the 80/20 imbalance. Tuning has two stages, both scored on PR-AUC with 3-fold stratified CV on a stratified 30,000-row sample for speed: a **coarse** RandomizedSearchCV (8 combinations) over `max_depth`, `min_samples_leaf` and `max_features`, then a **fine** search (10 combinations) in a small neighbourhood around the coarse winner (whole numbers at about ±30%, `max_features` at ±0.1), which is kept only if it scores better on the same folds. `n_estimators` is fixed at 200. The coarse stage chose `max_depth` 6, `min_samples_leaf` 50, `max_features` 0.6 (CV PR-AUC 0.615) and the fine stage improved this slightly to `max_depth` 4, `min_samples_leaf` 65, `max_features` 0.7 (CV PR-AUC 0.617). The gain is tiny, so the score is flat around the optimum; both settings are shallow and heavily regularised, which suggests deeper trees would mostly memorise noise from the uninformative sensors. The alert threshold (0.497) is chosen to maximise F1 on out-of-fold training predictions, never on the test set. Permutation importance on the test set (drop in PR-AUC when a column is shuffled) shows that `temperature` (0.360) and `vibration` (0.115) carry almost all the signal; `humidity`, `pressure` and `energy_consumption` each change PR-AUC by less than 0.001, so they add nothing. Outputs are saved in `saved_model/` like the decision tree: `random_forest_metrics.csv`, `random_forest_feature_importance.csv`, `random_forest_confusion_matrix.png`, `random_forest_structure.png` (one tree from the forest), plus `random_forest_results.png` (importance and precision-recall curve).

**Decision tree** (`DecisionTreeClassifier`): learns a single set of if–then rules from the five sensor readings and the missing-temperature flag. Each split compares a feature with a threshold, which lets the tree capture patterns such as maintenance risk rising above a particular temperature or vibration level. The tree diagram makes those rules easy to inspect. The model uses balanced class weights and median imputation fitted within the training folds.

RandomizedSearchCV tests eight combinations with three stratified folds, using average precision to select the best model. The search varies the split criterion, maximum depth, minimum samples per split and leaf, and pruning strength (`ccp_alpha`). The selected tree uses entropy, a maximum depth of 10, at least five samples per split and two per leaf, and `ccp_alpha=0.0001` (CV PR-AUC 0.587). The alert threshold maximises F1 on out-of-fold training predictions. The held-out set is used for final evaluation.

## Evaluation metrics
- **PR-AUC (average precision)** is the main score for comparing models: it does not depend on the alert threshold and suits imbalanced data (random guessing scores about 0.20).
- **Recall** on the maintenance class matters most for an alert system: a missed machine means unplanned downtime, while a false alarm only costs an unnecessary check. Precision and F1 are reported alongside it.

## Results
The test set contains 20,000 readings from the stratified split in `src/common.py`, using seed 42 from `config.yaml`. An alert is raised when the model's maintenance score reaches its tuned threshold. Accuracy uses all test readings, and precision, recall and F1 describe the maintenance class. PR-AUC and ROC-AUC use the scores across thresholds.

| Model | Accuracy | PR-AUC | ROC-AUC | Recall | Precision | F1 | Alert threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random forest | 0.8817 | 0.6105 | 0.7221 | 0.4006 | 0.9962 | 0.5714 | 0.5083 |
| Decision tree | 0.8818 | 0.5749 | 0.7213 | 0.3998 | 1.0000 | 0.5713 | 0.9607 |
| Gradient boosting | 0.8805 | 0.6064 | 0.7147 | 0.3978 | 0.9886 | 0.5673 | 0.6861 |

At its tuned threshold of 0.961, the Decision Tree caught 1,575 of 3,939 maintenance cases, missed 2,364, and raised zero false alarms on the test set. Shuffling `temperature` dropped PR-AUC by 0.328, and shuffling `vibration` dropped it by 0.149. Shuffling each of the other sensors changed PR-AUC by less than 0.002.
