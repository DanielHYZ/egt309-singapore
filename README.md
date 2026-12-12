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
| src/common.py (shared code; `load_data` and `FeatureBuilder` moved from random_forest_model.py) | Daniel, Brendan |
| config.yaml (shared settings and Gradient Boosting by Daniel, Random Forest by Brendan, Decision Tree by Jayden) | Daniel, Brendan, Jayden |
| Dockerfile, docker-compose.yaml, run.sh, .gitignore, .gitattributes (development environment and pipeline) | Daniel, Jayden |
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

Start Docker Desktop and run these commands from the project root. To build the pipeline image before the first run or after changing dependencies, use `docker compose build pipeline`.

| Model selection | Command |
|---|---|
| Decision Tree only | `docker compose run --rm pipeline dt` |
| Random Forest only | `docker compose run --rm pipeline rf` |
| Gradient Boosting only | `docker compose run --rm pipeline gb` |
| All three | `docker compose run --rm pipeline` |
| Decision Tree + Random Forest | `docker compose run --rm pipeline dt rf` |

Compose passes the selectors to `run.sh`. Selected models run in the order given. The default order is Decision Tree, Random Forest, then Gradient Boosting.

If a model fails, the script continues with the remaining selections and returns exit code 1 after all have been attempted. Each run replaces `saved_model/pipeline_status.csv` with the selected models' statuses and exit codes.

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
- **Only two sensors carry signal:** every reading above 90 °C (6.8% of observed temperatures) or above 80 mm/s of vibration (2.3% of readings) is an anomaly. `humidity`, `pressure` and `energy_consumption` are flat and uniform, show no link to the target, and the five sensors are essentially uncorrelated with each other (|r| ≤ 0.01).
- **No machine, calendar or time effect:** the maintenance rate does not depend on `machine_id`, hour or weekday (chi-square p = 0.24, 0.35 and 0.72) and is flat over the timeline (19.4% to 19.9% in every fifth, lag-1 autocorrelation 0.001). So a stratified random split is safe and calendar features are left out.
- **Recall limit:** only 45.3% of readings needing maintenance are anomaly-flagged "obvious" cases; the other 54.7% look like normal readings on every sensor. A sensors-only rule (temperature > 90 or vibration > 80) has precision 1.000 but recall only 0.406, so recall of about 0.4 is the limit for any model that sees only the sensors (see Results).

## Feature engineering
Inputs: the five sensors (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`) plus:
- `vibration` replaced by its absolute value (sign flips are recoverable).
- `temperature_missing` (0/1) flag, so a model can still use the fact that the reading was missing.
- Missing `temperature` filled with the median learned from the training data only (random forest, decision tree). Gradient boosting handles missing values natively, so it skips this step.

## Models and tuning
All three models use class weights for the 80/20 imbalance and are tuned with RandomizedSearchCV (3-fold stratified CV, scored on PR-AUC). Each alert threshold maximises F1 on out-of-fold training predictions, so the test set is only used for the final scores. Feature importance is the drop in test PR-AUC when one sensor is shuffled; in every model `temperature` and `vibration` carry almost all the signal.

**Gradient boosting** (`HistGradientBoostingClassifier`): builds trees one after another, each correcting the previous ones' mistakes, so it mainly reduces bias; strong on tabular data and handles missing temperature natively. The search (10 combinations) over `learning_rate`, `max_depth`, `max_iter` and `min_samples_leaf` chose `learning_rate` 0.05, no depth limit, `max_iter` 200 and `min_samples_leaf` 20 (CV PR-AUC 0.615). Early stopping halted at 126 trees. Importance: `temperature` 0.290, `vibration` 0.162, each other sensor under 0.003.

**Random forest** (`RandomForestClassifier`): builds 200 decision trees, each on a random resample of the rows and a random share of the columns at every split, and averages their votes; averaging mainly reduces variance (overfitting), the weakness of a single tree. We chose it because the EDA shows the signal is threshold-like (every reading above 90 °C is an anomaly), which trees capture without scaling (the first split of a tree in the forest is `temperature` at about 90 °C, the next `vibration` at about 80); because it tolerates the three sensors that carry no signal; and because it gives feature importance, which the problem statement asks for. It uses `class_weight="balanced_subsample"`. The search (8 combinations, on a stratified 30,000-row sample for speed) over `max_depth`, `min_samples_leaf` and `max_features` chose `max_depth` 6, `min_samples_leaf` 50 and `max_features` 0.6 (CV PR-AUC 0.615): shallow, heavily regularised trees, which suggests deeper ones would mostly memorise noise from the uninformative sensors. An optional finer second search around the winner (`fine_tune: true` in `config.yaml`) is switched off. Importance: `temperature` 0.360, `vibration` 0.115, each other sensor under 0.001.

**Decision tree** (`DecisionTreeClassifier`): learns a single set of if–then rules from the five sensor readings and the missing-temperature flag. Each split compares a feature with a threshold, which captures patterns such as maintenance risk rising above a particular temperature or vibration level, and the tree diagram makes those rules easy to inspect. The search (8 combinations) over the split criterion, maximum depth, minimum samples per split and leaf, and pruning strength (`ccp_alpha`) chose entropy, a maximum depth of 10, at least five samples per split and two per leaf, and `ccp_alpha=0.0001` (CV PR-AUC 0.587). Importance: `temperature` 0.328, `vibration` 0.149, each other sensor under 0.002.

## Evaluation metrics
- **PR-AUC (average precision)** is the main score for comparing models: it does not depend on the alert threshold and suits imbalanced data (random guessing scores about 0.20).
- **Recall** on the maintenance class matters most for an alert system: a missed machine means unplanned downtime, while a false alarm only costs an unnecessary check. Precision and F1 are reported alongside it.
- **Alert threshold:** chosen to maximise F1, which weighs precision and recall equally. Favouring recall (e.g. `threshold_beta: 2` in `config.yaml` for F2) would mostly add false alarms, because beyond the obvious cases the models cannot tell maintenance cases from normal readings (see Results).

## Results
Test set: 20,000 readings from the stratified split in `src/common.py` (seed 42). Precision, recall and F1 are for the maintenance class at each model's alert threshold; PR-AUC and ROC-AUC use the scores across all thresholds.

| Model | Accuracy | PR-AUC | ROC-AUC | Recall | Precision | F1 | Alert threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random forest | 0.8817 | 0.6105 | 0.7221 | 0.4006 | 0.9962 | 0.5714 | 0.5083 |
| Decision tree | 0.8818 | 0.5749 | 0.7213 | 0.3998 | 1.0000 | 0.5713 | 0.9607 |
| Gradient boosting | 0.8805 | 0.6064 | 0.7147 | 0.3978 | 0.9886 | 0.5673 | 0.6861 |

| Model | Caught (of 3,939) | Missed | False alarms | CV PR-AUC |
|---|---:|---:|---:|---:|
| Random forest | 1,578 | 2,361 | 6 | 0.6153 |
| Decision tree | 1,575 | 2,364 | 0 | 0.5871 |
| Gradient boosting | 1,567 | 2,372 | 18 | 0.6148 |
| Rule: temperature > 90 or abs(vibration) > 80 | 1,575 | 2,364 | 0 | n/a |

Baselines on the same test set: never raising an alert scores accuracy 0.803; alerting on every reading gives recall 1.000, precision 0.197, F1 0.329; random ranking gives PR-AUC 0.197.

All three models raise almost the same alerts as the two-threshold rule in the last row (the random forest's differ on 9 of the 20,000 test readings, gradient boosting's on 32, the decision tree's on none): the models found the cut-offs from the data on their own. CV and test PR-AUC are within about 0.01 for every model, so tuning did not overfit. Recall stops at about 0.40 because the missed cases look like normal readings: 2,171 of the 2,364 are not anomaly cases, and the other 193 are anomaly cases whose temperature reading is missing. On the readings the rule does not flag, the models rank maintenance cases only slightly better than chance (PR-AUC 0.14 to 0.15, against 0.128), so more tuning cannot raise recall.

**Recommended model:** the decision tree. It catches as many cases as the other two, raised no false alarms on the test set, trains in seconds, and its if-then rules can be read and checked by the maintenance team. Its PR-AUC is the lowest (0.575), but only because it gives large groups of readings the same score, and PR-AUC gives no credit for any order within a tied group; with those ties broken at random it scores 0.610, level with the random forest (0.611).

## Project structure
```
config.yaml            settings for every model
data/                  the machine readings CSV
eda.ipynb              exploratory data analysis
src/common.py          code shared by all three models
src/*_model.py         one file per model
saved_model/           fitted models and result files (written by the run, not in git)
run.sh                 runs all three models
Dockerfile, docker-compose.yaml, requirements.txt   environment
```

## Limitations and next steps
- **Recall is limited by the data, not the models:** most missed cases look like normal readings (see Key EDA findings), so more tuning or other models will not catch them. That needs new information, such as other sensors or maintenance logs.
- **Missing temperature:** 193 missed cases are anomalies whose temperature reading is missing. Recording temperature reliably would probably raise recall from 0.40 to about 0.45.
