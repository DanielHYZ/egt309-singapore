#!/usr/bin/env bash
# Runs the whole pipeline (all three models). In Docker: docker compose run --rm pipeline
set -e
python src/random_forest_model.py
python src/gradient_boosting_model.py
python src/decision_tree_model.py
