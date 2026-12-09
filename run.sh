
#!/usr/bin/env bash
# EGT309 Predictive Maintenance Pipeline
# Decision Tree is the baseline model.
# If one model fails, the remaining selected models continue.

set -uo pipefail

# Always run from the project root folder.
cd "$(dirname "$0")" || exit 1

# Show available commands.
usage() {
    echo "Usage: bash run.sh [all | dt | rf | gb]"
    echo ""
    echo "Models:"
    echo "  dt  = Decision Tree (baseline)"
    echo "  rf  = Random Forest"
    echo "  gb  = Gradient Boosting"
    echo "  all = Run all three models"
}

# Convert model shortcuts to full names.
normalize() {
    case "$1" in
        dt|decision-tree)
            echo "decision-tree"
            ;;
        rf|random-forest)
            echo "random-forest"
            ;;
        gb|gradient-boosting)
            echo "gradient-boosting"
            ;;
        *)
            return 1
            ;;
    esac
}

# Display help if requested.
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
fi

# Default: run all three models.
declare -a selected=()

if [[ $# -eq 0 || ( $# -eq 1 && "$1" == "all" ) ]]; then
    selected=(decision-tree random-forest gradient-boosting)
else
    for requested in "$@"; do

        if [[ "$requested" == "all" ]]; then
            echo "Error: Cannot combine 'all' with individual models."
            exit 2
        fi

        if ! model=$(normalize "$requested"); then
            echo "Error: Unknown model '$requested'."
            usage
            exit 2
        fi

        # Prevent running the same model twice.
        already_selected=false

        for existing in "${selected[@]}"; do
            if [[ "$existing" == "$model" ]]; then
                already_selected=true
                break
            fi
        done

        if [[ "$already_selected" == false ]]; then
            selected+=("$model")
        fi
    done
fi

# Prepare output folder and status report.
mkdir -p saved_model

status_file="saved_model/pipeline_status.csv"

echo "model,status,exit_code" > "$status_file"

succeeded=0
failed=0

# Function to execute an individual model.
run_model() {

    local model="$1"
    local script label rc

    case "$model" in

        decision-tree)
            label="Decision Tree (Baseline)"
            script="src/decision_tree_model.py"
            ;;

        random-forest)
            label="Random Forest"
            script="src/random_forest_model.py"
            ;;

        gradient-boosting)
            label="Gradient Boosting"
            script="src/gradient_boosting_model.py"
            ;;
    esac

    echo ""
    echo "======================================"
    echo "Running: $label"
    echo "======================================"

    # Continue even if this model fails.
    if python "$script"; then

        echo "SUCCESS: $label"

        echo "$model,success,0" >> "$status_file"

        succeeded=$((succeeded + 1))

    else

        rc=$?

        echo "FAILED: $label (Exit Code: $rc)"
        echo "Continuing to the next selected model..."

        echo "$model,failed,$rc" >> "$status_file"

        failed=$((failed + 1))

    fi
}

# Execute selected models.
for model in "${selected[@]}"; do
    run_model "$model"
done

# Display final summary.
echo ""
echo "======================================"
echo "         PIPELINE SUMMARY"
echo "======================================"

echo "Models selected: ${#selected[@]}"
echo "Successful: $succeeded"
echo "Failed: $failed"
echo ""
echo "Report saved to: $status_file"

# Report an overall failure only after all models were attempted.
if (( failed > 0 )); then
    echo "Pipeline completed with some failures."
    exit 1
fi

echo "All selected models completed successfully!"
