#!/bin/bash

set -euo pipefail

echo "EUOS25 pipeline: base -> stack -> final"
echo "--------------------------------------"

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]]; then
    echo "Note: activate conda env 'euos25_final' before running."
fi

SKIP_BASE_MODELS=false
SKIP_STACKING=false
SKIP_FINAL=false
REGEN_FEATURES=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-base-models)
            SKIP_BASE_MODELS=true
            shift
            ;;
        --skip-stacking)
            SKIP_STACKING=true
            shift
            ;;
        --skip-final)
            SKIP_FINAL=true
            shift
            ;;
        --regen-features)
            REGEN_FEATURES=true
            shift
            ;;
        --help)
            echo "Usage: ./run_full_pipeline.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --skip-base-models    Skip base model training"
            echo "  --skip-stacking       Skip stacking"
            echo "  --skip-final          Skip final training"
            echo "  --regen-features      Regenerate RDKit features"
            echo "  --help                Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

cd "$(dirname "$0")"

if [ "$REGEN_FEATURES" = true ]; then
    echo ""
    echo "Step 0/3: Generate RDKit features"
    echo "--------------------------------"
    python scripts/generate_rdkit_features.py \
        --data-dir data \
        --features-dir features
fi

echo ""
echo "Step 1/3: Train base models"
echo "---------------------------"
if [ "$SKIP_BASE_MODELS" = true ]; then
    echo "Skipping base model training"
else
    python scripts/train_base_models.py \
        --data-dir data \
        --features-dir features \
        --models-dir models/base \
        --source-submissions-dir source_submissions \
        --n-folds 5 \
        --random-state 42
fi

echo ""
echo "Step 2/3: Stack submissions"
echo "---------------------------"
if [ "$SKIP_STACKING" = true ]; then
    echo "Skipping stacking"
else
    python scripts/stack_submissions.py \
        --source-submissions-dir source_submissions \
        --data-dir data \
        --models-dir models/base \
        --output-dir output \
        --source-names source1 source2 source3 \
        --random-state 42
fi

echo ""
echo "Step 3/3: Train final models (train + leaderboard)"
echo "-------------------------------------------------"
if [ "$SKIP_FINAL" = true ]; then
    echo "Skipping final training"
else
    python scripts/train_final.py \
        --data-dir data \
        --features-dir features \
        --models-dir models/final \
        --output-dir output \
        --random-state 42
fi

echo ""
echo "Pipeline complete."
echo "Final submission: output/submission_final.csv"
