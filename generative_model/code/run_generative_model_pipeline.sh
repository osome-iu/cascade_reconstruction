#!/bin/bash

# Purpose:
#   Run the generative-model pipeline: generate synthetic ground-truth cascades across a
#   grid of beta values, reconstruct each set with TID, and measure how well TID recovers
#   the known truth. See individual scripts for details.
#
# Inputs:
#   None
#
# Output:
#   See individual scripts for information about their respective outputs. Everything is
#   written beneath data/generative_model/
#
# How to call:
#   ```
#   bash run_generative_model_pipeline.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

BETA_VALUES="0.0 0.05 0.1 0.2 0.3 0.5 0.7 0.9"

for BETA in $BETA_VALUES; do
    python 001_generate_synthetic_cascades.py --beta "$BETA"
    echo "001_generate_synthetic_cascades.py (beta = $BETA) completed."
    python 002_reconstruct_synthetic_tid.py --beta "$BETA"
    echo "002_reconstruct_synthetic_tid.py (beta = $BETA) completed."
done

python 003_calculate_tid_jaccard.py; echo "003_calculate_tid_jaccard.py completed."

echo "All generative model scripts completed."
