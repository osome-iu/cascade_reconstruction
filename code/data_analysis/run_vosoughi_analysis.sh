#!/bin/bash

# Purpose:
#   Run the Vosoughi data analysis pipeline. See individual scripts for details.
#
# Approximate runtimes (16-core machine):
#   PDI reconstruction: ~4-5 days (parallel; resumable). TID reconstructions: minutes.
#   Cascade metrics: ~6 h. Similarity: ~5 h per run x 30 runs / N_PARALLEL.
#
# Inputs:
#   None
#
# Output:
#   See individual scripts for information about their respective outputs. Reconstructed
#   cascades and aggregate metrics are written beneath data/vosoughi/.
#
# How to call:
#   ```
#   bash run_vosoughi_analysis.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

GAMMA_DIRS="gamma_0_25 gamma_0_5 gamma_0_75"
ALPHA_DIRS="alpha_1_1 alpha_1_5 alpha_2_0 alpha_2_5 alpha_3_0"

# Reconstruct all cascades (PDI and TID)
python reconstruct_all_cascades.py --type vosoughi; echo "reconstruct_all_cascades.py completed."
python reconstruct_cascades_time_inferred_diffusion.py; echo "reconstruct_cascades_time_inferred_diffusion.py completed."

# Cascade-level structural metrics
python calculate_cascade_metrics.py --type vosoughi; echo "calculate_cascade_metrics.py completed."
python calculate_cascade_metrics_tid.py; echo "calculate_cascade_metrics_tid.py completed."

# Cascade similarity, for every parameter setting and both comparison families.
# The 30 runs are independent and deterministically seeded per (gamma, alpha, mode,
# cascade), so they are executed in parallel; N_PARALLEL caps concurrency (each run
# needs ~1 GB RAM and one core; lower it on smaller machines — results are identical
# at any concurrency, including 1).
N_PARALLEL=10
for GAMMA in $GAMMA_DIRS; do
    for ALPHA in $ALPHA_DIRS; do
        echo "--type vosoughi --gamma $GAMMA --alpha $ALPHA"
        echo "--type vosoughi --gamma $GAMMA --alpha $ALPHA --tid"
    done
done | xargs -P "$N_PARALLEL" -L 1 python calculate_cascade_similarity_metrics.py
echo "calculate_cascade_similarity_metrics.py completed."

echo "All Vosoughi scripts completed."
echo ""
echo ""
echo ""
