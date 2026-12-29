#!/bin/bash

# Purpose:
#   Run the midterm analysis pipeline. See individual scripts for details.
#
# Approximate runtimes (16-core machine):
#   001 (reconstruction): ~2 days (parallel; resumable). 002-008: hours in total.
#   010 (community detection): ~4 days on ONE core, and it writes its results only at
#   the very end — an interrupted run must start over, so let it run to completion.
#
# Inputs:
#   None
#
# Output:
#   See the individual scripts for details on their output. Everything is written beneath
#   data/midterm/.
#
# How to call:
#   ```
#   bash run_midterm_analysis.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

# Run the Python scripts
python 001_reconstruct_all_cascades.py; echo "001_reconstruct_all_cascades.py completed."
python 002_generate_networks.py; echo "002_generate_networks.py completed."
python 003_calculate_node_centralities.py; echo "003_calculate_node_centralities.py completed."
python 004_generate_naive_network.py; echo "004_generate_naive_network.py completed."
python 005_calculate_naive_net_node_centralities.py; echo "005_calculate_naive_net_node_centralities.py completed."
python 006_calculate_centrality_jaccard.py; echo "006_calculate_centrality_jaccard.py completed."
python 007_calculate_strength_change.py; echo "007_calculate_strength_change.py completed."
python 008_calculate_naive_reconstructed_strength_correlations.py; echo "008_calculate_naive_reconstructed_strength_correlations.py completed."
python 010_detect_communities.py; echo "010_detect_communities.py completed."

echo "Midterm analysis pipeline completed."
echo ""
echo ""
echo ""
