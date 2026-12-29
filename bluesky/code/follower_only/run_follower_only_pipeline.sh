#!/bin/bash

# Purpose:
#   Run the follower-only pipeline: build the TID and PDI-follower-only Bluesky resharing
#   networks from the follower graph, then compute the node-influence, community-detection,
#   and cascade-similarity metrics behind the Supplementary Information figures.
#   See individual scripts for details.
#
# Inputs:
#   None
#
# Output:
#   See individual scripts for information about their respective outputs. Everything is
#   written beneath data/bluesky/follower_only/
#
# How to call:
#   ```
#   bash run_follower_only_pipeline.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

# Build the networks
python 001_reconstruct_cascades_tid.py; echo "001_reconstruct_cascades_tid.py completed."
python 002_generate_tid_network.py; echo "002_generate_tid_network.py completed."
python 003_reconstruct_cascades_pdi_follower_only.py; echo "003_reconstruct_cascades_pdi_follower_only.py completed."
python 004_generate_pdi_follower_only_networks.py; echo "004_generate_pdi_follower_only_networks.py completed."

# Node influence
python 005_calculate_node_centralities.py; echo "005_calculate_node_centralities.py completed."
python 006_calculate_centrality_jaccard.py; echo "006_calculate_centrality_jaccard.py completed."
python 007_calculate_strength_change.py; echo "007_calculate_strength_change.py completed."
python 008_calculate_strength_correlations.py; echo "008_calculate_strength_correlations.py completed."

# Community detection. This is the long pole (~80-90 min on 16 cores). It is resumable and
# logs timestamped progress to logs/009_detect_communities.log. To run it detached so
# that it survives logging out of the machine, invoke it on its own instead:
#   setsid nohup python 009_detect_communities.py \
#       > logs/009_detect_communities.out 2>&1 < /dev/null &
mkdir -p logs
python 009_detect_communities.py; echo "009_detect_communities.py completed."

echo "All follower-only scripts completed."
