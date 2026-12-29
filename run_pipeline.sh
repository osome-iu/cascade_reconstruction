#!/bin/bash

# Purpose:
#   Run the entire analysis pipeline, end to end.
#
#   Stages (each has its own runner that can also be invoked on its own):
#     0. Pipeline inputs:  build_pipeline_inputs.sh (commented out; see below)
#     1. Vosoughi:         code/data_analysis/run_vosoughi_analysis.sh
#     2. Midterm:          midterm/code/data_analysis/run_midterm_analysis.sh
#     3. Bluesky:          bluesky/code/run_bsky_analysis.sh
#     4. Follower-only:    bluesky/code/follower_only/run_follower_only_pipeline.sh
#     5. Generative model: generative_model/code/run_generative_model_pipeline.sh
#     6. Figures + stats:  generate_figures_and_statistics.sh
#
# Requirements:
#   - The virtual environment must be active (see the top-level README, "Requirements").
#   - The extracted Zenodo data must be at `data/` (see the top-level README,
#     "Downloading the Zenodo data"). The pipeline reads its inputs from and writes its
#     outputs into that directory.
#   - The pipeline is very computationally expensive (the Vosoughi reconstruction alone
#     can take days); every stage is resumable, so an interrupted run can simply be restarted.
#
# Note on data that is not shared:
#   Stage 0 built the pipeline inputs from raw data that cannot be redistributed. It is
#   commented out; its outputs are included in the Zenodo data.
#
# Inputs:
#   None
#
# Output:
#   See the stage runners and individual scripts for details.
#
# How to call:
#   ```
#   bash run_pipeline.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

if [ ! -d "data" ]; then
    echo "ERROR: the data/ symlink is missing."
    echo "Download and extract the Zenodo data, then link it here. For example:"
    echo "    ln -s /path/to/extracted/data data"
    echo "See the top-level README for details."
    exit 1
fi

banner () {
    echo ""
    echo "##################################################"
    echo "$1"
    echo "##################################################"
    echo ""
}

# STAGE 0: PIPELINE INPUTS. Commented out: needs raw data that is not shared.
# bash build_pipeline_inputs.sh

banner "STAGE 1/6: VOSOUGHI ANALYSIS"
bash code/data_analysis/run_vosoughi_analysis.sh

banner "STAGE 2/6: MIDTERM ANALYSIS"
bash midterm/code/data_analysis/run_midterm_analysis.sh

banner "STAGE 3/6: BLUESKY ANALYSIS"
bash bluesky/code/run_bsky_analysis.sh

banner "STAGE 4/6: BLUESKY FOLLOWER-ONLY ANALYSIS"
bash bluesky/code/follower_only/run_follower_only_pipeline.sh

banner "STAGE 5/6: GENERATIVE MODEL ANALYSIS"
bash generative_model/code/run_generative_model_pipeline.sh

banner "STAGE 6/6: FIGURES AND STATISTICS"
bash generate_figures_and_statistics.sh

echo "Entire pipeline completed."
