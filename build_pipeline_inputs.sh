#!/bin/bash

# Purpose:
#   Show, in order, the scripts that built the pipeline inputs shipped in data/.
#   Every call is commented out (see the note above each block for why), so running
#   this script does nothing.
#
# Inputs:
#   None
#
# Output:
#   See individual scripts for details.
#
# How to call:
#   ```
#   bash build_pipeline_inputs.sh
#   ```
#
# Author: Matthew DeVerna

# Change to the directory where the script is located
SCRIPT_DIR=$(dirname "$0")
cd "$SCRIPT_DIR"

# Vosoughi rumor cascades. Needs the raw Vosoughi et al. data, which is not shared.
# (cd code/data_cleaning && python clean_raw_data_anon.py)

# Twitter (midterm) cascades. Needs the raw Twitter stream, which is not shared.
# (cd midterm/code/data_extraction && python 001_sample_cascades.py)
# (cd midterm/code/data_extraction && python 002_extract_cascade_data.py)
# (cd midterm/code/data_extraction && python 003_stage_public_inputs.py)

# Bluesky cascades. Needs the raw Bluesky firehose, which is not shared.
# (cd bluesky/code/data_cleaning && python 001_clean_bluesky_data.py)
# (cd bluesky/code/data_cleaning && python 002_sample_cascades.py)
# (cd bluesky/code/data_collection && python 003_collect_authors_profiles.py)
# (cd bluesky/code/data_cleaning && python 003_stage_public_inputs.py)

# Literature review records. Collecting again from the OpenAlex API would return
# different records than the shipped file.
# (cd info_diff_review/code/data_collection && python collect_open_alex_data.py)
# (cd info_diff_review/code/data_cleaning && python clean_info_diff_records.py)

echo "build_pipeline_inputs.sh: all steps are commented out; nothing was run."
