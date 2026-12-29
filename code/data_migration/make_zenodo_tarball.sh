#!/bin/bash

# Purpose:
#   Build the Zenodo data tarball from the repository's data/ directory.
#
#   The data/ tree is public-only by construction (non-public data lives outside it; see
#   the top-level README), so the whole tree is tarred with no exclude patterns. Before
#   tarring, this script sanity-checks that no known non-public names appear inside the
#   tree, and refuses to proceed if any do.
#
# Inputs:
#   None. Run from anywhere; paths are resolved relative to the repository root.
#
# Output:
#   cascade_reconstruction_data.tar.gz, written next to the directory that data/ points
#   to. Extracting it yields a single `data/` directory that the repository's `data`
#   symlink should point at.
#
# How to call:
#   ```
#   bash make_zenodo_tarball.sh
#   ```
#
# Author: Matthew DeVerna

set -euo pipefail

# Resolve the repository root (two levels above this script)
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

DATA_LINK="$REPO_ROOT/data"
if [ ! -d "$DATA_LINK" ]; then
    echo "ERROR: $DATA_LINK does not exist. Set up the data/ symlink first (see README.md)."
    exit 1
fi

# Resolve the symlink to the real data directory
DATA_DIR=$(readlink -f "$DATA_LINK")
PARENT_DIR=$(dirname "$DATA_DIR")
DATA_NAME=$(basename "$DATA_DIR")
TARBALL="$PARENT_DIR/cascade_reconstruction_data.tar.gz"

echo "Data directory: $DATA_DIR"

# ----------------------------------------------------------------------------------
# Safety check: none of these non-public names may appear anywhere inside data/
# ----------------------------------------------------------------------------------
NON_PUBLIC_PATTERNS=(
    "firehose_data"
    "clean_firehose"
    "google_scholar"
    "web_of_science"
    "homophily"
    "user_political_score"
    "streaming_data"
)

FAILED=0
for pattern in "${NON_PUBLIC_PATTERNS[@]}"; do
    matches=$(find "$DATA_DIR" -iname "*${pattern}*" | head -5)
    if [ -n "$matches" ]; then
        echo "ERROR: non-public pattern '${pattern}' matched inside the data directory:"
        echo "$matches"
        FAILED=1
    fi
done
if [ "$FAILED" -ne 0 ]; then
    echo "Refusing to build the tarball. Remove the files above and re-run."
    exit 1
fi
echo "Safety check passed: no non-public names found."

# ----------------------------------------------------------------------------------
# Report what will be shipped
# ----------------------------------------------------------------------------------
NUM_FILES=$(find "$DATA_DIR" -type f | wc -l)
TOTAL_SIZE=$(du -sh "$DATA_DIR" | cut -f1)
echo "Files: $NUM_FILES"
echo "Total size: $TOTAL_SIZE"

# ----------------------------------------------------------------------------------
# Build the tarball (the archive's top-level directory is named `data/`)
# ----------------------------------------------------------------------------------
echo "Building $TARBALL ..."
tar -czf "$TARBALL" -C "$PARENT_DIR" --transform "s|^$DATA_NAME|data|" "$DATA_NAME"
echo "Done:"
ls -lh "$TARBALL"
echo ""
echo "Verify with: tar -tzf $TARBALL | wc -l   (should be close to $NUM_FILES)"
