"""
Purpose: Stage the privacy-pruned public copies of the Bluesky pipeline inputs.

    The full sampled-cascades and author-profiles files contain free-text columns
    (post `text`, profile `description`, ...) that we do not share publicly. No pipeline
    script reads those columns, so this script copies both inputs into the public data
    directory with the free-text columns dropped. All ID/timestamp/count columns are
    kept intact.

Input:
    - None
    - Paths to the full sampled cascades and author profiles are set with constants
        below.

Output:
    - data/bluesky/sampled_cascades/sampled_cascades.parquet (pruned)
    - data/bluesky/author_profiles/*.parquet (pruned)

Author:
    - Matthew DeVerna
"""

import glob
import os

import pandas as pd

from pkg.paths import (
    BLUESKY_AUTHORS_DIR,
    BLUESKY_SAMPLED_CASCADES_DIR,
    NON_PUBLIC_DATA_ROOT,
)

SRC_SAMPLED_CASCADES = str(NON_PUBLIC_DATA_ROOT / "bluesky" / "sampled_cascades")
SRC_AUTHOR_PROFILES = str(NON_PUBLIC_DATA_ROOT / "bluesky" / "author_profiles")

# Free-text columns that are not shared publicly
SAMPLED_CASCADES_DROP = ["text", "langs", "url"]
AUTHOR_PROFILES_DROP = ["description"]


if __name__ == "__main__":
    print("Staging the pruned sampled cascades...")
    os.makedirs(BLUESKY_SAMPLED_CASCADES_DIR, exist_ok=True)
    df = pd.read_parquet(
        os.path.join(SRC_SAMPLED_CASCADES, "sampled_cascades.parquet")
    )
    kept = [c for c in df.columns if c not in SAMPLED_CASCADES_DROP]
    df[kept].to_parquet(
        os.path.join(BLUESKY_SAMPLED_CASCADES_DIR, "sampled_cascades.parquet")
    )
    print(f"\t- {len(df):,} rows; dropped {sorted(set(df.columns) - set(kept))}")

    print("Staging the pruned author profiles...")
    os.makedirs(BLUESKY_AUTHORS_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SRC_AUTHOR_PROFILES, "*.parquet")))
    total = 0
    for f in files:
        adf = pd.read_parquet(f)
        keep = [c for c in adf.columns if c not in AUTHOR_PROFILES_DROP]
        adf[keep].to_parquet(os.path.join(BLUESKY_AUTHORS_DIR, os.path.basename(f)))
        total += len(adf)
    print(f"\t- {len(files)} files, {total:,} rows; dropped {AUTHOR_PROFILES_DROP}")

    print("--- Script complete ---")
