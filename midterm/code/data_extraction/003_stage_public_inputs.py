"""
Purpose: Stage the privacy-pruned public copy of the midterm pipeline input.

    The full sampled cascade records file contains the tweet `text` column, which we do
    not share publicly. No pipeline script reads that column, so this script copies the
    file into the public data directory with `text` dropped. All other columns, the rows,
    and the row order are kept intact.

Input:
    - None
    - The path to the full cascade records file is set with a constant below. That
        file is the output of `002_extract_cascade_data.py`.

Output:
    - data/midterm/sampled_cascades_records/cascade_records.parquet (pruned)

Author:
    - Matthew DeVerna
"""

import os

import pandas as pd

from pkg.paths import MIDTERM_DIR, NON_PUBLIC_DATA_ROOT

SRC_CASCADE_RECORDS = str(
    NON_PUBLIC_DATA_ROOT / "midterm" / "sampled_cascades_records" / "cascade_records.parquet"
)
OUTPUT_DIR = str(MIDTERM_DIR / "sampled_cascades_records")

# Free-text columns that are not shared publicly
CASCADE_RECORDS_DROP = ["text"]


if __name__ == "__main__":
    print("Staging the pruned midterm cascade records...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_parquet(SRC_CASCADE_RECORDS)
    kept = [c for c in df.columns if c not in CASCADE_RECORDS_DROP]
    df[kept].to_parquet(os.path.join(OUTPUT_DIR, "cascade_records.parquet"))
    print(f"\t- {len(df):,} rows; dropped {sorted(set(df.columns) - set(kept))}")

    print("--- Script complete ---")
