"""
Purpose:
    Calculate the Spearman correlation between node strengths in the TID and
    PDI-follower-only networks versus the naive network. This is the data behind the
    Supplementary Information follower-only correlation table.

Inputs:
    None, data loaded with constants below

Output:
    - .parquet dataframe with the following columns:
        - "network_type": "tid" or "pdi_follower_only"
        - "net_ver": the network version number (null for TID)
        - "gamma": gamma value used for reconstruction (null for TID)
        - "alpha": alpha value used for reconstruction (null for TID)
        - "spearman_r": the Spearman correlation coefficient
        - "pvalue": the p-value for the Spearman correlation

Authors:
- Matthew DeVerna
"""

import os

import pandas as pd

from scipy import stats

from pkg.paths import FO_NETWORKS_STATS_DIR


# Constants
STRENGTH_DIFFS_DIR = str(FO_NETWORKS_STATS_DIR / "strength_differences")
OUTPUT_FNAME = "node_strength_correlations.parquet"


if __name__ == "__main__":
    correlation_records = []

    print("Beginning TID analysis...")
    tid_df = pd.read_parquet(
        os.path.join(STRENGTH_DIFFS_DIR, "strength_change_tid.parquet")
    )
    result = stats.spearmanr(tid_df["strength_naive"], tid_df["strength_reconstruct"])
    correlation_records.append(
        {
            "network_type": "tid",
            "net_ver": None,
            "gamma": None,
            "alpha": None,
            "spearman_r": result.statistic,
            "pvalue": result.pvalue,
        }
    )
    print(f"\t - Spearman's rho (TID vs. naive): {result.statistic:.4f}")

    print("Beginning PDI-follower-only analysis...")
    files = sorted(
        file
        for file in os.listdir(STRENGTH_DIFFS_DIR)
        if file.startswith("strength_change_pdi_fo_")
    )
    for file in files:
        print(f"\t - {file}")
        temp_df = pd.read_parquet(os.path.join(STRENGTH_DIFFS_DIR, file))

        # Iterate through the network versions.
        # NOTE: including gamma and alpha below is redundant, but allows easier extraction
        for ver_gamma_alpha, group_df in temp_df.groupby(["net_v", "gamma", "alpha"]):
            ver, gamma, alpha = ver_gamma_alpha
            result = stats.spearmanr(
                group_df["strength_naive"], group_df["strength_reconstruct"]
            )
            correlation_records.append(
                {
                    "network_type": "pdi_follower_only",
                    "net_ver": ver,
                    "gamma": gamma,
                    "alpha": alpha,
                    "spearman_r": result.statistic,
                    "pvalue": result.pvalue,
                }
            )

    correlation_df = pd.DataFrame.from_records(correlation_records)
    outpath = os.path.join(STRENGTH_DIFFS_DIR, OUTPUT_FNAME)
    correlation_df.to_parquet(outpath, index=False, engine="pyarrow")
    print(f"\nSaved ({len(correlation_df):,} rows): {outpath}")

    print("--- Script complete ---")
