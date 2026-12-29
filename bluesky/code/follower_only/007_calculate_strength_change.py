"""
Purpose:
    Calculate the change in node strength for the TID and PDI-follower-only Bluesky
    networks relative to the naive network, and the mean change for each node. These files
    feed the Spearman correlation analysis (the Supplementary Information follower-only
    correlation table).

Inputs:
    .parquet node centrality files written by 005_calculate_node_centralities.py

Outputs:
    1. .parquet files in the output dir specified by constants (see below)
        - Filename form: `strength_change_tid.parquet`,
            `strength_change_pdi_fo_gamma_G_alpha_A.parquet`
        - Rows represent nodes and columns are:
            - 'network_type': "tid" or "pdi_follower_only"
            - 'net_v': the reconstructed network version (null for TID)
            - 'gamma': the gamma value used in the reconstruction (null for TID)
            - 'alpha': the alpha value used in the reconstruction (null for TID)
            - 'user_id': the user ID of the node
            - 'strength_reconstruct': the strength value after reconstruction
            - 'strength_naive': the strength value in the naive network
            - 'strength_diff_recon_minus_naive': the difference between the two strength
                values, subtracting the naive value from the reconstruction, so a positive
                value means the node's strength increased.
    2. .parquet files in the output dir specified by constants (see below)
        - Filename form: `mean_strength_change_tid.parquet`,
            `mean_strength_change_pdi_fo_gamma_G_alpha_A.parquet`
        - Rows represent nodes and columns are:
            - 'user_id': the user ID of the node
            - 'strength_naive': the strength value in the naive network
            - 'mean_strength_diff_recon_minus_naive': the mean difference between the two
                strength values across all versions at this parameter setting

Authors:
    Matthew DeVerna
"""

import os

import pandas as pd

from midterm.utils import collect_files_recursively

from pkg.paths import BLUESKY_NETWORKS_STATS_DIR, FO_NETWORKS_STATS_DIR


# Constants
STATS_DIR = str(FO_NETWORKS_STATS_DIR)
CENTRALITIES_DIR = os.path.join(STATS_DIR, "centralities")
TID_CENTRALITIES_FILE = os.path.join(CENTRALITIES_DIR, "tid_network_centralities.parquet")
OUTPUT_DIR = os.path.join(STATS_DIR, "strength_differences")
# The naive network centralities. Read-only reference.
NAIVE_NET_FILE = os.path.join(
    BLUESKY_NETWORKS_STATS_DIR,
    "centralities",
    "naive_network_centralities.parquet",
)

GAMMAS = [0.25, 0.5, 0.75]
ALPHAS = [1.1, 2.0, 3.0]

STRENGTH_COLS = ["network_type", "net_v", "gamma", "alpha", "user_id", "strength"]


def merge_with_naive(recon_df, naive_df):
    """
    Merge reconstructed centralities with the naive network's and take the difference.

    Parameters
    ----------
    - recon_df (pandas.DataFrame) : centralities for one or more reconstructed networks
    - naive_df (pandas.DataFrame) : centralities for the naive network

    Return
    ----------
    - merged_df (pandas.DataFrame) : matching output schema 1 in the module docstring
    """
    merged_df = pd.merge(
        left=recon_df[STRENGTH_COLS],
        right=naive_df[["user_id", "strength"]],
        on="user_id",
        suffixes=["_reconstruct", "_naive"],
    )
    merged_df["strength_diff_recon_minus_naive"] = (
        merged_df["strength_reconstruct"] - merged_df["strength_naive"]
    )
    return merged_df


def save_mean_change(merged_df, output_path):
    """
    Calculate and save the mean strength change for each user ID.

    Parameters
    ----------
    - merged_df (pandas.DataFrame) : output of `merge_with_naive`
    - output_path (str) : where to write the parquet file

    Return
    ----------
    - None
    """
    mean_df = (
        merged_df.groupby(["user_id", "strength_naive"])[
            "strength_diff_recon_minus_naive"
        ]
        .mean()
        .to_frame("mean_strength_diff_recon_minus_naive")
        .reset_index()
    )
    mean_df.to_parquet(output_path, index=False)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading the naive network centralities...")
    naive_df = pd.read_parquet(NAIVE_NET_FILE)

    print("Working on the TID network...")
    tid_df = pd.read_parquet(TID_CENTRALITIES_FILE)
    tid_merged = merge_with_naive(tid_df, naive_df)
    tid_merged.to_parquet(
        os.path.join(OUTPUT_DIR, "strength_change_tid.parquet"), index=False
    )
    save_mean_change(
        tid_merged, os.path.join(OUTPUT_DIR, "mean_strength_change_tid.parquet")
    )
    print(f"\t - Rows: {len(tid_merged):,}")

    print("Working on the PDI-follower-only networks...")
    for gamma in GAMMAS:
        for alpha in ALPHAS:
            params = f"gamma_{gamma}_alpha_{alpha}"
            print(f"Working on : {params}")

            matching_string = f"pdi_fo_network_v*_{params}.parquet"
            file_paths = sorted(
                collect_files_recursively(matching_string, CENTRALITIES_DIR)
            )
            if not file_paths:
                print("\t- No files found. Skipping...")
                continue

            recon_dfs = []
            for ver, file_path in enumerate(file_paths, start=1):
                recon_dfs.append(pd.read_parquet(file_path))
            recon_df = pd.concat(recon_dfs)
            print(f"\t- Versions: {len(file_paths)}  rows: {len(recon_df):,}")

            merged_df = merge_with_naive(recon_df, naive_df)
            merged_df.to_parquet(
                os.path.join(OUTPUT_DIR, f"strength_change_pdi_fo_{params}.parquet"),
                index=False,
            )
            save_mean_change(
                merged_df,
                os.path.join(
                    OUTPUT_DIR, f"mean_strength_change_pdi_fo_{params}.parquet"
                ),
            )

    print("--- Script complete ---")
