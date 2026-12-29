"""
Purpose:
    Calculate the jaccard similarity between the top-k percentile nodes in the naive network
    and the TID / PDI-follower-only networks, based on different centrality metrics. This
    produces the data behind the top-k influence panel of the Supplementary Information
    follower-only figure.

Inputs:
    None, data loaded with constants below

Output:
    - .parquet dataframe with the following columns:
        - "network_type": "tid" or "pdi_follower_only"
        - "net_version": the network version number (null for TID)
        - "gamma": gamma value used for reconstruction (null for TID)
        - "alpha": alpha value used for reconstruction (null for TID)
        - "metric": the metric utilized to select top k-users
            Options: ("degree", "strength", "kcore", "eigenval")
        - "k": top percentile
            - 1 = top 1%
        - "jaccard_sim": jaccard similarity between the reconstructed and naive network
            top-k users for the metric specified in the row
        - "naive_set_size": number of users in the naive top-k set
        - "recon_set_size": number of users in the reconstructed top-k set
        - "set_size_diff": absolute difference between the two set sizes

Authors:
- Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd

from midterm.utils import collect_files_recursively

from pkg.paths import BLUESKY_NETWORKS_STATS_DIR, FO_NETWORKS_STATS_DIR


# Constants
OUTPUT_DIR = str(FO_NETWORKS_STATS_DIR)
CENTRALITIES_DIR = os.path.join(OUTPUT_DIR, "centralities")
TID_CENTRALITIES_FILE = os.path.join(CENTRALITIES_DIR, "tid_network_centralities.parquet")
# The naive network centralities. Read-only reference.
NAIVE_NET_FILE = os.path.join(
    BLUESKY_NETWORKS_STATS_DIR,
    "centralities",
    "naive_network_centralities.parquet",
)
MATCHING_STR = "pdi_fo_network_v*.parquet"
OUTPUT_FNAME = "jaccard_coefficients_vs_naive.parquet"

K_VALUES = np.array([1, 2, 3, 4, 5, 10, 15, 20, 25, 50, 75, 100])
METRIC_COLUMNS = ["degree", "strength", "kcore", "eigenval"]


def extract_params(file_path):
    """
    Extract network version number, gamma, and alpha parameters from full path.

    Example path:
    - ".../centralities/pdi_fo_network_v_100_gamma_0.5_alpha_1.1.parquet"

    Parameters
    ----------
    - file_path (str) : full path to network file

    Return
    ----------
    - params (dict) : dictionary with following form
        {
            "ver_num" : int,
            "alpha" : float,
            "gamma" : float
        }
    """
    basename, _ = os.path.splitext(os.path.basename(file_path))
    ver_num = int(basename.split("network_v_")[-1].split("_")[0])
    gamma = float(basename.split("gamma_")[-1].split("_")[0])
    alpha = float(basename.split("alpha_")[-1].split("_")[0])
    return {
        "ver_num": ver_num,
        "gamma": gamma,
        "alpha": alpha,
    }


def select_top_k(df, col_name, k):
    """
    Select the top k percent of rows from a DataFrame based on a specified column.

    Parameters
    ----------
    df : pandas.DataFrame
        The data to select from.
    col_name : str
        The column on which to base the selection.
    k : float
        The percentage (between 0 and 100) of top rows to select.

    Returns
    -------
    pandas.DataFrame
        A dataframe with columns ['user_id', col_name] containing the top k% rows.
    """
    # Calculate exact number of rows to return (at least 1)
    num_rows = max(1, int(round(len(df) * k / 100.0)))

    # Sort and select top k% rows
    top_k_df = df.sort_values(by=col_name, ascending=False).head(num_rows)

    return top_k_df[["user_id", col_name]].reset_index(drop=True)


def calc_jaccard_similarity(set1, set2):
    """
    Calculate the jaccard similarity of two sets.
    """
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    return len(intersection) / len(union)


def compare_to_naive(recon_df, top_naive, network_type, ver_num, gamma, alpha):
    """
    Compare one reconstructed network's top-k sets to the naive network's.

    Parameters
    ----------
    - recon_df (pandas.DataFrame) : centralities for the reconstructed network
    - top_naive (dict) : maps (metric, k) to the naive network's top-k dataframe
    - network_type (str) : "tid" or "pdi_follower_only"
    - ver_num (int) : the network version number (None for TID)
    - gamma (float) : gamma value used for reconstruction (None for TID)
    - alpha (float) : alpha value used for reconstruction (None for TID)

    Returns
    -------
    - records (list[dict]) : one record per (metric, k), matching the output schema in the
        module docstring
    """
    records = []
    for metric in METRIC_COLUMNS:
        for k in K_VALUES:
            naive_set = set(top_naive[(metric, k)]["user_id"])
            recon_set = set(select_top_k(recon_df, metric, k)["user_id"])
            jaccard_similarity = calc_jaccard_similarity(naive_set, recon_set)

            naive_set_size = len(naive_set)
            recon_set_size = len(recon_set)
            records.append(
                {
                    "network_type": network_type,
                    "net_version": ver_num,
                    "gamma": gamma,
                    "alpha": alpha,
                    "metric": metric,
                    "k": int(k),
                    "jaccard_sim": jaccard_similarity,
                    "naive_set_size": naive_set_size,
                    "recon_set_size": recon_set_size,
                    "set_size_diff": abs(naive_set_size - recon_set_size),
                }
            )
    return records


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading naive centralities and selecting top k users for each metric...")
    naive_centralities = pd.read_parquet(NAIVE_NET_FILE)

    # {(metric col name, k) : topk_df_rows}
    top_naive = {
        (metric, k): select_top_k(naive_centralities, metric, k)
        for metric in METRIC_COLUMNS
        for k in K_VALUES
    }

    jaccard_records = []

    print("Comparing the TID network to the naive network...")
    tid_centralities = pd.read_parquet(TID_CENTRALITIES_FILE)
    jaccard_records.extend(
        compare_to_naive(tid_centralities, top_naive, "tid", None, None, None)
    )

    print("Comparing the PDI-follower-only networks to the naive network...")
    centrality_files = sorted(
        collect_files_recursively(matching_str=MATCHING_STR, dirname=CENTRALITIES_DIR)
    )
    print(f"\t - Found {len(centrality_files):,} file(s)")

    for file_path in centrality_files:
        print(f"\t- Working on: {os.path.basename(file_path)}")
        recon_centralities = pd.read_parquet(file_path)
        params = extract_params(file_path)
        jaccard_records.extend(
            compare_to_naive(
                recon_centralities,
                top_naive,
                "pdi_follower_only",
                params["ver_num"],
                params["gamma"],
                params["alpha"],
            )
        )

    jaccard_df = pd.DataFrame(jaccard_records)
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FNAME)
    jaccard_df.to_parquet(output_path, index=False)
    print(f"\nSaved ({len(jaccard_df):,} rows): {output_path}")

    print("--- Script complete ---")
