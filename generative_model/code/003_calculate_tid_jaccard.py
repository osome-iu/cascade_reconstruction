"""
Purpose:
    Measure how well TID recovers the synthetic ground-truth cascades, as a function of the
    generative model's beta parameter. This quantifies how reconstruction accuracy depends
    on how closely the generative process matches the assumptions built into the
    reconstruction heuristic.

Approach:
    For every synthetic cascade we compare the ground-truth edge set to the TID-inferred
    edge set with the Jaccard index. We also report the proportion of mismatched parents.

Input:
    None. Reads the outputs of `001_generate_synthetic_cascades.py` and
    `002_reconstruct_synthetic_tid.py`.

Output:
    - Per-cascade results:
        `data/generative_model/tid_jaccard/tid_jaccard_per_cascade.parquet`
        Rows represent one cascade in one replicate and columns are:
            - "beta" (float): the beta value used to generate the cascade
            - "replicate" (int): the replicate number
            - "cascade_id" (str): URI of the cascade
            - "size" (int): number of nodes in the cascade
            - "jaccard" (float): Jaccard index between the ground-truth and TID edge sets
            - "prop_mismatched_parents" (float): proportion of ground-truth edges TID missed
            - "tid_fallback_rate" (float): proportion of this cascade's resharers for whom
                TID found no followed candidate and defaulted to the root
    - Per-beta summary:
        `data/generative_model/tid_jaccard/tid_jaccard_summary.parquet`
        Rows represent one beta value and columns are:
            - "beta" (float): the beta value
            - "n_cascades" (int): number of cascade-replicate observations
            - "jaccard_mean" (float): mean Jaccard across all observations
            - "jaccard_ci_low" (float): lower bound of a bootstrapped 95% CI
            - "jaccard_ci_hi" (float): upper bound of a bootstrapped 95% CI
            - "prop_mismatched_parents_mean" (float): mean proportion of missed parents
            - "tid_fallback_rate_mean" (float): mean TID root-fallback rate

Author: Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd

from pkg.boot import bootstrap_ci
from pkg.cascade_io import edge_sets_by_cascade
from pkg.paths import (
    GM_SYNTHETIC_CASCADES_DIR,
    GM_TID_JACCARD_DIR,
    GM_TID_RECONSTRUCTIONS_DIR,
)
from pkg.seeding import seed_numpy

# Seed the bootstrap
seed_numpy("generative-model-tid-jaccard")


# Constants
SYNTH_DIR = str(GM_SYNTHETIC_CASCADES_DIR)
TID_DIR = str(GM_TID_RECONSTRUCTIONS_DIR)
OUTPUT_DIR = str(GM_TID_JACCARD_DIR)
MIN_CASCADE_SIZE = 3


def get_jaccard_mismatched(g1_edge_set, g2_edge_set):
    """
    Calculate Jaccard similarity and proportion of mismatched parents between two sets of edges.

    Same definitions as `code/data_analysis/calculate_cascade_similarity_metrics.py`.

    Parameters:
    -----------
    - g1_edge_set (set) : A set of edges representing the first graph.
    - g2_edge_set (set) : A set of edges representing the second graph.

    Returns:
    ----------
    - jaccard_similarity (float) : The Jaccard similarity between the two edge sets.
    - prop_mismatched_parents (float) : The proportion of mismatched parents between the two edge sets.
    """
    edges_union_size = len(g1_edge_set.union(g2_edge_set))
    num_edges = len(g1_edge_set)  # Equal for both cascade versions

    disjoint_edges_size = len(g1_edge_set.difference(g2_edge_set))
    intersection_edges_size = len(g1_edge_set.intersection(g2_edge_set))

    jaccard_similarity = intersection_edges_size / edges_union_size
    prop_mismatched_parents = disjoint_edges_size / num_edges

    return jaccard_similarity, prop_mismatched_parents


def beta_from_dir_name(dir_name):
    """
    Recover the numeric beta value from a directory name.

    E.g., "beta_0_05" -> 0.05

    Parameters:
    -----------
    - dir_name (str) : the directory name

    Returns:
    ----------
    - beta (float) : the numeric beta value
    """
    return float(".".join(dir_name.split("_")[1:]))


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    beta_dirs = sorted(d for d in os.listdir(SYNTH_DIR) if d.startswith("beta_"))
    if not beta_dirs:
        raise FileNotFoundError(f"No beta directories found in {SYNTH_DIR}.")

    print(f"Found {len(beta_dirs)} beta setting(s): {', '.join(beta_dirs)}")

    records = []
    for beta_dir in beta_dirs:
        beta = beta_from_dir_name(beta_dir)
        print("#" * 50)
        print(f"BETA = {beta:.2f}")
        print("#" * 50)

        synth_beta_dir = os.path.join(SYNTH_DIR, beta_dir)
        tid_beta_dir = os.path.join(TID_DIR, beta_dir)
        if not os.path.exists(tid_beta_dir):
            print(f"\t - No TID reconstructions for {beta_dir}. Skipping...")
            continue

        replicate_files = sorted(
            f for f in os.listdir(synth_beta_dir) if f.startswith("replicate_")
        )
        for fname in replicate_files:
            tid_path = os.path.join(tid_beta_dir, fname)
            if not os.path.exists(tid_path):
                print(f"\t - Missing TID file for {fname}. Skipping...")
                continue

            replicate = int(fname.replace("replicate_", "").replace(".parquet", ""))
            print(f"\t - {fname}...")

            synth_df = pd.read_parquet(os.path.join(synth_beta_dir, fname))
            tid_df = pd.read_parquet(tid_path)

            # Ground-truth edges are (parent -> node) for every non-root node
            truth_df = synth_df[synth_df.order_idx > 0]
            truth_edges = edge_sets_by_cascade(
                truth_df.rename(columns={"parent": "source", "node": "target"})
            )
            tid_edges = edge_sets_by_cascade(tid_df)
            fallback_rates = tid_df.groupby("cascade_id").used_fallback.mean()
            sizes = synth_df.cascade_id.value_counts()

            for cascade_id, truth_set in truth_edges.items():
                size = int(sizes[cascade_id])
                if size < MIN_CASCADE_SIZE:
                    continue
                jaccard, prop_mismatched = get_jaccard_mismatched(
                    truth_set, tid_edges[cascade_id]
                )
                records.append(
                    {
                        "beta": beta,
                        "replicate": replicate,
                        "cascade_id": cascade_id,
                        "size": size,
                        "jaccard": jaccard,
                        "prop_mismatched_parents": prop_mismatched,
                        "tid_fallback_rate": float(fallback_rates[cascade_id]),
                    }
                )

    per_cascade_df = pd.DataFrame.from_records(records)
    per_cascade_path = os.path.join(OUTPUT_DIR, "tid_jaccard_per_cascade.parquet")
    per_cascade_df.to_parquet(per_cascade_path, index=False)
    print(f"\nSaved per-cascade results ({len(per_cascade_df):,} rows): {per_cascade_path}")

    print("\nBootstrapping per-beta summaries...")
    summary_records = []
    for beta, frame in per_cascade_df.groupby("beta", sort=True):
        ci_low, ci_hi = bootstrap_ci(list(frame.jaccard))
        summary_records.append(
            {
                "beta": beta,
                "n_cascades": len(frame),
                "jaccard_mean": float(np.mean(frame.jaccard)),
                "jaccard_ci_low": ci_low,
                "jaccard_ci_hi": ci_hi,
                "prop_mismatched_parents_mean": float(
                    np.mean(frame.prop_mismatched_parents)
                ),
                "tid_fallback_rate_mean": float(np.mean(frame.tid_fallback_rate)),
            }
        )

    summary_df = pd.DataFrame.from_records(summary_records)
    summary_path = os.path.join(OUTPUT_DIR, "tid_jaccard_summary.parquet")
    summary_df.to_parquet(summary_path, index=False)
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")

    print("--- Script complete ---")
