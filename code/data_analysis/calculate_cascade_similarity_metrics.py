"""
Purpose:
    Calculate cascade similarity metrics. See columns below for details.

Note:
    - We return mean values only as saving all 4,950 comparisons for each of the
        cascades would create > 200M rows for each alpha level:
        --> 4,950 comparisons * ~40,000 cascades = 198,000,000
    - Cascades are processed in batches so that only a bounded number of cascades'
        cross-version edge sets are held in memory at once.

Output:
    - Pandas dataframe of cascade similarity metrics.
    - Columns:
        - alpha (float): the alpha value
        - cascade_id (str): the ID of the cascade
        - size (int): size of the cascade (number of nodes)
        - jaccard_mean (float): the mean jaccard similarity between the set of edges in g1
            vs. g2 where g1 and g2 are different versions of the same cascade.
            --> i.e., intersection_edges_size / edges_union_size
        - prop_mismatched_parents_mean (float): the mean proportion of edges between the set
            of edges in g1 vs. g2 where g1 and g2 are different versions of the same cascade.
            --> i.e., disjoint_edges_size / num_edges
            --> Note that num_edges is necessarily the same for both cascades
        - {metric}_ci_low (float): the lower bound of a bootstrapped 95% confidence interval
        - {metric}_ci_hig (float): the upper bound of a bootstrapped 95% confidence interval
            --> "metric" is replaced by both 'jaccard' or 'prop_mismatched_parents' for each
                metric above

Author:
- Matthew DeVerna
"""
import argparse
import os

import numpy as np
import pandas as pd

from itertools import combinations

from pkg.boot import bootstrap_ci
from pkg.cascade_io import (
    edge_sets_by_cascade,
    iter_cascade_version_edge_sets,
    load_manifest,
    read_edge_list,
)
from pkg.paths import VOSOUGHI_RECON_DIR, VOSOUGHI_SIMILARITY_DIR, VOSOUGHI_TID_DIR
from pkg.seeding import seed_numpy

OUTPUT_DIR = VOSOUGHI_SIMILARITY_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALPHA_DIRS = ["alpha_1_1", "alpha_1_5", "alpha_2_0", "alpha_2_5", "alpha_3_0"]
GAMMA_DIRS = ["gamma_0_25", "gamma_0_5", "gamma_0_75"]
NUM_VERSIONS = 100

# How many cascades' cross-version edge sets to hold in memory at once
BATCH_SIZE = 1_000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate mean cascade similarity metrics."
    )
    parser.add_argument(
        "--type",
        required=True,
        choices=["midterm", "vosoughi"],
        help="Specify the cascade type to analyze.",
    )
    parser.add_argument(
        "--gamma",
        required=True,
        choices=GAMMA_DIRS,
        help=f"Select the desired gamma for reconstructed cascades.",
    )
    parser.add_argument(
        "--alpha",
        required=True,
        choices=ALPHA_DIRS,
        help="Select the desired alpha for reconstructed cascades.",
    )
    parser.add_argument(
        "--tid",
        action="store_true",
        help="Include to calculate similarity metrics in comparison to the TID cascades. Exclude to compare all PDI cascades to themselves.",
    )
    args = parser.parse_args()
    return args


def get_jaccard_mismatched(g1_edge_set, g2_edge_set):
    """
    Calculate Jaccard similarity and proportion of mismatched parents between two sets of edges.

    Parameters:
    - g1_edge_set (set): A set of edges representing the first graph.
    - g2_edge_set (set): A set of edges representing the second graph.

    Returns:
    - jaccard_similarity (float): The Jaccard similarity between the two edge sets.
    - prop_mismatched_parents (float): The proportion of mismatched parents between the two edge sets.
    """
    # Denominators for later
    edges_union_size = len(g1_edge_set.union(g2_edge_set))
    num_edges = len(g1_edge_set)  # Equal for both cascade versions

    # Levenshtein distance, since node set is necessarily equal
    disjoint_edges_size = len(g1_edge_set.difference(g2_edge_set))

    intersection_edges_size = len(g1_edge_set.intersection(g2_edge_set))

    # Calculate and save for each comparison
    jaccard_similarity = intersection_edges_size / edges_union_size
    prop_mismatched_parents = disjoint_edges_size / num_edges

    return jaccard_similarity, prop_mismatched_parents


if __name__ == "__main__":
    args = parse_args()
    tid = args.tid
    gamma_dir = args.gamma
    alpha_dir = args.alpha
    if args.type == "midterm":
        raise Exception("Not implemented yet! Must update for new midterm data!")
    recon_dir = VOSOUGHI_RECON_DIR

    gamma_val = float(".".join(gamma_dir.split("_")[1:]))
    alpha_val = float(".".join(alpha_dir.split("_")[1:]))
    print(f"Working on (gamma, alpha): ({gamma_val}, {alpha_val})...")

    # Seed the bootstrap
    seed_numpy("vosoughi-similarity", gamma_val, alpha_val, "tid" if tid else "pdi")

    if tid:
        tid_edges = read_edge_list(os.path.join(VOSOUGHI_TID_DIR, "tid_edges.parquet"))
        tid_edge_sets = edge_sets_by_cascade(tid_edges)
        del tid_edges

    # The manifest is the authoritative record of the study's cascade set.
    # Skip cascades with only one version (length == 2).
    manifest = load_manifest(recon_dir)
    manifest = manifest[manifest.num_versions > 1]
    cascade_ids = list(manifest.cascade_id)
    cascade_sizes = dict(zip(manifest.cascade_id, manifest["size"]))
    num_cascades = len(cascade_ids)

    records = []
    cascade_iterator = iter_cascade_version_edge_sets(
        recon_dir,
        gamma_val,
        alpha_val,
        cascade_ids,
        NUM_VERSIONS,
        batch_size=BATCH_SIZE,
    )
    for cas_num, (cascade_id, edge_sets) in enumerate(cascade_iterator, start=1):
        print(f"\t- {cascade_id} ({cas_num} / {num_cascades})")

        if tid:
            # Compare each graph version to the TID cascade
            tid_edge_set = tid_edge_sets[cascade_id]
            edge_sets_comparisons = [(tid_edge_set, e) for e in edge_sets]
        else:
            # Compare all versions to one another
            edge_sets_comparisons = list(combinations(edge_sets, 2))

        jaccard_list = []
        prop_mismatched_list = []
        for e1, e2 in edge_sets_comparisons:
            jaccard, prop_mismatched = get_jaccard_mismatched(e1, e2)
            jaccard_list.append(jaccard)
            prop_mismatched_list.append(prop_mismatched)

        # Bootstrap 95% confidence intervals (default is 1000 resamples)
        jaccard_ci_low, jaccard_ci_high = bootstrap_ci(jaccard_list)
        prop_mismatch_ci_low, prop_mismatch_ci_high = bootstrap_ci(prop_mismatched_list)
        records.append(
            {
                "gamma": gamma_val,
                "alpha": alpha_val,
                "cascade_id": cascade_id,
                "size": cascade_sizes[cascade_id],
                "jaccard_mean": np.mean(jaccard_list),
                "prop_mismatched_parents_mean": np.mean(prop_mismatched_list),
                "jaccard_ci_low": jaccard_ci_low,
                "jaccard_ci_hi": jaccard_ci_high,
                "prop_mismatched_parents_ci_low": prop_mismatch_ci_low,
                "prop_mismatched_parents_ci_high": prop_mismatch_ci_high,
            }
        )

    print(f"Saving cascade stats for...")
    print(f"\t- gamma = {gamma_val}, alpha = {alpha_val}...")
    # Save results as parquet (we do not lose intermediate results!)
    similarity_df = pd.DataFrame.from_records(records)
    fname_ending = "vs_tid_version" if tid else "vs_pdi_versions"
    fname = f"cascade_similarity_metrics_{fname_ending}_{gamma_dir}_{alpha_dir}.parquet"
    similarity_df.to_parquet(os.path.join(OUTPUT_DIR, fname))
    print("--- Script complete ---")
