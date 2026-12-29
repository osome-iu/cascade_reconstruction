"""
Purpose:
    Reconstruct all sampled Bluesky cascades using a follower-restricted variant of
    Probabilistic Diffusion Inference (PDI). Standard PDI treats every user who appeared
    earlier in the cascade as a potential parent. This variant keeps PDI's probabilistic
    machinery but restricts the candidate set to those earlier users the resharer actually
    follows.

Approach:
    - For each resharer, the candidate parents are the earlier cascade participants the
        resharer follows. PDI's probabilities are computed over that restricted set.
    - When the resharer follows nobody already in the cascade, we fall back to the root.

Input:
    None. Paths are set in `pkg.paths` and data is loaded in.

Output:
    - One parquet file per (gamma, alpha, version):
        `data/bluesky/follower_only/reconstructed_cascades/gamma_G/alpha_A/v_NNN.parquet`
        Rows represent inferred edges and columns are:
            - "cascade_id" (str): URI of the original post that defines the cascade
            - "source" (str): DID of the inferred parent
            - "target" (str): DID of the resharer
    - One summary parquet:
        `data/bluesky/follower_only/reconstructed_cascades/reconstruction_summary.parquet`
        Rows represent one (gamma, alpha) setting and columns are:
            - "gamma" (float): gamma value used
            - "alpha" (float): alpha value used
            - "n_versions" (int): number of versions generated
            - "n_edges_per_version" (int): edges in each version
            - "n_inference_steps" (int): steps where a probabilistic choice was made
            - "n_root_fallbacks" (int): steps where the resharer followed nobody in the
                cascade, so the root was used
            - "n_zero_fcount_steps" (int): inference steps where every candidate had zero
                followers and uniform follower weights were used

Authors:
- Matthew DeVerna
- Francesco Pierri
"""

import multiprocessing
import os
import warnings

import numpy as np
import pandas as pd

from joblib import Parallel, delayed

# Local project package
from pkg import bluesky_utils as ru
from pkg import reconstruction
from pkg.paths import FO_RECON_DIR, param_dir_name
from pkg.seeding import seed_numpy


# Constants
OUTPUT_DIR = str(FO_RECON_DIR)
N_SIMULATIONS = 100
N_PROCS = multiprocessing.cpu_count()

# Setting values for the power law. These match the main text.
GAMMA_VALUES = [0.25, 0.5, 0.75]
ALPHA_VALUES = [1.1, 2.0, 3.0]
XMIN = 1


def build_candidate_map(records, followees):
    """
    Precompute, for every cascade, which earlier participants each resharer follows.

    These candidate sets depend only on the cascade and the follower graph, so computing
    them once avoids repeating the work for all 900 (gamma, alpha, version) combinations.

    Parameters:
    -----------
    - records (list[dict]) : output of `pkg.bluesky_utils.build_cascade_records()`
    - followees (dict) : maps a DID to the set of DIDs that user follows

    Returns:
    ----------
    - prepared (list[dict]) : one dict per cascade with keys:
        - "cascade_id" (str) : URI of the original post
        - "users" (list[str]) : temporally ordered author DIDs
        - "tstamps" (numpy.ndarray) : matching Unix timestamps
        - "fcounts" (numpy.ndarray) : matching follower counts
        - "candidates" (list[list[int]]) : for each position from index 2 onward, the
            positions of earlier participants that the resharer follows
    """
    prepared = []
    for record in records:
        users = record["users"]
        candidates = [
            ru.followed_candidate_indices(users[idx], users[:idx], followees)
            for idx in range(2, len(users))
        ]
        prepared.append(
            {
                "cascade_id": record["cascade_id"],
                "users": users,
                "tstamps": np.array(record["tstamps"]),
                "fcounts": record["fcounts"],
                "candidates": candidates,
            }
        )
    return prepared


def reconstruct_one_cascade(cascade, gamma, alpha, xmin):
    """
    Reconstruct a single cascade with follower-restricted PDI.

    Parameters:
    -----------
    - cascade (dict) : one element of `build_candidate_map()` output
    - gamma (float) : weight given to the follower-count probability distribution
    - alpha (float) : alpha value for the power-law function
    - xmin (float) : xmin value for the power-law function

    Returns:
    ----------
    - edge_list (list[tuple]) : (parent_id, resharer_id) tuples for the whole cascade
    - counts (dict) : keys "n_inference_steps", "n_root_fallbacks", "n_zero_fcount_steps"
    """
    users = cascade["users"]
    tstamps = cascade["tstamps"]
    fcounts = cascade["fcounts"]
    root = users[0]

    # The first resharer has only one possible parent, so no inference is needed
    edge_list = [(root, users[1])]
    counts = {
        "n_inference_steps": 0,
        "n_root_fallbacks": 0,
        "n_zero_fcount_steps": 0,
    }

    for offset, idx in enumerate(range(2, len(users))):
        candidate_idx = cascade["candidates"][offset]
        if not candidate_idx:
            edge_list.append((root, users[idx]))
            counts["n_root_fallbacks"] += 1
            continue

        candidate_idx = np.array(candidate_idx)
        candidate_fcounts = fcounts[candidate_idx]
        if candidate_fcounts.sum() == 0:
            # Every candidate has zero followers, so the followers term is undefined.
            # Uniform weights leave the recency term to determine the choice.
            candidate_fcounts = np.ones_like(candidate_fcounts)
            counts["n_zero_fcount_steps"] += 1

        inferred_parent = reconstruction.get_who_rtd_whom(
            poten_edge_users=[users[i] for i in candidate_idx],
            poten_edge_tstamps=tstamps[candidate_idx],
            poten_edge_fcounts=candidate_fcounts,
            curr_tstamp=tstamps[idx],
            gamma=gamma,
            alpha=alpha,
            xmin=xmin,
        )
        edge_list.append((inferred_parent, users[idx]))
        counts["n_inference_steps"] += 1

    return edge_list, counts


def reconstruct_one_version(prepared, gamma, alpha, xmin, version, output_path):
    """
    Reconstruct every cascade once and write the resulting edge list.

    Parameters:
    -----------
    - prepared (list[dict]) : output of `build_candidate_map()`
    - gamma (float) : weight given to the follower-count probability distribution
    - alpha (float) : alpha value for the power-law function
    - xmin (float) : xmin value for the power-law function
    - version (int) : the cascade version number (1-indexed)
    - output_path (str) : where to write the parquet edge list

    Returns:
    ----------
    - totals (dict) : summed step counts across all cascades, plus "n_edges"
    """
    seed_numpy("bluesky-follower-only", gamma, alpha, version)
    rows = []
    totals = {"n_inference_steps": 0, "n_root_fallbacks": 0, "n_zero_fcount_steps": 0}
    for cascade in prepared:
        edge_list, counts = reconstruct_one_cascade(cascade, gamma, alpha, xmin)
        cascade_id = cascade["cascade_id"]
        rows.extend(
            {"cascade_id": cascade_id, "source": source, "target": target}
            for source, target in edge_list
        )
        for key, value in counts.items():
            totals[key] += value

    pd.DataFrame.from_records(rows).to_parquet(output_path, index=False)
    totals["n_edges"] = len(rows)
    return totals


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading the follower graph...")
    followees, _ = ru.load_follower_maps()

    print("Loading the empirical Bluesky cascades...")
    data = ru.load_bluesky_cascades()
    records = ru.build_cascade_records(data)
    print(f"\t - Cascades: {len(records):,}")

    print("Precomputing follower-restricted candidate sets...")
    prepared = build_candidate_map(records, followees)
    n_steps = sum(len(c["candidates"]) for c in prepared)
    n_empty = sum(1 for c in prepared for cand in c["candidates"] if not cand)
    print(f"\t - Inference steps: {n_steps:,}")
    print(f"\t - Steps with no followed candidate: {n_empty:,} ({100*n_empty/n_steps:.2f}%)")

    summary_records = []
    for gamma in GAMMA_VALUES:
        gamma_dir = os.path.join(OUTPUT_DIR, param_dir_name("gamma", gamma))

        print("#" * 50)
        print(f"gamma = {gamma}".upper())
        print("#" * 50)

        for alpha in ALPHA_VALUES:
            alpha_dir = os.path.join(gamma_dir, param_dir_name("alpha", alpha))
            os.makedirs(alpha_dir, exist_ok=True)

            print("#" * 50)
            print(f"alpha = {alpha}".upper())
            print("#" * 50)

            version_paths = {
                version: os.path.join(alpha_dir, f"v_{str(version).zfill(3)}.parquet")
                for version in range(1, N_SIMULATIONS + 1)
            }
            todo = [v for v, p in version_paths.items() if not os.path.exists(p)]
            if not todo:
                print("\t - All versions generated. Skipping...")
                continue
            print(f"\t - Generating {len(todo)} version(s)...")

            results = Parallel(n_jobs=N_PROCS, backend="loky", verbose=1)(
                delayed(reconstruct_one_version)(
                    prepared, gamma, alpha, XMIN, version, version_paths[version]
                )
                for version in todo
            )

            totals = pd.DataFrame.from_records(results)
            summary_records.append(
                {
                    "gamma": gamma,
                    "alpha": alpha,
                    "n_versions": N_SIMULATIONS,
                    "n_edges_per_version": int(totals.n_edges.iloc[0]),
                    "n_inference_steps": int(totals.n_inference_steps.iloc[0]),
                    "n_root_fallbacks": int(totals.n_root_fallbacks.iloc[0]),
                    "n_zero_fcount_steps": int(totals.n_zero_fcount_steps.mean()),
                }
            )
            print(f"\t - Edges per version: {int(totals.n_edges.iloc[0]):,}")

    if summary_records:
        summary_path = os.path.join(OUTPUT_DIR, "reconstruction_summary.parquet")
        summary_df = pd.DataFrame.from_records(summary_records)
        summary_df.to_parquet(summary_path, index=False)
        print(f"\nSaved summary: {summary_path}")
        print(summary_df.to_string(index=False))

    print("--- Script complete ---")
