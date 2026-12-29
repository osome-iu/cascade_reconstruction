"""
Purpose:
    Reconstruct the synthetic ground-truth cascades using the Time-Inferred Diffusion (TID)
    heuristic. Because we know the true parent of every node in these cascades, comparing
    the TID reconstruction to the ground truth tells us exactly how well TID recovers a
    diffusion process generated under a known set of assumptions.

Approach:
    For each resharer, TID considers the users already in the cascade that the resharer
    follows and selects the one who posted most recently. When the resharer follows nobody
    already in the cascade, we fall back to the root (i.e., we assume they saw the original
    post). This mirrors the follower-graph reconstruction approach of Vosoughi et al.

Input:
    None beyond command line arguments. Reads the synthetic cascades written by
    `001_generate_synthetic_cascades.py` for the requested beta.

Output:
    - One parquet file per replicate:
        `data/generative_model/tid_reconstructions/beta_X_XX/replicate_NNN.parquet`
        Rows represent inferred edges and columns are:
            - "cascade_id" (str): URI of the cascade this edge belongs to
            - "source" (str): DID of the inferred parent
            - "target" (str): DID of the resharer
            - "order_idx" (int): position of the resharer in the generation order
            - "used_fallback" (bool): True when the resharer followed nobody already in the
                cascade, so the edge was drawn from the root by default

Author: Matthew DeVerna
"""

import argparse
import os

import pandas as pd

from pkg import bluesky_utils as ru
from pkg.paths import GM_SYNTHETIC_CASCADES_DIR, GM_TID_RECONSTRUCTIONS_DIR


# Constants
SYNTH_DIR = str(GM_SYNTHETIC_CASCADES_DIR)
OUTPUT_DIR = str(GM_TID_RECONSTRUCTIONS_DIR)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reconstruct synthetic cascades with the TID heuristic."
    )
    parser.add_argument(
        "--beta",
        required=True,
        type=float,
        help="The beta value whose synthetic cascades should be reconstructed.",
    )
    args = parser.parse_args()
    return args


def reconstruct_one_cascade(cascade_id, nodes, followees):
    """
    Apply TID to a single synthetic cascade.

    Parameters:
    -----------
    - cascade_id (str) : URI of the cascade
    - nodes (list[str]) : DIDs in generation order, index 0 is the root
    - followees (dict) : maps a DID to the set of DIDs that user follows

    Returns:
    ----------
    - rows (list[dict]) : one dict per inferred edge, matching the output schema in the
        module docstring
    """
    root = nodes[0]
    rows = []
    for idx in range(1, len(nodes)):
        resharer = nodes[idx]
        parent, used_fallback = ru.tid_parent(resharer, nodes[:idx], followees, root)
        rows.append(
            {
                "cascade_id": cascade_id,
                "source": parent,
                "target": resharer,
                "order_idx": idx,
                "used_fallback": used_fallback,
            }
        )
    return rows


if __name__ == "__main__":
    args = parse_args()
    beta = args.beta

    beta_dir_name = f"beta_{beta:.2f}".replace(".", "_")
    synth_dir = os.path.join(SYNTH_DIR, beta_dir_name)
    out_dir = os.path.join(OUTPUT_DIR, beta_dir_name)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(synth_dir):
        raise FileNotFoundError(
            f"No synthetic cascades found at {synth_dir}. "
            "Run 001_generate_synthetic_cascades.py first."
        )

    print("#" * 50)
    print(f"BETA = {beta:.2f}")
    print("#" * 50)

    print("Loading the follower graph...")
    followees, _ = ru.load_follower_maps()
    print(f"\t - Users following at least one account: {len(followees):,}")

    replicate_files = sorted(
        f for f in os.listdir(synth_dir) if f.startswith("replicate_")
    )
    print(f"Reconstructing {len(replicate_files)} replicate(s)...")

    for fname in replicate_files:
        out_path = os.path.join(out_dir, fname)
        if os.path.exists(out_path):
            print(f"\t - {fname} already reconstructed. Skipping...")
            continue

        print(f"\t - {fname}...")
        synth_df = pd.read_parquet(os.path.join(synth_dir, fname))

        all_rows = []
        for cascade_id, frame in synth_df.groupby("cascade_id", sort=False):
            nodes = list(frame.sort_values("order_idx")["node"])
            all_rows.extend(reconstruct_one_cascade(cascade_id, nodes, followees))

        edges_df = pd.DataFrame.from_records(all_rows)
        edges_df.to_parquet(out_path, index=False)
        fallback_rate = edges_df.used_fallback.mean()
        print(f"\t\t - Edges: {len(edges_df):,}  root fallback rate: {fallback_rate:.4f}")

    print("--- Script complete ---")
