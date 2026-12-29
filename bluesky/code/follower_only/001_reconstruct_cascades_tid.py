"""
Purpose:
    Reconstruct all sampled Bluesky cascades using the Time-Inferred Diffusion (TID)
    heuristic and the Bluesky follower graph. This is the reconstruction approach used by
    Vosoughi et al., which requires the follower graph (the main pipeline uses only
    follower counts).

Approach:
    For each resharer, TID considers the users already in the cascade that the resharer
    follows and selects the one who posted most recently. When the resharer follows nobody
    already in the cascade, we fall back to the root (i.e., we assume they saw the original
    post).

Input:
    None. Paths are set in `pkg.paths` and data is loaded in.

Output:
    - One parquet file of all inferred edges:
        `data/bluesky/follower_only/tid_cascades/tid_cascades.parquet`
        Rows represent inferred edges and columns are:
            - "cascade_id" (str): URI of the original post that defines the cascade
            - "source" (str): DID of the inferred parent
            - "target" (str): DID of the resharer
            - "order_idx" (int): temporal position of the resharer within the cascade
            - "used_fallback" (bool): True when the resharer followed nobody already in the
                cascade, so the edge was drawn from the root by default

Author: Matthew DeVerna
"""

import os

import pandas as pd

from pkg import bluesky_utils as ru
from pkg.paths import FO_TID_CASCADES_DIR


# Constants
OUTPUT_DIR = str(FO_TID_CASCADES_DIR)
OUTPUT_FNAME = "tid_cascades.parquet"


def reconstruct_one_cascade(cascade_id, users, followees):
    """
    Apply TID to a single cascade.

    Parameters:
    -----------
    - cascade_id (str) : URI of the original post that defines the cascade
    - users (list[str]) : temporally ordered author DIDs, index 0 is the root
    - followees (dict) : maps a DID to the set of DIDs that user follows

    Returns:
    ----------
    - rows (list[dict]) : one dict per inferred edge, matching the output schema in the
        module docstring
    """
    root = users[0]
    rows = []
    for idx in range(1, len(users)):
        resharer = users[idx]
        parent, used_fallback = ru.tid_parent(resharer, users[:idx], followees, root)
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
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FNAME)

    print("Loading the follower graph...")
    followees, _ = ru.load_follower_maps()
    print(f"\t - Users following at least one account: {len(followees):,}")

    print("Loading the empirical Bluesky cascades...")
    data = ru.load_bluesky_cascades()
    records = ru.build_cascade_records(data)
    print(f"\t - Cascades: {len(records):,}")

    print("Reconstructing cascades with TID...")
    all_rows = []
    for record in records:
        all_rows.extend(
            reconstruct_one_cascade(
                record["cascade_id"], record["users"], followees
            )
        )

    edges_df = pd.DataFrame.from_records(all_rows)
    edges_df.to_parquet(output_path, index=False)

    n_edges = len(edges_df)
    n_fallback = int(edges_df.used_fallback.sum())
    print(f"\t - Inferred edges: {n_edges:,}")
    print(
        f"\t - Root fallbacks (resharer followed nobody in the cascade): "
        f"{n_fallback:,} ({100 * n_fallback / n_edges:.2f}%)"
    )

    # The same breakdown restricted to cascades where inference is actually required
    sizes = edges_df.cascade_id.value_counts() + 1
    big = edges_df[edges_df.cascade_id.isin(sizes[sizes >= 3].index)]
    if len(big):
        print(
            f"\t - Root fallback rate among cascades with 3+ nodes: "
            f"{100 * big.used_fallback.mean():.2f}% ({len(big):,} edges)"
        )

    print(f"\t - Saved: {output_path}")
    print("--- Script complete ---")
