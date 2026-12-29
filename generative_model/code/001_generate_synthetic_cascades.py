"""
Purpose:
    Generate synthetic ground-truth cascades with a beta-parameterized independent cascade
    model. The model relaxes the two assumptions that the Time-Inferred Diffusion (TID)
    heuristic relies on: (1) that a resharer's parent is the most recent participant, and
    (2) that a resharer can only be exposed by an account they follow.

Approach:
    Each synthetic cascade mirrors one empirical Bluesky cascade: it keeps the same root,
    the same size, and reuses the empirical timestamps, reassigned in generation order.
    Starting from the root, we repeatedly add one node:
        - Parent: with probability 1-beta the most recently added node, otherwise a
            uniformly random node already in the cascade. The very first parent is always
            the root, since it is the only option.
        - Child: with probability 1-beta a uniformly random follower of the parent that is
            not yet in the cascade, otherwise a uniformly random node from the full set of
            users in the data that is not yet in the cascade.
    When beta = 0 the process is exactly TID's assumption set, so TID should reconstruct
    these cascades perfectly. As beta grows, both assumptions break down.

Input:
    None. Paths are set in `pkg.paths` and data is loaded in.
    Command line arguments select beta, the number of replicates, and the random seed.

Output:
    - One parquet file per replicate:
        `data/generative_model/synthetic_cascades/beta_X_XX/replicate_NNN.parquet`
        Rows represent nodes and columns are:
            - "cascade_id" (str): URI of the empirical post the synthetic cascade mirrors
            - "order_idx" (int): position of the node in the generation order (0 = root)
            - "node" (str): DID of the user at this position
            - "parent" (str): DID of this node's true parent (None for the root)
            - "tstamp" (int): Unix timestamp (seconds) assigned to this node
            - "parent_rule" (str): how the parent was chosen (None for the root)
                - "root_only": the root was the only node available
                - "latest": the most recently added node (the 1-beta branch)
                - "random": a uniformly random node in the cascade (the beta branch)
            - "draw_type" (str): how the node itself was drawn (None for the root)
                - "follower": a uniformly random follower of the parent (the 1-beta branch)
                - "follower_fallback": the parent had no available follower, so the node was
                    drawn uniformly from all users
                - "random": a uniformly random user in the data (the beta branch)
    - One summary parquet per beta:
        `data/generative_model/synthetic_cascades/generation_summary_beta_X_XX.parquet`
        Rows represent replicates and columns are:
            - "beta" (float): the beta value used
            - "replicate" (int): the replicate number
            - "n_cascades" (int): number of synthetic cascades generated
            - "n_steps" (int): number of nodes added after the root
            - "n_parent_root_only" (int): steps where the root was the only possible parent
            - "n_parent_latest" (int): steps where the parent was the most recent node
            - "n_parent_random" (int): steps where the parent was chosen at random
            - "n_child_follower" (int): steps where the child came from the parent's followers
            - "n_child_follower_fallback" (int): steps where the follower draw was requested
                but the parent had no available follower, forcing a uniform draw
            - "n_child_random" (int): steps where the child was drawn uniformly by design

Author: Matthew DeVerna
"""

import argparse
import os

import numpy as np
import pandas as pd

from pkg import bluesky_utils as ru
from pkg.paths import GM_SYNTHETIC_CASCADES_DIR


# Constants
OUTPUT_DIR = str(GM_SYNTHETIC_CASCADES_DIR)
N_REPLICATES = 10
SEED = 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic ground-truth cascades with the beta model."
    )
    parser.add_argument(
        "--beta",
        required=True,
        type=float,
        help=(
            "Probability of breaking each of TID's assumptions. 0 reproduces TID's "
            "assumption set exactly; 1 ignores recency and the follower graph entirely."
        ),
    )
    parser.add_argument(
        "--n-replicates",
        type=int,
        default=N_REPLICATES,
        help=f"Number of independent replicates to generate. Default: {N_REPLICATES}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Base random seed. Replicate n uses seed + n. Default: {SEED}",
    )
    args = parser.parse_args()
    if not 0 <= args.beta <= 1:
        parser.error("--beta must be between 0 and 1 (inclusive).")
    return args


def draw_random_node(rng, node_universe, in_cascade):
    """
    Draw a uniformly random node from the full data that is not already in the cascade.

    Parameters:
    -----------
    - rng (numpy.random.Generator) : the random number generator
    - node_universe (numpy.ndarray) : array of all user DIDs in the data
    - in_cascade (set) : DIDs already present in the cascade

    Returns:
    ----------
    - node (str) : the selected DID
    """
    # Cascades are tiny relative to the node universe, so rejection sampling is cheap
    n_nodes = len(node_universe)
    while True:
        candidate = node_universe[rng.integers(n_nodes)]
        if candidate not in in_cascade:
            return candidate


def generate_one_cascade(record, beta, rng, followers_lists, node_universe):
    """
    Generate a single synthetic cascade mirroring one empirical cascade.

    Parameters:
    -----------
    - record (dict) : one element of `pkg.bluesky_utils.build_cascade_records()` output
    - beta (float) : probability of breaking each of TID's assumptions
    - rng (numpy.random.Generator) : the random number generator
    - followers_lists (dict) : maps a DID to a list of the DIDs that follow it
    - node_universe (numpy.ndarray) : array of all user DIDs in the data

    Returns:
    ----------
    - rows (list[dict]) : one dict per node, matching the output schema in the module docstring
    """
    cascade_id = record["cascade_id"]
    tstamps = record["tstamps"]
    size = len(record["users"])
    root = record["users"][0]

    ordered_nodes = [root]
    in_cascade = {root}
    rows = [
        {
            "cascade_id": cascade_id,
            "order_idx": 0,
            "node": root,
            "parent": None,
            "tstamp": tstamps[0],
            "parent_rule": None,
            "draw_type": None,
        }
    ]

    for idx in range(1, size):
        # --- Select the parent ---
        if idx == 1:
            # The root is the only node in the cascade, so it is necessarily the parent
            parent = root
            parent_rule = "root_only"
        elif rng.random() >= beta:
            parent = ordered_nodes[-1]
            parent_rule = "latest"
        else:
            parent = ordered_nodes[rng.integers(len(ordered_nodes))]
            parent_rule = "random"

        # --- Select the child ---
        if rng.random() >= beta:
            available = [
                user
                for user in followers_lists.get(parent, ())
                if user not in in_cascade
            ]
            if available:
                child = available[rng.integers(len(available))]
                draw_type = "follower"
            else:
                # The parent has no follower left to infect, so we must draw at random
                child = draw_random_node(rng, node_universe, in_cascade)
                draw_type = "follower_fallback"
        else:
            child = draw_random_node(rng, node_universe, in_cascade)
            draw_type = "random"

        ordered_nodes.append(child)
        in_cascade.add(child)
        rows.append(
            {
                "cascade_id": cascade_id,
                "order_idx": idx,
                "node": child,
                "parent": parent,
                "tstamp": tstamps[idx],
                "parent_rule": parent_rule,
                "draw_type": draw_type,
            }
        )

    return rows


def summarize_replicate(df, beta, replicate):
    """
    Summarize one replicate's generation choices.

    Recomputed from the saved file so the summary is correct even when a replicate was
    skipped during this run because it already existed.

    Parameters:
    -----------
    - df (pandas.DataFrame) : one replicate's synthetic cascade nodes
    - beta (float) : the beta value used
    - replicate (int) : the replicate number

    Returns:
    ----------
    - summary (dict) : one summary record, matching the output schema in the module docstring
    """
    steps = df[df.order_idx > 0]
    parent_counts = steps.parent_rule.value_counts()
    draw_counts = steps.draw_type.value_counts()
    return {
        "beta": beta,
        "replicate": replicate,
        "n_cascades": int(df.cascade_id.nunique()),
        "n_steps": int(len(steps)),
        "n_parent_root_only": int(parent_counts.get("root_only", 0)),
        "n_parent_latest": int(parent_counts.get("latest", 0)),
        "n_parent_random": int(parent_counts.get("random", 0)),
        "n_child_follower": int(draw_counts.get("follower", 0)),
        "n_child_follower_fallback": int(draw_counts.get("follower_fallback", 0)),
        "n_child_random": int(draw_counts.get("random", 0)),
    }


if __name__ == "__main__":
    args = parse_args()
    beta = args.beta
    n_replicates = args.n_replicates
    seed = args.seed

    beta_dir_name = f"beta_{beta:.2f}".replace(".", "_")
    out_dir = os.path.join(OUTPUT_DIR, beta_dir_name)
    os.makedirs(out_dir, exist_ok=True)

    print("#" * 50)
    print(f"BETA = {beta:.2f}")
    print("#" * 50)

    print("Loading the follower graph...")
    _, followers = ru.load_follower_maps()
    # Materialize as sorted lists so draws are reproducible given the seed
    followers_lists = {user: sorted(f) for user, f in followers.items()}
    print(f"\t - Users with at least one follower: {len(followers_lists):,}")

    print("Loading the empirical Bluesky cascades...")
    data = ru.load_bluesky_cascades()
    records = ru.build_cascade_records(data)
    node_universe = np.array(sorted(set(data.author)))
    print(f"\t - Cascades: {len(records):,}")
    print(f"\t - Nodes in the data: {len(node_universe):,}")

    for replicate in range(1, n_replicates + 1):
        out_path = os.path.join(out_dir, f"replicate_{str(replicate).zfill(3)}.parquet")
        if os.path.exists(out_path):
            print(f"\t - Replicate {replicate} already generated. Skipping...")
            continue

        print(f"\t - Generating replicate {replicate}/{n_replicates}...")
        rng = np.random.default_rng(seed + replicate)

        all_rows = []
        for record in records:
            all_rows.extend(
                generate_one_cascade(record, beta, rng, followers_lists, node_universe)
            )

        pd.DataFrame.from_records(all_rows).to_parquet(out_path, index=False)

    print("Summarizing generation choices across all replicates...")
    summary_records = []
    for fname in sorted(f for f in os.listdir(out_dir) if f.startswith("replicate_")):
        replicate = int(fname.replace("replicate_", "").replace(".parquet", ""))
        rep_df = pd.read_parquet(os.path.join(out_dir, fname))
        summary_records.append(summarize_replicate(rep_df, beta, replicate))

    summary_path = os.path.join(OUTPUT_DIR, f"generation_summary_{beta_dir_name}.parquet")
    summary_df = pd.DataFrame.from_records(summary_records)
    summary_df.to_parquet(summary_path, index=False)

    total_steps = summary_df.n_steps.sum()
    print(
        f"\t - Follower-draw fallback rate: "
        f"{summary_df.n_child_follower_fallback.sum() / total_steps:.4f}"
    )
    print(
        f"\t - Child drawn from parent's followers: "
        f"{summary_df.n_child_follower.sum() / total_steps:.4f}"
    )
    print(
        f"\t - Parent was the most recent node: "
        f"{(summary_df.n_parent_latest.sum() + summary_df.n_parent_root_only.sum()) / total_steps:.4f}"
    )
    print(f"\t - Saved summary: {summary_path}")

    print("--- Script complete ---")
