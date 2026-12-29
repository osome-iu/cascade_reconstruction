"""
Purpose: Create the 900 PDI-follower-only reshare networks from the reconstructed cascades.

Approach:
    - One network is built per (gamma, alpha, version) by aggregating that version's
        cascade edges.
    - Vertices are seeded from the full author set so every network has the same node set
        as the naive network.

Input: None
    - Reads the edge lists written by 003_reconstruct_cascades_pdi_follower_only.py

Output: 900 reshare networks (100 versions for each of nine gamma/alpha settings)
    - Path form:
        `data/bluesky/follower_only/networks/pdi_follower_only/gamma_G/alpha_A/network_version_NNN.gmlz`
    - Directed and weighted. Vertex "name" attributes are Bluesky DIDs. The network version,
        gamma, and alpha are stored as graph attributes.

Author: Matthew DeVerna
"""

import multiprocessing
import os
import pandas as pd

from joblib import Parallel, delayed

from pkg import bluesky_utils as ru
from pkg.cascade_io import build_weighted_network
from pkg.paths import FO_NETWORKS_DIR, FO_RECON_DIR, param_dir_name


# Constants
CASCADES_DIR = str(FO_RECON_DIR)
OUTPUT_DIR = str(FO_NETWORKS_DIR / "pdi_follower_only")
GAMMA_VALUES = [0.25, 0.5, 0.75]
ALPHA_VALUES = [1.1, 2.0, 3.0]
N_PROCS = multiprocessing.cpu_count()


def process_version(cascade_path, output_path, all_vertices, gamma, alpha, netv):
    """
    Build and write one network version.

    Parameters:
    -----------
    - cascade_path (str) : parquet edge list for this version
    - output_path (str) : where to write the GraphMLz network
    - all_vertices (list[str]) : every user DID that should appear in the network
    - gamma (float) : gamma value used to reconstruct these cascades
    - alpha (float) : alpha value used to reconstruct these cascades
    - netv (int) : the network version number

    Returns:
    ----------
    - stats (tuple) : (node count, edge count) of the resulting network
    """
    edges_df = pd.read_parquet(cascade_path)
    global_net = build_weighted_network(edges_df, all_vertices)
    global_net["version"] = netv
    global_net["gamma"] = gamma
    global_net["alpha"] = alpha
    global_net.write_graphmlz(output_path)
    return global_net.vcount(), global_net.ecount()


if __name__ == "__main__":
    print("Loading the full author set...")
    data = ru.load_bluesky_cascades()
    all_vertices = sorted(set(data.author))
    print(f"\t - Vertices: {len(all_vertices):,}")

    for gamma in GAMMA_VALUES:
        gamma_dir_name = param_dir_name("gamma", gamma)

        print("#" * 50)
        print(f"gamma = {gamma}".upper())
        print("#" * 50)

        for alpha in ALPHA_VALUES:
            alpha_dir_name = param_dir_name("alpha", alpha)
            in_dir = os.path.join(CASCADES_DIR, gamma_dir_name, alpha_dir_name)
            out_dir = os.path.join(OUTPUT_DIR, gamma_dir_name, alpha_dir_name)
            os.makedirs(out_dir, exist_ok=True)

            print(f"Begin: {gamma_dir_name}/{alpha_dir_name}")

            cascade_files = sorted(
                f for f in os.listdir(in_dir) if f.startswith("v_")
            )
            jobs = []
            for fname in cascade_files:
                netv = int(fname.replace("v_", "").replace(".parquet", ""))
                output_path = os.path.join(
                    out_dir, f"network_version_{str(netv).zfill(3)}.gmlz"
                )
                if os.path.exists(output_path):
                    continue
                jobs.append(
                    (os.path.join(in_dir, fname), output_path, netv)
                )

            if not jobs:
                print("\t - All networks have been generated. Skipping...")
                continue

            print(f"\t - Generating {len(jobs)} network(s)...")
            results = Parallel(n_jobs=N_PROCS, backend="loky")(
                delayed(process_version)(
                    cascade_path, output_path, all_vertices, gamma, alpha, netv
                )
                for cascade_path, output_path, netv in jobs
            )
            n_nodes, n_edges = results[0]
            print(f"\t - Example network: {n_nodes:,} nodes, {n_edges:,} edges")

    print("--- Script complete ---")
