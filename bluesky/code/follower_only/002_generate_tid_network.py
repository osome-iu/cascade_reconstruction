"""
Purpose: Create the TID reshare network from the TID-reconstructed Bluesky cascades.

Approach:
    - Aggregate every inferred parent -> child edge across all cascades into one directed
        network.
    - Edge weights count how many times a given parent -> child pair appears across cascades.
    - Vertices are seeded from the full author set so the node set matches the naive
        network.

Input: None
    - Reads data files based on hardcoded paths (see constants below)

Output: One TID reshare network
    - Filename form: `tid_network.gmlz`
    - Directed and weighted. Vertex "name" attributes are Bluesky DIDs.

Author: Matthew DeVerna
"""

import os

import pandas as pd

from pkg import bluesky_utils as ru
from pkg.cascade_io import build_weighted_network
from pkg.paths import FO_NETWORKS_DIR, FO_TID_CASCADES_DIR


# Constants
TID_CASCADES_FILE = os.path.join(FO_TID_CASCADES_DIR, "tid_cascades.parquet")
OUTPUT_DIR = str(FO_NETWORKS_DIR)
OUTPUT_FNAME = "tid_network.gmlz"


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FNAME)

    print("Loading the TID cascade edges...")
    edges_df = pd.read_parquet(TID_CASCADES_FILE)
    print(f"\t - Edges: {len(edges_df):,}")

    print("Loading the full author set...")
    data = ru.load_bluesky_cascades()
    all_vertices = sorted(set(data.author))
    print(f"\t - Vertices: {len(all_vertices):,}")

    print("Generating the network...")
    global_net = build_weighted_network(edges_df, all_vertices)
    print(f"\t - Nodes: {global_net.vcount():,}  Edges: {global_net.ecount():,}")

    print("Saving the network...")
    global_net.write_graphmlz(output_path)
    print(f"\t - Saved: {output_path}")

    print("--- Script complete ---")
