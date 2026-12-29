"""
Purpose:
    Generate all cascades based on the time inferred diffusion method.

Note:
    We are simply using the source target maps provided in the replication code.
    TID is deterministic, so there is a single version of each cascade.

Input:
    None. Paths are set and data is loaded in.

Output:
    - Two parquet files in the data/vosoughi/tid_reconstructions directory:
        - tid_edges.parquet : one row per edge, columns [cascade_id, source, target]
        - tid_nodes.parquet : one row per node, columns [cascade_id, node]. Needed to
            preserve isolated vertices (e.g., singleton cascades), which an edge list
            alone cannot represent.

Authors:
- Matthew DeVerna
"""
import os

import pandas as pd

from pkg.paths import VOSOUGHI_CLEANED_DIR, VOSOUGHI_TID_DIR

DATA_DIR = VOSOUGHI_CLEANED_DIR
OUTPUT_DIR = VOSOUGHI_TID_DIR


if __name__ == "__main__":
    print("Loading data...")
    data = pd.read_parquet(os.path.join(DATA_DIR, "clean_raw_data_anon.parquet"))
    print(f"\t- Success.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Building the node and edge tables...")
    # One row per node
    nodes = data[["cascade_id", "tid"]].rename(columns={"tid": "node"})
    nodes = nodes.sort_values(["cascade_id", "node"]).reset_index(drop=True)

    # One row per edge. parent_tid == "-1" marks the root, which has no parent.
    edges = data.loc[data.parent_tid != "-1", ["cascade_id", "parent_tid", "tid"]]
    edges = edges.rename(columns={"parent_tid": "source", "tid": "target"})
    edges = edges.sort_values(["cascade_id", "source", "target"]).reset_index(drop=True)

    num_cascades = data.cascade_id.nunique()
    print(f"\t- {num_cascades:,} cascades; {len(nodes):,} nodes; {len(edges):,} edges.")

    edges_path = os.path.join(OUTPUT_DIR, "tid_edges.parquet")
    nodes_path = os.path.join(OUTPUT_DIR, "tid_nodes.parquet")
    print(f"Saving {edges_path}...")
    edges.to_parquet(edges_path, index=False)
    print(f"Saving {nodes_path}...")
    nodes.to_parquet(nodes_path, index=False)

    print("Script complete.")
