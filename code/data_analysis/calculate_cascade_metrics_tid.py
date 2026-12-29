"""
Purpose:
    Calculate missing metrics for the cascades reconstructed with the time inferred diffusion method.

Note:
    Below we skip cascade_id = "0". This is an edge case in which the placeholder tweet ID is too
    long for igraph to store as a vertex name; igraph truncates it, which breaks the lookups that
    follow. The size of this cascade = 1, so we simply skip it. The max
    'name' size allowed seems to be 10. tweet_id lengths in the entire dataset (all cascades,
    before removing those with missing data or size = 1) are as seen below.
    ```
    Counter(list(df['tid'].map(len)) + list(df['cascade_root_tid'].map(len)))
    -----------------------------------------------------
    Counter({10: 1, <-- cascade_id = 0 'tid'
            1: 20,
            6: 1793645,
            7: 6027852,
            4: 38927,
            5: 159666,
            3: 1788,
            2: 180,
            18: 1}) <-- cascade_id = 0 'cascade_root_tid'
    ```

Input:
    None. Paths are set and data is loaded in.

Output:
    - .parquet file: data/vosoughi/cascade_metrics/time_inferred_diffusion_metrics.parquet
    - Columns: ['cascade_id', 'depth', 'structural_virality', 'max_breadth']
    - Definitions of the above are the same as in calculate_cascade_metrics.py

Authors:
- Matthew DeVerna
"""

import os

import pandas as pd

from collections import Counter

from igraph import Graph

from pkg.paths import VOSOUGHI_CLEANED_DIR, VOSOUGHI_METRICS_DIR, VOSOUGHI_TID_DIR

DATA_DIR = VOSOUGHI_CLEANED_DIR
TID_CASCADES_DIR = VOSOUGHI_TID_DIR
METRICS_DIR = VOSOUGHI_METRICS_DIR


def calculate_max_breadth(graph, root_id):
    """
    Calculate the maximum breadth of the cascade.

    Notes: Conducts a BFS from the root node, recording the depth of each node.
        At the end, count the number of nodes at each depth, the max count will
        be the maximum breadth.

    Parameters:
    ----------
    - graph (igraph.Graph): the cascade graph
    - root_id (int): the ID of the root node. Not the "tid", which is the "name" parameter.

    Returns:
    ----------
    - max_breadth (int): the maximum breadth
    """
    depth_counter = Counter()
    # advanced=True includes the depth as we go
    for step_info in graph.bfsiter(root_id, advanced=True):
        curr_vertex, depth, parent_vertex = step_info[0], step_info[1], step_info[2]
        depth_counter[depth] += 1

    # Returns a descending sorted list of (depth, count) tuples
    return depth_counter.most_common()[0][1]


if __name__ == "__main__":
    print("Loading data...")
    df = pd.read_parquet(os.path.join(DATA_DIR, "clean_raw_data_anon.parquet"))
    print(f"\t- Success.")

    print("Creating a map from cascade ID to root tweet ID for all cascade IDs...")
    roots = df[df.parent_tid == "-1"]
    cas_to_root_tid = {}
    for cas_id, cas_root_tid in zip(roots.cascade_id, roots.cascade_root_tid):
        cas_to_root_tid[cas_id] = cas_root_tid
    print(f"\t- Done.")

    print("Loading the TID node and edge tables...")
    edges = pd.read_parquet(os.path.join(TID_CASCADES_DIR, "tid_edges.parquet"))
    nodes = pd.read_parquet(os.path.join(TID_CASCADES_DIR, "tid_nodes.parquet"))
    edges_by_cascade = {cid: frame for cid, frame in edges.groupby("cascade_id")}
    print(f"\t- Done.")

    cascade_ids = list(nodes.cascade_id.unique())
    num_casades = len(cascade_ids)
    print(f"Calculating metrics for {num_casades} graphs...")
    metric_records = []
    for cas_num, (cascade_id, node_frame) in enumerate(nodes.groupby("cascade_id")):
        if cascade_id == "0":
            continue
        print(f"\t- Working on cascade {cascade_id} ({cas_num}/{num_casades})...")

        # Rebuild the TID cascade graph (one deterministic version per cascade)
        g = Graph(directed=True)
        g.add_vertices(list(node_frame.node))
        cascade_edges = edges_by_cascade.get(cascade_id)
        if cascade_edges is not None:
            g.add_edges(list(zip(cascade_edges.source, cascade_edges.target)))

        g.to_undirected()  # Changes graph in place
        assert not g.is_directed()

        cascade_root_tid = cas_to_root_tid[cascade_id]
        root_index = g.vs.find(name=cascade_root_tid).index

        depth = g.eccentricity(root_index)
        structural_virality = g.average_path_length()
        size = g.vcount()
        max_breadth = calculate_max_breadth(g, root_id=root_index)

        metric_records.append(
            {
                "cascade_id": cascade_id,
                "depth": depth,
                "structural_virality": structural_virality,
                "size": size,
                "max_breadth": max_breadth,
            }
        )
    print(f"\t- Done.\n")

    metric_records_df = pd.DataFrame.from_records(metric_records)
    fname = "time_inferred_diffusion_metrics.parquet"
    output_full_path = os.path.join(METRICS_DIR, fname)
    print(f"\t- Saving {output_full_path}")
    os.makedirs(METRICS_DIR, exist_ok=True)
    metric_records_df.to_parquet(output_full_path)
    print("Script complete.")
