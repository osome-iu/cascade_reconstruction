"""
Purpose: Create multiple versions of the retweet network from
    the PDI versions of cascades that we have generated.

Approach:
    - We create versions of the full network by putting together all version 1
        cascades, all version 2 cascades, and so on.
    - Note that each cascade has either one or one hundred versions.
    - Only one verson is created if the cascade has a length of 2, since we can
        infer the true cascade perfectly (based on timestamps).
    - Out of our 10k sampled cascades, 5,004 have length > 2 (have 100 versions),
        and 4,996 have length = 2 (have only one version).
    - As a result, for cascades with only one version, that version is utilized in
        all versions of the network.

Input: None
    - Reads the parquet edge lists written by 001_reconstruct_all_cascades.py
        (see constants below)

Output: Multiple versions of the retweet network
    - Filename form: `gamma_{g}/alpha_{a}/network_version_{n}.gmlz`

Author: Matthew DeVerna
"""
import os

from collections import Counter

from igraph import Graph
from joblib import Parallel, delayed

from pkg.cascade_io import read_edge_list
from pkg.paths import (
    MIDTERM_NETWORKS_DIR,
    MIDTERM_RECON_DIR,
    param_dir_name,
    version_path,
)


# Constants
NUM_NET_VERSIONS = 100
DATA_DIR = MIDTERM_RECON_DIR
OUTPUT_DIR = MIDTERM_NETWORKS_DIR
GAMMA_VALUES = [0.25, 0.5, 0.75]
ALPHA_VALUES = [1.1, 2.0, 3.0]


def generate_network(all_edges, netv):
    """
    Generate global network.

    Parameters
    ----------
    - all_edges (list[tuple]): (source, target) user-ID tuples from every cascade that
        will be combined to create the global network
    - netv (int) : the version of the network (added to the network meta data)

    Returns
    ---------
    - global_net (igraph.Graph): Directed retweet network inclusive of all cascades
    """
    # Collect all verticies.
    # Use "names" (user IDs) to be consistent across cascades
    all_vertices = set()
    for source, target in all_edges:
        all_vertices.add(source)
        all_vertices.add(target)

    # Create the global network and add the vertices and edges
    global_net = Graph(directed=True)
    global_net["version"] = netv
    global_net.add_vertices(list(all_vertices))
    global_net.add_edges(list(set(all_edges)))

    # Determine edge weights
    edge_weight_counter = Counter()
    for edge in all_edges:
        edge_weight_counter[edge] += 1

    # Update weights
    global_net.es["weight"] = [
        edge_weight_counter[
            (global_net.vs[edge.source]["name"], global_net.vs[edge.target]["name"])
        ]
        for edge in global_net.es
    ]

    return global_net


if __name__ == "__main__":
    for gamma in GAMMA_VALUES:
        for alpha in ALPHA_VALUES:
            print(f"Begin: gamma = {gamma}, alpha = {alpha}")

            out_dir = os.path.join(
                OUTPUT_DIR, param_dir_name("gamma", gamma), param_dir_name("alpha", alpha)
            )
            os.makedirs(out_dir, exist_ok=True)

            # Skip if all networks have been generated
            if len(os.listdir(out_dir)) == NUM_NET_VERSIONS:
                print(f"\t - All networks have been generated. Skipping...")
                continue

            print("Beginning network generation...")

            def process_version(netv):
                v_str = str(netv).zfill(3)
                output_path = os.path.join(out_dir, f"network_version_{v_str}.gmlz")
                if not os.path.exists(output_path):
                    edges_df = read_edge_list(version_path(DATA_DIR, gamma, alpha, netv))
                    all_edges = list(zip(edges_df.source, edges_df.target))
                    global_net = generate_network(all_edges, netv)
                    global_net.write_graphmlz(output_path)
                    print(f"\t - Generated version {netv}.")

            # Parallel execution
            Parallel(n_jobs=-1)(
                delayed(process_version)(netv) for netv in range(1, NUM_NET_VERSIONS + 1)
            )

    print("--- Script complete ---")
