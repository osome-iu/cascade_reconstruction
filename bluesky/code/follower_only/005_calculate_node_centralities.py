"""
Purpose:
    Calculate node centralities for the TID and PDI-follower-only Bluesky networks. These
    are the node-influence measurements behind the Supplementary Information follower-only
    correlation table and figure.

Inputs:
    None, networks loaded with constants below

Output:
    - .parquet files, one per network
        - TID:    `tid_network_centralities.parquet`
        - PDI-FO: `pdi_fo_network_v_NNN_gamma_G_alpha_A.parquet`
    - Rows represent nodes and columns are:
        - "network_type": "tid" or "pdi_follower_only"
        - "net_v": the network version (null for TID)
        - "gamma": gamma value used to generate the network (null for TID)
        - "alpha": alpha value used to generate the network (null for TID)
        - "user_id": user id (node "name")
        - "degree": node out degree
        - "strength": node out strength
        - "kcore": node kcore (based on out degree)
        - "eigenval": node eigenvector centrality (weighted)

Authors:
- Matthew DeVerna
- Francesco Pierri
"""

import multiprocessing
import os
import warnings

# Suppress specific RuntimeWarning (for eigenvector centrality)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import pandas as pd

from igraph import Graph
from joblib import Parallel, delayed

from midterm.utils import collect_files_recursively

from pkg.paths import FO_NETWORKS_DIR, FO_NETWORKS_STATS_DIR


# Constants
NETWORKS_DIR = str(FO_NETWORKS_DIR)
TID_NET_FILE = os.path.join(NETWORKS_DIR, "tid_network.gmlz")
PDI_FO_NETWORKS_DIR = os.path.join(NETWORKS_DIR, "pdi_follower_only")
OUTPUT_DIR = str(FO_NETWORKS_STATS_DIR / "centralities")
MATCHING_STR = "*.gmlz"
N_PROCS = multiprocessing.cpu_count()


def extract_params(file_path):
    """
    Extract gamma and alpha parameters from full path.

    Example path:
    - ".../pdi_follower_only/gamma_0_25/alpha_1_1/network_version_001.gmlz"

    Parameters
    ----------
    - file_path (str) : full path to network file

    Return
    ----------
    - params (dict) : dictionary with following form
        {
            "alpha" : float,
            "gamma" : float
        }
    """
    path_components = file_path.split("/")

    for component in path_components:
        if component.startswith("gamma_"):
            gamma = float(component.replace("gamma_", "").replace("_", "."))
        elif component.startswith("alpha_"):
            alpha = float(component.replace("alpha_", "").replace("_", "."))

    return {"alpha": alpha, "gamma": gamma}


def calculate_centralities(file_path, network_type, version, gamma, alpha):
    """
    Calculate all node centralities for a single network.

    Parameters
    ----------
    - file_path (str) : full path to the GraphMLz network file
    - network_type (str) : "tid" or "pdi_follower_only"
    - version (int) : the network version number (None for TID)
    - gamma (float) : gamma value used to generate the network (None for TID)
    - alpha (float) : alpha value used to generate the network (None for TID)

    Return
    ----------
    - df (pandas.DataFrame) : one row per node, matching the output schema in the
        module docstring
    """
    graph = Graph.Read_GraphMLz(file_path)
    weights = graph.es["weight"]

    # Simple centralities
    degree = graph.degree(mode="out")
    strength = graph.strength(mode="out", weights=weights)

    # k-core
    coreness = graph.coreness(mode="out")

    # Eigenvector centrality
    eigens = graph.eigenvector_centrality(weights=weights)

    centrality_records = []
    data_zip = zip(list(graph.vs), degree, strength, coreness, eigens)
    for node, degr, stren, kcore, eig in data_zip:
        centrality_records.append(
            {
                "network_type": network_type,
                "net_v": version,
                "gamma": gamma,
                "alpha": alpha,
                "user_id": node["name"],
                "degree": degr,
                "strength": stren,
                "kcore": kcore,
                "eigenval": eig,
            }
        )
    return pd.DataFrame.from_records(centrality_records)


def process_network(file_path, network_type, version, gamma, alpha, output_path):
    """
    Calculate and save centralities for one network.

    Parameters
    ----------
    - file_path (str) : full path to the GraphMLz network file
    - network_type (str) : "tid" or "pdi_follower_only"
    - version (int) : the network version number (None for TID)
    - gamma (float) : gamma value used to generate the network (None for TID)
    - alpha (float) : alpha value used to generate the network (None for TID)
    - output_path (str) : where to write the parquet file

    Return
    ----------
    - n_rows (int) : number of rows written
    """
    df = calculate_centralities(file_path, network_type, version, gamma, alpha)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    return len(df)


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Working on the TID network...")
    tid_output = os.path.join(OUTPUT_DIR, "tid_network_centralities.parquet")
    if os.path.exists(tid_output):
        print("\t - Already calculated. Skipping...")
    else:
        n_rows = process_network(TID_NET_FILE, "tid", None, None, None, tid_output)
        print(f"\t - Rows: {n_rows:,}")

    print("Working on the PDI-follower-only networks...")
    files = sorted(
        collect_files_recursively(
            matching_str=MATCHING_STR, dirname=PDI_FO_NETWORKS_DIR
        )
    )
    print(f"\t - Found {len(files):,} network(s)")

    jobs = []
    for file_path in files:
        params = extract_params(file_path)
        # Basename format: network_version_001.gmlz
        basename = os.path.basename(file_path)
        version = int(basename.split("_")[-1].split(".")[0])

        net_ver_str = f"pdi_fo_network_v_{str(version).zfill(3)}"
        param_str = f"_gamma_{params['gamma']}_alpha_{params['alpha']}"
        output_path = os.path.join(OUTPUT_DIR, f"{net_ver_str}{param_str}.parquet")
        if os.path.exists(output_path):
            continue
        jobs.append(
            (file_path, version, params["gamma"], params["alpha"], output_path)
        )

    if not jobs:
        print("\t - All centralities have been calculated. Skipping...")
    else:
        print(f"\t - Calculating centralities for {len(jobs):,} network(s)...")
        Parallel(n_jobs=N_PROCS, backend="loky", verbose=1)(
            delayed(process_network)(
                file_path, "pdi_follower_only", version, gamma, alpha, output_path
            )
            for file_path, version, gamma, alpha, output_path in jobs
        )

    print("--- Script complete ---")
