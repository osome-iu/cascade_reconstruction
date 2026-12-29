"""
Purpose:
    This script detects communities in the TID and PDI-follower-only networks using the
    Louvain method, and compares the resulting partitions to the naive network's partition.

    We calculate jaccard similarities for the following cases:
        - Naive network vs. itself 100x vs. the reference Louvain run
        - Naive network vs. the TID network 100x
        - Naive network vs. each PDI-follower-only network version 100x

Inputs:
    Naive network file (naive_network.gmlz)
    TID network file and PDI-follower-only network files

Outputs:
    Parquet file with modularity values for each network version. Columns are:
        - network_type (str): "naive", "tid", or "pdi_follower_only"
        - modularity (float): modularity value
        - net_version (str): network version number (None for the naive and TID networks)
        - gamma (float): gamma parameter (None for the naive and TID networks)
        - alpha (float): alpha parameter (None for the naive and TID networks)
    Parquet file with Jaccard similarity indices comparing each network's partition to the
    naive reference partition. Same columns, with jaccard_sim (float) in place of modularity.

Author: Matthew DeVerna
"""

import glob
import multiprocessing
import os
import time

import igraph as ig
import pandas as pd

from clusim.clustering import Clustering
from joblib import Parallel, delayed

import clusim.sim as sim

# Ensures the relative paths work when running the script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from midterm.utils import get_logger

from pkg.paths import BLUESKY_NETWORKS_DIR, FO_NETWORKS_DIR, FO_NETWORKS_STATS_DIR


# Set input paths
NAIVE_NET_FILE = str(BLUESKY_NETWORKS_DIR / "naive_network.gmlz")
NETWORKS_DIR = str(FO_NETWORKS_DIR)
TID_NET_FILE = os.path.join(NETWORKS_DIR, "tid_network.gmlz")
PDI_FO_NETWORKS_DIR = os.path.join(NETWORKS_DIR, "pdi_follower_only")
GAMMA_DIRS = ["gamma_0_5", "gamma_0_25", "gamma_0_75"]
ALPHA_DIRS = ["alpha_1_1", "alpha_2_0", "alpha_3_0"]

# Set up output directories
COMMUNITIES_DIR = str(FO_NETWORKS_STATS_DIR / "communities")
PER_NETWORK_DIR = os.path.join(COMMUNITIES_DIR, "per_network")
REFERENCE_FILE = os.path.join(COMMUNITIES_DIR, "naive_reference_partition.parquet")

# The log is disposable and lives inside the repo (logs/ is gitignored)
LOG_DIR = "logs"
LOG_FNAME = "009_detect_communities.log"

# Analysis info
LOUVAIN_REPS = 100
N_PROCS = multiprocessing.cpu_count()
# How often to write a progress line to the log
LOG_EVERY = 20


def convert_dir_name_to_numeric(dir_name, type=None):
    """
    Convert the gamma/alpha dirs to the numeric number they represent.

    Parameters:
    -----------
    dir_name (str): directory name

    Return:
    ----------
    float
    """
    options = ["gamma", "alpha"]
    if type not in options:
        raise TypeError(f"`type` must be one of {options}")
    dir_tail = dir_name.replace(f"{type}_", "")
    dir_chunks = dir_tail.split("_")
    return float(".".join(dir_chunks))


def get_file_path_info(networks_dir, gamma_dirs, alpha_dirs):
    """
    Create a list of all full paths to all PDI-follower-only network files and their info.

    Parameters:
    -----------
    - networks_dir (str) : path to directory where the PDI-follower-only networks are saved
    - gamma_dirs (list[str]) : a list of subdirectories that exist within `networks_dir`
    - alpha_dirs (list[str]) : a list of subdirectories that exist within each `gamma_dirs`

    Returns:
    ----------
    - file_paths (list[dict]) : a list of dictionary objects that contain the file path for
        each network version along with the gamma and alpha settings for their generation. Ex:
        {
            "network_type" : "pdi_follower_only",
            "net_version" : "001",
            "gamma" : 0.5,
            "alpha" : 1.1,
            "file_path" : "path/to/file.gmlz"
        }
    """
    file_paths = []
    for gamma_dir in gamma_dirs:
        gamma_numeric = convert_dir_name_to_numeric(gamma_dir, "gamma")

        for alpha_dir in alpha_dirs:
            alpha_numeric = convert_dir_name_to_numeric(alpha_dir, "alpha")

            fps = glob.glob(
                os.path.join(
                    networks_dir, gamma_dir, alpha_dir, "network_version_*.gmlz"
                )
            )

            for fp in sorted(fps):
                # Extract the network version number. Ex name: network_version_001.gmlz
                basename = os.path.basename(fp)
                stripped_name = basename.replace("network_version_", "")
                net_version = stripped_name.replace(".gmlz", "")
                file_paths.append(
                    {
                        "network_type": "pdi_follower_only",
                        "net_version": net_version,
                        "gamma": gamma_numeric,
                        "alpha": alpha_numeric,
                        "file_path": fp,
                    }
                )

    return file_paths


def get_louvain_partition(g, resolution=1):
    """
    Get the Louvain partition for a given graph.

    Parameters:
    -----------
    - g (igraph.Graph) : an igraph graph object
    - resolution (float) : resolution parameter for the Louvain algorithm

    Returns:
    ----------
    - louvain_partition (igraph.clustering.VertexClustering) : a VertexClustering object
    """
    # If directed, throw error
    if g.is_directed():
        raise ValueError("Graph must be undirected!")

    # Find partitions:
    #   Smaller resolution values result in a smaller number of larger clusters,
    #   while higher values yield a large number of small clusters. The classical
    #   modularity measure assumes a resolution parameter of 1 so we use that.
    return g.community_multilevel(
        weights=g.es["weight"], resolution=resolution, return_levels=False
    )


def create_elm2clu_dict(g, louvain_partition):
    """
    Map each node "name" to its community membership.

    We use the node "name" rather than the igraph vertex index to ensure that we are
    comparing nodes correctly across clusterings.

    Parameters:
    -----------
    - g (igraph.Graph) : an igraph graph object
    - louvain_partition (igraph.clustering.VertexClustering) : a VertexClustering object

    Returns:
    ----------
    - element_2_cluster (dict) : maps node name (str) to a list holding its membership
    """
    return {
        node["name"]: [membership]
        for node, membership in zip(g.vs, louvain_partition.membership)
    }


def load_undirected(file_path):
    """
    Load a network and drop its directionality, preserving edge weights.

    Parameters:
    -----------
    - file_path (str) : path to a GraphMLz network file

    Returns:
    ----------
    - G (igraph.Graph) : the undirected, weighted graph
    """
    G = ig.Graph.Read_GraphMLz(file_path)
    # "each" preserves the edge weights while removing directionality
    G.to_undirected(mode="each")
    return G


def load_or_create_reference_partition(reference_file, naive_net_file):
    """
    Load the persisted naive reference partition, computing it if it does not exist yet.

    Persisting the reference matters for resumability. Louvain is stochastic, so recomputing
    the reference on a resumed run would compare the remaining networks against a different
    partition than the ones processed before the interruption.

    Parameters:
    -----------
    - reference_file (str) : path to the persisted reference partition parquet
    - naive_net_file (str) : path to the naive network

    Returns:
    ----------
    - naive_elm2clu (dict) : maps node name (str) to a list holding its membership
    - was_created (bool) : True when the reference was computed rather than loaded
    - modularity (float or None) : the reference partition's modularity, when just computed
    """
    if os.path.exists(reference_file):
        ref_df = pd.read_parquet(reference_file)
        naive_elm2clu = {
            user_id: [int(community)]
            for user_id, community in zip(ref_df.user_id, ref_df.community)
        }
        return naive_elm2clu, False, None

    naive_graph = load_undirected(naive_net_file)
    naive_partition = get_louvain_partition(naive_graph)
    naive_elm2clu = create_elm2clu_dict(naive_graph, naive_partition)

    pd.DataFrame(
        {
            "user_id": list(naive_elm2clu.keys()),
            "community": [v[0] for v in naive_elm2clu.values()],
        }
    ).to_parquet(reference_file, index=False)

    return naive_elm2clu, True, naive_partition.modularity


def output_fname_for(fp_info):
    """
    Build the per-network intermediate filename for one job.

    Parameters:
    -----------
    - fp_info (dict) : a job description with network_type/net_version/gamma/alpha

    Returns:
    ----------
    - fname (str) : the parquet filename for this network
    """
    if fp_info["network_type"] in ("naive", "tid"):
        return f"{fp_info['network_type']}.parquet"
    return (
        f"pdi_fo_v_{fp_info['net_version']}"
        f"_gamma_{fp_info['gamma']}_alpha_{fp_info['alpha']}.parquet"
    )


def compare_network_to_naive(fp_info, naive_elm2clu, louvain_reps, output_path):
    """
    Run Louvain repeatedly on one network, compare each partition to the naive reference,
    and write the results to a per-network parquet file.

    Parameters:
    -----------
    - fp_info (dict) : one element of `get_file_path_info()` output, or an equivalent dict
        describing the naive or TID network
    - naive_elm2clu (dict) : the naive reference partition as an element-to-cluster dict
    - louvain_reps (int) : how many times to run Louvain
    - output_path (str) : where to write this network's results

    Returns:
    ----------
    - output_path (str) : the path that was written, so the parent can log progress cheaply
    """
    naive_clustering = Clustering(elm2clu_dict=naive_elm2clu)
    G = load_undirected(fp_info["file_path"])

    meta = {
        "network_type": fp_info["network_type"],
        "net_version": fp_info["net_version"],
        "gamma": fp_info["gamma"],
        "alpha": fp_info["alpha"],
    }

    records = []
    for louvain_run in range(1, louvain_reps + 1):
        louvain_partition = get_louvain_partition(G)
        clustering = Clustering(elm2clu_dict=create_elm2clu_dict(G, louvain_partition))
        records.append(
            {
                "louvain_run": louvain_run,
                "modularity": louvain_partition.modularity,
                "jaccard_sim": sim.jaccard_index(clustering, naive_clustering),
                **meta,
            }
        )

    pd.DataFrame.from_records(records).to_parquet(output_path, index=False)
    return output_path


def format_duration(seconds):
    """
    Format a duration in seconds as `HHh MMm SSs`.

    Parameters:
    -----------
    - seconds (float) : the duration

    Returns:
    ----------
    - formatted (str) : the human-readable duration
    """
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}h {minutes:02d}m {secs:02d}s"


if __name__ == "__main__":
    os.makedirs(COMMUNITIES_DIR, exist_ok=True)
    os.makedirs(PER_NETWORK_DIR, exist_ok=True)

    logger = get_logger(LOG_DIR, LOG_FNAME, also_print=True)
    logger.info("=" * 60)
    logger.info("Begin 009_detect_communities.py")
    logger.info(f"Louvain repetitions per network: {LOUVAIN_REPS}")
    logger.info(f"Parallel workers: {N_PROCS}")

    naive_elm2clu, was_created, modularity = load_or_create_reference_partition(
        REFERENCE_FILE, NAIVE_NET_FILE
    )
    if was_created:
        logger.info(f"Computed the naive reference partition (modularity {modularity:.4f})")
        logger.info(f"Saved reference partition: {REFERENCE_FILE}")
    else:
        logger.info(f"Loaded the existing naive reference partition: {REFERENCE_FILE}")
    logger.info(f"Reference partition covers {len(naive_elm2clu):,} nodes")

    # Build the full job list: the naive network, the TID network, then every PDI-FO version
    all_jobs = [
        {
            "network_type": "naive",
            "net_version": None,
            "gamma": None,
            "alpha": None,
            "file_path": NAIVE_NET_FILE,
        },
        {
            "network_type": "tid",
            "net_version": None,
            "gamma": None,
            "alpha": None,
            "file_path": TID_NET_FILE,
        },
    ]
    all_jobs.extend(get_file_path_info(PDI_FO_NETWORKS_DIR, GAMMA_DIRS, ALPHA_DIRS))

    # Skip anything already finished so an interrupted run resumes rather than restarts
    todo = []
    for fp_info in all_jobs:
        output_path = os.path.join(PER_NETWORK_DIR, output_fname_for(fp_info))
        if os.path.exists(output_path):
            continue
        todo.append((fp_info, output_path))

    n_done_already = len(all_jobs) - len(todo)
    logger.info(f"Networks total: {len(all_jobs):,}")
    logger.info(f"Already complete: {n_done_already:,}")
    logger.info(f"Remaining: {len(todo):,}")

    if todo:
        start_time = time.time()
        results = Parallel(
            n_jobs=N_PROCS, backend="loky", return_as="generator_unordered"
        )(
            delayed(compare_network_to_naive)(
                fp_info, naive_elm2clu, LOUVAIN_REPS, output_path
            )
            for fp_info, output_path in todo
        )

        for n_complete, _ in enumerate(results, start=1):
            if n_complete % LOG_EVERY == 0 or n_complete == len(todo):
                elapsed = time.time() - start_time
                rate = elapsed / n_complete
                remaining = rate * (len(todo) - n_complete)
                pct = 100 * n_complete / len(todo)
                logger.info(
                    f"Progress: {n_complete:,}/{len(todo):,} ({pct:.1f}%) | "
                    f"elapsed {format_duration(elapsed)} | "
                    f"ETA {format_duration(remaining)}"
                )
        logger.info(f"All networks processed in {format_duration(time.time() - start_time)}")
    else:
        logger.info("Nothing to do. All per-network results already exist.")

    logger.info("Assembling the final output files...")
    per_network_files = sorted(glob.glob(os.path.join(PER_NETWORK_DIR, "*.parquet")))
    combined = pd.concat(
        [pd.read_parquet(f) for f in per_network_files], ignore_index=True
    )

    meta_cols = ["network_type", "net_version", "gamma", "alpha"]
    modularity_df = combined[["modularity"] + meta_cols]
    jaccard_df = combined[["jaccard_sim"] + meta_cols]

    modularity_path = os.path.join(COMMUNITIES_DIR, "modularities.parquet")
    jaccard_path = os.path.join(COMMUNITIES_DIR, "jaccard_similarities.parquet")
    modularity_df.to_parquet(modularity_path, index=False)
    jaccard_df.to_parquet(jaccard_path, index=False)

    logger.info(f"Saved ({len(modularity_df):,} rows): {modularity_path}")
    logger.info(f"Saved ({len(jaccard_df):,} rows): {jaccard_path}")

    medians = jaccard_df.groupby("network_type").jaccard_sim.median()
    for network_type, median in medians.items():
        logger.info(f"Median Jaccard vs. naive reference [{network_type}]: {median:.4f}")

    logger.info("--- Script complete ---")
