"""
Purpose:
    Shared I/O for reconstructed cascades.

    Cascade edges are stored as ONE parquet edge list per (gamma, alpha, version) with
    columns `cascade_id`, `source`, `target`. Storing one GraphMLz file per cascade
    version would generate tens of millions of tiny files and can exhaust a filesystem's
    inodes (see the top-level README).
    Every version file contains every cascade: deterministic cascades (two nodes, one
    possible edge) are replicated into all version files, which matches how the
    per-version networks were always built.

    Alongside the version files, each dataset stores a `cascade_manifest.parquet` with
    columns `cascade_id`, `num_versions`, and `size` (number of nodes). The manifest is
    the authoritative record of which cascades are in the study.

Input:
    None. This module only defines functions.

Output:
    None.

Author: Matthew DeVerna
"""

import os

from collections import Counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MANIFEST_FNAME = "cascade_manifest.parquet"

EDGE_LIST_SCHEMA = pa.schema(
    [
        pa.field("cascade_id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("target", pa.string()),
    ]
)


def write_edge_list(records, path):
    """
    Write cascade edges to a parquet file.

    We store edge lists rather than one GraphMLz file per cascade version because the
    latter creates millions of files (see the inode warning in the top-level README).

    Parameters:
    -----------
    - records (list[tuple] or list[dict]) : (cascade_id, source, target) tuples, or dicts
        carrying at least those three keys
    - path (str) : output filepath. Parent directories are created if needed.

    Returns:
    ----------
    - None
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if records and isinstance(records[0], dict):
        df = pd.DataFrame.from_records(records)
    else:
        df = pd.DataFrame(records, columns=["cascade_id", "source", "target"])
    df.to_parquet(path, index=False)


def read_edge_list(path, cascade_ids=None):
    """
    Read a parquet edge list written by `write_edge_list`.

    Parameters:
    -----------
    - path (str) : path to the parquet file
    - cascade_ids (iterable[str] or None) : when given, only rows whose `cascade_id` is
        in this collection are read (pushed down to the parquet reader)

    Returns:
    ----------
    - df (pandas.DataFrame) : columns include "cascade_id", "source", and "target"
    """
    if cascade_ids is None:
        return pd.read_parquet(path)
    return pd.read_parquet(path, filters=[("cascade_id", "in", list(cascade_ids))])


def edge_sets_by_cascade(df):
    """
    Group an edge-list dataframe into one edge set per cascade.

    Parameters:
    -----------
    - df (pandas.DataFrame) : an edge list with "cascade_id", "source", and "target" columns

    Returns:
    ----------
    - edge_sets (dict) : maps cascade_id (str) to a set of (source, target) tuples
    """
    edge_sets = dict()
    for cascade_id, source, target in zip(df.cascade_id, df.source, df.target):
        edge_sets.setdefault(cascade_id, set()).add((source, target))
    return edge_sets


def build_weighted_network(edges_df, all_vertices):
    """
    Build a directed, weighted reshare network from an edge list.

    Follows the same procedure used for the naive and PDI networks (see
    `bluesky/code/data_analysis/002_generate_networks.py`): edges are deduplicated, and each
    edge's weight counts how many times that parent -> child pair appears across cascades.
    Vertices are seeded from `all_vertices` so every network has an identical node set,
    which is what makes cross-network comparisons valid.

    Parameters:
    -----------
    - edges_df (pandas.DataFrame) : edge list with "source" and "target" columns
    - all_vertices (list[str]) : every user ID that should appear in the network

    Returns:
    ----------
    - global_net (igraph.Graph) : directed, weighted reshare network
    """
    from igraph import Graph

    all_edges = list(zip(edges_df.source, edges_df.target))

    global_net = Graph(directed=True)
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


def write_manifest(records, recon_dir):
    """
    Write a dataset's cascade manifest.

    Parameters:
    -----------
    - records (list[dict] or pandas.DataFrame) : one entry per cascade with keys/columns
        "cascade_id" (str), "num_versions" (int), and "size" (int, number of nodes)
    - recon_dir (str or Path) : the dataset's reconstructed-cascades directory

    Returns:
    ----------
    - None
    """
    os.makedirs(recon_dir, exist_ok=True)
    df = pd.DataFrame(records)
    df = df[["cascade_id", "num_versions", "size"]].sort_values("cascade_id")
    df.to_parquet(os.path.join(recon_dir, MANIFEST_FNAME), index=False)


def load_manifest(recon_dir):
    """
    Load a dataset's cascade manifest.

    Parameters:
    -----------
    - recon_dir (str or Path) : the dataset's reconstructed-cascades directory

    Returns:
    ----------
    - manifest (pandas.DataFrame) : columns "cascade_id", "num_versions", "size"
    """
    return pd.read_parquet(os.path.join(recon_dir, MANIFEST_FNAME))


class EdgeListWriter:
    """
    Incrementally write one parquet edge list, one row group at a time.

    Used by the reconstruction scripts to stream a version file to disk without holding
    every cascade's edges in memory. Must be closed (or used as a context manager) for
    the file to be valid.
    """

    def __init__(self, path):
        """
        Parameters:
        -----------
        - path (str or Path) : output filepath. Parent directories are created if needed.
        """
        self.path = str(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._writer = pq.ParquetWriter(self.path, EDGE_LIST_SCHEMA)

    def write(self, records):
        """
        Append (cascade_id, source, target) tuples as one row group.

        Parameters:
        -----------
        - records (list[tuple]) : (cascade_id, source, target) tuples

        Returns:
        ----------
        - None
        """
        if not records:
            return
        cascade_ids, sources, targets = zip(*records)
        table = pa.table(
            {
                "cascade_id": list(cascade_ids),
                "source": list(sources),
                "target": list(targets),
            },
            schema=EDGE_LIST_SCHEMA,
        )
        self._writer.write_table(table)

    def close(self):
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def iter_cascade_version_edge_sets(
    recon_dir, gamma, alpha, cascade_ids, num_versions, batch_size=1000
):
    """
    Iterate over cascades, yielding each cascade's edge set for every version.

    Cascades are processed in batches: for each batch, every version file is read once
    with a `cascade_id` filter (pushed down to the parquet reader), so memory stays
    bounded even when the full cross-version edge-set universe would not fit in RAM.

    Parameters:
    -----------
    - recon_dir (str or Path) : the dataset's reconstructed-cascades directory
    - gamma (float) : the gamma parameter value
    - alpha (float) : the alpha parameter value
    - cascade_ids (list[str]) : the cascades to yield (e.g., from the manifest)
    - num_versions (int) : how many version files to read (e.g., 100)
    - batch_size (int) : how many cascades to process per read pass

    Yields:
    ----------
    - (cascade_id, version_edge_sets) : the cascade ID (str) and a list of
        `num_versions` sets of (source, target) tuples, in version order
    """
    from pkg.paths import version_path

    cascade_ids = list(cascade_ids)
    for start in range(0, len(cascade_ids), batch_size):
        batch = cascade_ids[start : start + batch_size]
        # edge_sets[cascade_id][version_idx] -> set of (source, target)
        batch_sets = {cid: [set() for _ in range(num_versions)] for cid in batch}
        for v_idx in range(num_versions):
            path = version_path(recon_dir, gamma, alpha, v_idx + 1)
            df = read_edge_list(path, cascade_ids=batch)
            for cid, source, target in zip(df.cascade_id, df.source, df.target):
                batch_sets[cid][v_idx].add((source, target))
        for cid in batch:
            yield cid, batch_sets[cid]
