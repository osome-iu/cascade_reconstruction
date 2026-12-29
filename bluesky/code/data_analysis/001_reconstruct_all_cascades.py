"""
Purpose:
    Reconstruct all bluesky cascades using PDI.

Note:
    - Cascades of length 2 are not reconstructed as they are not cascades. They have only
        one possible edge, so that single version is included in every version file.
    - Cascades whose original post does not come first (after sorting by time) are
        skipped and excluded from the manifest. This happens for 19 cascades.

Input:
    None. Paths are set and data is loaded in.

Output:
    - One parquet edge list per (gamma, alpha, version) under
        data/bluesky/reconstructed_cascades/ (see pkg.cascade_io for the format), e.g.:
        ```
        gamma_0_25/
        |- alpha_1_1/
        |  |- v_001.parquet
        |  |- ...
        |  |- v_100.parquet
        ```
    - data/bluesky/reconstructed_cascades/cascade_manifest.parquet: one row per cascade
        with its number of versions (1 or 100) and size (number of nodes). Cascade IDs
        are shortened URIs (see pkg.bluesky_utils.clean_uri_for_fname).
    - We also save a new line delimited .txt file where each line represents one of the
        URIs that we use (data/bluesky/sampled_cascades/final_uris_list.txt).

Authors:
- Francesco Pierri
- Matthew DeVerna
"""

import multiprocessing
import os
import warnings

import numpy as np
import pandas as pd

from joblib import Parallel, delayed

# Local project package
from pkg import reconstruction
from pkg.bluesky_utils import clean_uri_for_fname, load_authors_data
from pkg.cascade_io import EdgeListWriter, write_manifest
from pkg.paths import (
    BLUESKY_RECON_DIR,
    BLUESKY_SAMPLED_CASCADES_DIR,
    version_path,
)
from pkg.seeding import seed_numpy


N_SIMULATIONS = 100
N_PROCS = multiprocessing.cpu_count()

DATA_DIR = BLUESKY_SAMPLED_CASCADES_DIR
OUT_DIR = BLUESKY_RECON_DIR

# Setting values for the power law
GAMMA_VALUES = [0.25, 0.5, 0.75]
ALPHA_VALUES = [1.1, 1.5, 2.0, 2.5, 3.0]
XMIN = 1

# Flush a row group to disk roughly every this many edges
EDGES_PER_ROW_GROUP = 250_000

# Lazily loaded copy of the cascade records inside each worker process
_RECORDS = None


def entire_cascade_reconstruction(
    poten_edge_users, poten_edge_tstamps, poten_edge_fcounts, gamma, alpha, xmin
):
    """
    Function to reconstruct a single cascade using pkg library.

    Parameters:
    ----------
    - Same as reconstruction.get_who_rtd_whom() from local package.

    Returns:
    ----------
    - edge_list (list) : list of tuples representing a directed graph's edges
        - Format will be (source, target) or (parent_id, reposter_id)
    """
    # The first edge (root -> first resharer) is fixed by temporal ordering, so no
    # inference is needed.
    edge_list = [(poten_edge_users[0], poten_edge_users[1])]

    # Iterate over all reposts (but the root and first RT) to infer the parent
    num_reposts = len(poten_edge_tstamps)
    for idx in range(2, num_reposts):
        # Get the timestamp and post ID for the reposter
        reposter_tstamp = poten_edge_tstamps[idx]
        reposter_id = poten_edge_users[idx]

        # Extract lists related to the potential parents
        potential_tstamps = np.array(poten_edge_tstamps[:idx])
        potential_parents = poten_edge_users[:idx]  # These are post IDs
        potential_parents_fcounts = poten_edge_fcounts[:idx]

        # Infer parent
        inferred_parent = reconstruction.get_who_rtd_whom(
            poten_edge_users=potential_parents,
            poten_edge_tstamps=potential_tstamps,
            poten_edge_fcounts=potential_parents_fcounts,
            curr_tstamp=reposter_tstamp,
            gamma=gamma,
            alpha=alpha,  # can be determined by the fitting
            xmin=xmin,  # this should be 1, representing one second
        )

        # Should be (source, target)
        edge_list.append((inferred_parent, reposter_id))
    return edge_list


def load_cascade_records():
    """
    Load the sampled Bluesky cascade data as one temporally ordered record per cascade.

    Cascades with any missing author profile are dropped (n = 271) and cascades whose original post does not come
    first after sorting by time are skipped (n = 19).

    Returns:
    ----------
    - records (list[dict]) : one dict per cascade, sorted by cascade_id, with keys:
        - "cascade_id" (str) : the shortened cascade URI
        - "uri" (str) : the full cascade URI
        - "users" (list[str]) : temporally ordered author DIDs, index 0 is the root
        - "tstamps" (list[int]) : matching Unix timestamps (seconds)
        - "fcounts" (numpy.ndarray) : matching follower counts
    """
    data = pd.read_parquet(os.path.join(DATA_DIR, "sampled_cascades.parquet"))
    authors_df = load_authors_data()

    # Converting clean_dt to datetime (and sorting by uri just for sake of aesthetics)
    data["clean_dt"] = data.clean_dt.dt.to_pydatetime()
    data.sort_values("uri", ascending=True, inplace=True)

    # Drop cascades where we don't have author data for all authors.
    merge_df = pd.merge(
        data,
        authors_df[["did", "followers_count"]],
        left_on="author",
        right_on="did",
        how="inner",  # excludes rows where authors are missing
    )
    # Differences in these counts reflect cascades with at least one author missing from
    # the profile table
    cascade_df_counts = data.subject_uri.value_counts()
    merged_df_counts = merge_df.subject_uri.value_counts()
    difference = cascade_df_counts - merged_df_counts

    # Find those cascades and drop them (n = 271)
    cas_w_missing_authors = difference[difference != 0].index
    rows_w_missing_authors = data.subject_uri.isin(
        cas_w_missing_authors
    ) | data.uri.isin(cas_w_missing_authors)
    data = data[~rows_w_missing_authors].reset_index(drop=True)

    # Merge again to add follower count column
    data = pd.merge(
        data,
        authors_df[["did", "followers_count"]],
        left_on="author",
        right_on="did",
        how="inner",
    )

    # All other posts have type == "repost"
    all_cascades = list(data[data.type == "post"]["uri"].unique())

    records = []
    num_root_skips = 0
    for uri in all_cascades:
        # Select a single cascades data (root rows first so time ties resolve to the root)
        cascade_frame = pd.concat(
            [data[data["uri"] == uri], data[data["subject_uri"] == uri]]
        )
        cascade_frame = cascade_frame.sort_values(
            "clean_dt", ascending=True, kind="stable"
        ).reset_index(drop=True)

        # This happens for 19 cascades.
        if cascade_frame.iloc[0]["type"] != "post":
            num_root_skips += 1
            continue

        records.append(
            {
                "cascade_id": clean_uri_for_fname(uri),
                "uri": uri,
                "users": list(cascade_frame["author"]),
                "tstamps": [int(dt.timestamp()) for dt in cascade_frame.clean_dt],
                "fcounts": np.array(cascade_frame["followers_count"]),
            }
        )
    print(f"Skipped {num_root_skips} cascades: original post comes after a repost.")

    records.sort(key=lambda rec: rec["cascade_id"])
    return records


def get_records():
    """
    Return the cascade records, loading them once per worker process.

    Returns:
    ----------
    - records (list[dict]) : see `load_cascade_records`
    """
    global _RECORDS
    if _RECORDS is None:
        _RECORDS = load_cascade_records()
    return _RECORDS


def reconstruct_one_version(gamma, alpha, version):
    """
    Reconstruct every cascade once and write one version file.

    The file is written to a temporary name and renamed on completion, so an interrupted
    run can be resumed safely by re-running the script.

    Parameters:
    -----------
    - gamma (float) : the gamma parameter value
    - alpha (float) : the alpha parameter value
    - version (int) : the cascade version number (1-indexed)

    Returns:
    ----------
    - out_path (str) : the version file that was written
    """
    seed_numpy("bluesky", gamma, alpha, version)
    records = get_records()

    out_path = str(version_path(OUT_DIR, gamma, alpha, version))
    tmp_path = out_path + ".tmp"
    buffer = []
    with EdgeListWriter(tmp_path) as writer:
        for rec in records:
            if len(rec["users"]) == 2:
                # One possible edge; no reconstruction needed
                edge_list = [(rec["users"][0], rec["users"][1])]
            else:
                edge_list = entire_cascade_reconstruction(
                    rec["users"],
                    rec["tstamps"],
                    rec["fcounts"],
                    gamma,
                    alpha,
                    XMIN,
                )
            buffer.extend(
                (rec["cascade_id"], source, target) for source, target in edge_list
            )
            if len(buffer) >= EDGES_PER_ROW_GROUP:
                writer.write(buffer)
                buffer = []
        writer.write(buffer)
    os.replace(tmp_path, out_path)
    return out_path


if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    # Write the cascade manifest (the authoritative record of the study's cascade set)
    records = load_cascade_records()
    write_manifest(
        [
            {
                "cascade_id": rec["cascade_id"],
                "num_versions": 1 if len(rec["users"]) == 2 else N_SIMULATIONS,
                "size": len(rec["users"]),
            }
            for rec in records
        ],
        OUT_DIR,
    )
    print(f"Manifest written for {len(records):,} cascades.")

    # Save the URIs that we use, one per line
    output_uri_filepath = os.path.join(DATA_DIR, "final_uris_list.txt")
    with open(output_uri_filepath, "w") as file:
        for uri in sorted(rec["uri"] for rec in records):
            file.write(uri + "\n")

    del records  # Workers load their own copy

    for gamma in GAMMA_VALUES:
        print("#" * 50)
        print(f"gamma = {gamma}".upper())
        print("#" * 50)

        for alpha in ALPHA_VALUES:
            print("#" * 50)
            print(f"alpha = {alpha}".upper())
            print("#" * 50)

            # Skip completed version files
            missing = [
                version
                for version in range(1, N_SIMULATIONS + 1)
                if not os.path.exists(version_path(OUT_DIR, gamma, alpha, version))
            ]
            if not missing:
                print("All version files generated. Skipping...")
                continue
            print(f"Generating {len(missing)} of {N_SIMULATIONS} version files...")

            # Parallelize with joblib (https://joblib.readthedocs.io/en/latest/)
            backend = "loky"
            completed = Parallel(n_jobs=N_PROCS, backend=backend, verbose=10)(
                delayed(reconstruct_one_version)(gamma, alpha, version)
                for version in missing
            )
            print(f"Wrote {len(completed)} version files.")

    print("#" * 50)
    print("Script complete!")
