"""
Purpose:
    Reconstruct all cascades using PDI.

Note:
    - Cascades of length 2 are not reconstructed as they are not cascades. They have only
        one possible edge, so that single version is included in every version file.

Input:
    None. Paths are set and data is loaded in.

Output:
    - One parquet edge list per (gamma, alpha, version) under
        data/vosoughi/reconstructed_cascades/ (see pkg.cascade_io for the format), e.g.:
        ```
        gamma_0_25/
        |- alpha_1_1/
        |  |- v_001.parquet
        |  |- ...
        |  |- v_100.parquet
        ```
    - data/vosoughi/reconstructed_cascades/cascade_manifest.parquet: one row per cascade
        with its number of versions (1 or 100) and size (number of nodes).

Authors:
- Francesco Pierri
- Matthew DeVerna
"""

import argparse
import multiprocessing
import os
import warnings

import numpy as np
import pandas as pd

from joblib import Parallel, delayed

# Local project package
from pkg import reconstruction
from pkg.cascade_io import EdgeListWriter, write_manifest
from pkg.paths import VOSOUGHI_CLEANED_DIR, VOSOUGHI_RECON_DIR, version_path
from pkg.seeding import seed_numpy

N_SIMULATIONS = 100
N_PROCS = multiprocessing.cpu_count()

DATA_DIR = VOSOUGHI_CLEANED_DIR
OUT_DIR = VOSOUGHI_RECON_DIR

# Setting values for the power law
GAMMA_VALUES = [0.25, 0.5, 0.75]
ALPHA_VALUES = [1.1, 1.5, 2.0, 2.5, 3.0]
XMIN = 1

# Flush a row group to disk roughly every this many edges
EDGES_PER_ROW_GROUP = 250_000

# Lazily loaded copy of the cascade records inside each worker process
_RECORDS = None


def parse_args():
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser(description="Reconstruct all cascades using PDI.")
    parser.add_argument(
        "--type",
        required=True,
        choices=["midterm", "vosoughi"],
        help="Specify the type of cascade you are reconstructing: [midterm, vosoughi]",
    )
    args = parser.parse_args()
    return args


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
        - Format will be (source, target) or (parent_tid, retweeter_tid)
    """
    # The first edge (root -> first resharer) is fixed by temporal ordering, so no
    # inference is needed.
    edge_list = [(poten_edge_users[0], poten_edge_users[1])]

    # Iterate over all retweets (but the root and first RT) to infer the parent
    num_retweets = len(poten_edge_tstamps)
    for idx in range(2, num_retweets):
        # Get the timestamp and tweet ID for the retweeter
        retweeter_tstamp = poten_edge_tstamps[idx]
        retweeter_tid = poten_edge_users[idx]

        # Extract lists related to the potential parents
        potential_tstamps = np.array(poten_edge_tstamps[:idx])
        potential_parents = poten_edge_users[:idx]  # These are tweet IDs
        potential_parents_fcounts = poten_edge_fcounts[:idx]

        # Infer parent
        inferred_parent = reconstruction.get_who_rtd_whom(
            poten_edge_users=potential_parents,
            poten_edge_tstamps=potential_tstamps,
            poten_edge_fcounts=potential_parents_fcounts,
            curr_tstamp=retweeter_tstamp,
            gamma=gamma,
            alpha=alpha,  # can be determined by the fitting
            xmin=xmin,  # this should be 1, representing one second
        )

        # Should be (source, target)
        edge_list.append((inferred_parent, retweeter_tid))
    return edge_list


def load_cascade_records():
    """
    Load the cleaned Vosoughi data as one temporally ordered record per cascade.

    Returns:
    ----------
    - records (list[dict]) : one dict per cascade, sorted by cascade_id, with keys:
        - "cascade_id" (str) : the zero-filled cascade ID
        - "users" (list[str]) : temporally ordered tweet IDs, index 0 is the root
        - "tstamps" (list[int]) : matching Unix timestamps (seconds)
        - "fcounts" (numpy.ndarray) : matching follower counts
    """
    data = pd.read_parquet(
        os.path.join(DATA_DIR, "clean_raw_data_anon.parquet"),
        columns=["cascade_id", "tid", "tweet_date", "user_followers"],
    )

    records = []
    for cascade_id, frame in data.groupby("cascade_id", sort=True):
        frame = frame.sort_values("tweet_date", ascending=True)
        records.append(
            {
                "cascade_id": cascade_id.zfill(5),
                "users": list(frame["tid"]),
                "tstamps": [int(dt.timestamp()) for dt in frame["tweet_date"]],
                "fcounts": np.array(frame["user_followers"]),
            }
        )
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
    seed_numpy("vosoughi", gamma, alpha, version)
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

    args = parse_args()
    if args.type == "midterm":
        raise Exception("Not implemented! Handled in a separate script!")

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

            ## Using joblib (https://joblib.readthedocs.io/en/latest/) ----> much faster
            backend = "loky"
            completed = Parallel(n_jobs=N_PROCS, backend=backend, verbose=10)(
                delayed(reconstruct_one_version)(gamma, alpha, version)
                for version in missing
            )
            print(f"Wrote {len(completed)} version files.")

    print("#" * 50)
    print("Script complete!")
