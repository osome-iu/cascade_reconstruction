"""
Purpose:
    Shared helpers for the Bluesky analyses: URI conversions, input loaders, and the
    follower-graph parent-inference helpers used by the follower-only analyses.

Input:
    None. This module only defines functions.

Output:
    None.

Author: Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd

from pkg.cascade_io import load_manifest
from pkg.paths import (
    BLUESKY_AUTHORS_DIR,
    BLUESKY_RECON_DIR,
    BLUESKY_SAMPLED_CASCADES_DIR,
    FOLLOW_ACTIONS_CSV,
)


def clean_uri_for_fname(uri):
    """
    Remove the repetative text from a uri for a simpler file name.

    Converts
        - 'at://did:plc:223yxsx3ifr4vghg36hi3w4a/app.bsky.feed.post/3kmrdg2pfom2f'
    to
        - '223yxsx3ifr4vghg36hi3w4a-3kmrdg2pfom2f'

    Parameters:
    -----------
    - uri (str) : a full Bluesky post URI

    Returns:
    ----------
    - clean_uri (str) : the shortened, filename-safe version of `uri`
    """
    return uri.replace("at://did:plc:", "").replace("/app.bsky.feed.post/", "-")


def create_full_uri(uri):
    """
    Convert uri format from cascade IDs to the original uri format in the data.

    Converts
        - '223yxsx3ifr4vghg36hi3w4a-3kmrdg2pfom2f'
    to
        - 'at://did:plc:223yxsx3ifr4vghg36hi3w4a/app.bsky.feed.post/3kmrdg2pfom2f'

    Parameters:
    -----------
    - uri (str) : a shortened URI used as a cascade ID

    Returns:
    ----------
    - full_uri (str) : the original Bluesky post URI
    """
    front, back = uri.split("-")
    return f"at://did:plc:{front}/app.bsky.feed.post/{back}"


def load_follower_maps(csv_path=FOLLOW_ACTIONS_CSV):
    """
    Load the Bluesky follower graph as two adjacency dictionaries.

    In `follow_actions_all.csv`, `user_init_follow` is the account that initiated the
    follow and `user_being_followed` is the account that was followed. The `createdAt`
    column is ignored (see module docstring).

    Parameters:
    -----------
    - csv_path (str) : path to the follow-action edge list

    Returns:
    ----------
    - followees (dict) : maps a user DID (str) to the set of DIDs (set[str]) that user follows
    - followers (dict) : maps a user DID (str) to the set of DIDs (set[str]) that follow that user
    """
    edges = pd.read_csv(csv_path, usecols=["user_init_follow", "user_being_followed"])
    edges = edges.drop_duplicates()

    followees = dict()
    followers = dict()
    for source, target in zip(edges.user_init_follow, edges.user_being_followed):
        followees.setdefault(source, set()).add(target)
        followers.setdefault(target, set()).add(source)

    return followees, followers


def load_authors_data():
    """
    Return a dataframe of authors meta data.

    Returns:
    ----------
    - authors (pandas.DataFrame) : all author profile records
    """
    author_files = [
        os.path.join(BLUESKY_AUTHORS_DIR, f) for f in os.listdir(BLUESKY_AUTHORS_DIR)
    ]
    authors = []
    for f in author_files:
        authors.append(pd.read_parquet(f))
    return pd.concat(authors).reset_index(drop=True)


def load_study_uris():
    """
    Return the full URIs of exactly the cascades that are in the study.

    The cascade list comes from the Bluesky cascade manifest written by
    `bluesky/code/data_analysis/001_reconstruct_all_cascades.py`, which is the
    authoritative record of the study's cascade set.

    Returns:
    ----------
    - uris (list[str]) : full Bluesky post URIs, sorted
    """
    manifest = load_manifest(BLUESKY_RECON_DIR)
    return sorted(create_full_uri(cid) for cid in manifest.cascade_id)


def load_bluesky_cascades():
    """
    Load the sampled Bluesky cascade data, restricted to exactly the set of cascades in
    the study (per the cascade manifest), with follower counts merged in.

    This guarantees that any network built from the returned frame has the same node set
    as the naive network.

    Returns:
    ----------
    - data (pandas.DataFrame) : one row per post/repost, with columns:
        - "cascade_id" (str) : the URI of the original post that defines the cascade
        - "type" (str) : "post" for the root, "repost" otherwise
        - "uri" (str) : the URI of this post
        - "author" (str) : the DID of the account that made this post
        - "subject_uri" (str) : the URI of the reposted root (None for the root)
        - "clean_dt" (datetime) : the post timestamp
        - "followers_count" (int) : follower count of `author`, from their collected profile
    """
    data = pd.read_parquet(
        os.path.join(BLUESKY_SAMPLED_CASCADES_DIR, "sampled_cascades.parquet")
    )
    authors_df = load_authors_data()

    uris_set = set(load_study_uris())

    is_root = data.uri.isin(uris_set) & (data.type == "post")
    is_repost = data.subject_uri.isin(uris_set)
    data = data[is_root | is_repost].copy()

    # A single column identifying which cascade each row belongs to
    data["cascade_id"] = np.where(data.type == "post", data.uri, data.subject_uri)

    # Merge follower counts (used by PDI's followers assumption)
    data = pd.merge(
        data,
        authors_df[["did", "followers_count"]].drop_duplicates(subset="did"),
        left_on="author",
        right_on="did",
        how="inner",
    )

    keep_cols = [
        "cascade_id",
        "type",
        "uri",
        "author",
        "subject_uri",
        "clean_dt",
        "followers_count",
    ]
    data = data[keep_cols].sort_values(["cascade_id", "clean_dt"]).reset_index(drop=True)

    n_found = data.cascade_id.nunique()
    n_expected = len(uris_set)
    if n_found != n_expected:
        raise ValueError(
            f"Expected {n_expected} cascades but found {n_found} after merging author data."
        )

    return data


def build_cascade_records(data):
    """
    Convert the long-format cascade frame into one temporally ordered record per cascade.

    Parameters:
    -----------
    - data (pandas.DataFrame) : output of `load_bluesky_cascades()`

    Returns:
    ----------
    - records (list[dict]) : one dict per cascade, sorted by cascade_id, with keys:
        - "cascade_id" (str) : the URI of the original post
        - "users" (list[str]) : temporally ordered author DIDs, index 0 is the root
        - "tstamps" (list[int]) : matching Unix timestamps (seconds)
        - "fcounts" (numpy.ndarray) : matching follower counts
    """
    records = []
    for cascade_id, frame in data.groupby("cascade_id", sort=True):
        frame = frame.sort_values("clean_dt", ascending=True)
        if frame.iloc[0]["type"] != "post":
            raise ValueError(f"Cascade {cascade_id} does not start with the root post.")
        records.append(
            {
                "cascade_id": cascade_id,
                "users": list(frame["author"]),
                "tstamps": [int(dt.timestamp()) for dt in frame["clean_dt"]],
                "fcounts": np.array(frame["followers_count"], dtype=float),
            }
        )
    return records


def tid_parent(resharer, prior_users, followees, root):
    """
    Infer the parent of `resharer` using the Time-Inferred Diffusion (TID) heuristic.

    TID assumes a user can only reshare content from an account they follow, and that they
    reshared it from the most recent such account in the cascade. When the resharer follows
    nobody who is already in the cascade, we fall back to the root (i.e., we assume they saw
    the original post).

    Parameters:
    -----------
    - resharer (str) : DID of the user whose parent we are inferring
    - prior_users (list[str]) : temporally ordered DIDs of everyone already in the cascade
    - followees (dict) : maps a DID to the set of DIDs that user follows
    - root (str) : DID of the cascade originator, used as the fallback parent

    Returns:
    ----------
    - parent (str) : the inferred parent DID
    - used_fallback (bool) : True when the resharer followed nobody in `prior_users`
    """
    resharer_followees = followees.get(resharer)
    if resharer_followees:
        # Walk backward so that the latest matching user wins (ties resolve to the later position)
        for idx in range(len(prior_users) - 1, -1, -1):
            candidate = prior_users[idx]
            if candidate in resharer_followees:
                return candidate, False
    return root, True


def followed_candidate_indices(resharer, prior_users, followees):
    """
    Identify which positions in `prior_users` the resharer follows.

    Used by the PDI-follower-only reconstruction to restrict the candidate parent set
    before applying the standard PDI probabilities.

    Parameters:
    -----------
    - resharer (str) : DID of the user whose parent we are inferring
    - prior_users (list[str]) : temporally ordered DIDs of everyone already in the cascade
    - followees (dict) : maps a DID to the set of DIDs that user follows

    Returns:
    ----------
    - indices (list[int]) : positions in `prior_users` that `resharer` follows. Empty when
        the resharer follows nobody already in the cascade.
    """
    resharer_followees = followees.get(resharer)
    if not resharer_followees:
        return []
    return [
        idx for idx, user in enumerate(prior_users) if user in resharer_followees
    ]
