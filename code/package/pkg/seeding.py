"""
Purpose:
    Deterministic random seeds for the pipeline.

    The reconstruction kernel (`pkg.reconstruction`) draws parents with numpy's global
    random state. Every pipeline task seeds numpy with a value derived from stable task
    labels so that results are the same under joblib parallelism (each parallel task
    calls `seed_numpy` with its own labels).

Input:
    None. This module only defines functions.

Output:
    None.

Author: Matthew DeVerna
"""

import hashlib

import numpy as np


def seed_for(*parts):
    """
    Derive a deterministic 32-bit seed from stable task labels.

    E.g., seed_for("vosoughi", 0.25, 1.1, 42) always returns the same value, on any
    machine and any Python version.

    Parameters:
    -----------
    - parts : any number of values identifying the task (dataset name, gamma, alpha,
        version number, ...). They are converted with `str()`, so pass floats/ints
        directly rather than pre-formatted strings when possible.

    Returns:
    ----------
    - seed (int) : an integer in [0, 2**32)
    """
    label = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def seed_numpy(*parts):
    """
    Seed numpy's global random state from stable task labels (see `seed_for`).

    Call this at the start of every parallel task that draws random numbers.

    Parameters:
    -----------
    - parts : any number of values identifying the task

    Returns:
    ----------
    - seed (int) : the seed that was applied
    """
    seed = seed_for(*parts)
    np.random.seed(seed)
    return seed
