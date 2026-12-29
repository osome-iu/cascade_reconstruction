"""
Purpose:
    Helpers that make the figure scripts exactly reproducible.

    Two things otherwise change a figure from one run to the next even though the
    underlying data is identical:
        1. Random draws made while plotting: seaborn's strip-plot jitter (which uses
            numpy's global random state) and bootstrapped confidence intervals (which
            use their own generator unless given a seed).
        2. File metadata: matplotlib writes the creation time into PDF and SVG files
            and salts SVG element IDs with a random value.

    `seed_figure_randomness` addresses the first for anything that draws from numpy's
    global random state; plotting calls that bootstrap should additionally be passed
    `seed=FIGURE_SEED`. `save_figure` addresses the second.

Input:
    None. This module only defines constants and functions.

Output:
    None.

Author: Matthew DeVerna
"""

import os

import matplotlib as mpl
import numpy as np

# Seed used for all random draws made while plotting
FIGURE_SEED = 42

# Fixed salt for the element IDs matplotlib generates inside SVG files
SVG_HASHSALT = "cascade_reconstruction"

# Metadata overrides, by file extension, that remove the creation timestamp
_TIMESTAMP_FREE_METADATA = {
    "pdf": {"CreationDate": None},
    "svg": {"Date": None},
}


def seed_figure_randomness():
    """
    Seed numpy's global random state and fix matplotlib's SVG ID salt.

    Call this once near the top of a figure script, before any plotting.

    Returns:
    ----------
    - seed (int) : the seed that was applied (FIGURE_SEED)
    """
    np.random.seed(FIGURE_SEED)
    mpl.rcParams["svg.hashsalt"] = SVG_HASHSALT
    return FIGURE_SEED


def save_figure(fig, path, **kwargs):
    """
    Save a figure without a creation timestamp, so the file is byte-reproducible.

    Parameters:
    -----------
    - fig (matplotlib.figure.Figure) : the figure to save
    - path (str or Path) : output filepath; the extension selects the format
    - kwargs : passed through to `fig.savefig` (e.g., dpi, bbox_inches)

    Returns:
    ----------
    - None
    """
    extension = os.path.splitext(str(path))[1].lstrip(".").lower()
    metadata = _TIMESTAMP_FREE_METADATA.get(extension)
    if metadata is not None:
        kwargs.setdefault("metadata", metadata)
    fig.savefig(path, **kwargs)
