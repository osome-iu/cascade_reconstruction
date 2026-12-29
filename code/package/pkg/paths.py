"""
Purpose:
    Central path constants for the cascade reconstruction project.

    Every pipeline script anchors its input/output paths here instead of hardcoding
    absolute paths or fragile relative paths. All public project data lives under
    `DATA_ROOT` (the repository's `data/` symlink; see the top-level README for how to
    set it up). Raw, non-public data (e.g., the raw Twitter stream) is NOT referenced
    here — scripts that need it document their own absolute paths.

Input:
    None. This module only defines constants and small path helpers.

Output:
    None.

Author: Matthew DeVerna
"""


from pathlib import Path


def find_repo_root(start=None):
    """
    Locate the repository root by walking up from `start` (default: this file) until a
    directory containing `pyproject.toml` is found.

    Requires the environment to be created with `uv sync`, as described in the top-level
    README, so that this file lives inside the repository.

    Parameters:
    -----------
    - start (str or Path) : where to begin the search. Defaults to this file's location.

    Returns:
    ----------
    - repo_root (Path) : absolute path to the repository root
    """
    path = Path(start or __file__).resolve()
    for parent in [path] + list(path.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError(
        "Could not locate the repository root (no `pyproject.toml` found above "
        f"{path}). Create the environment with `uv sync` as described in the "
        "top-level README."
    )


REPO_ROOT = find_repo_root()

# All public project data. This is a symlink in the repository root pointing at the
# extracted Zenodo data directory (see the top-level README).
DATA_ROOT = REPO_ROOT / "data"

# The data that is not shared. Like `data`, a directory or symlink in the repository
# root; it only exists on the authors' machine.
NON_PUBLIC_DATA_ROOT = REPO_ROOT / "non_public"

# ------------------------------------------------------------------
# Dataset roots
# ------------------------------------------------------------------
VOSOUGHI_DIR = DATA_ROOT / "vosoughi"
MIDTERM_DIR = DATA_ROOT / "midterm"
BLUESKY_DIR = DATA_ROOT / "bluesky"
GENERATIVE_MODEL_DIR = DATA_ROOT / "generative_model"
OPEN_ALEX_DIR = DATA_ROOT / "open_alex"

# ------------------------------------------------------------------
# Vosoughi pipeline input and aggregate outputs
# ------------------------------------------------------------------
VOSOUGHI_CLEANED_DIR = VOSOUGHI_DIR / "cleaned_data"
VOSOUGHI_METRICS_DIR = VOSOUGHI_DIR / "cascade_metrics"
VOSOUGHI_SIMILARITY_DIR = VOSOUGHI_DIR / "cascade_similarity_metrics"

# ------------------------------------------------------------------
# Midterm pipeline input (the list of sampled cascade IDs)
# ------------------------------------------------------------------
MIDTERM_INTERMEDIATE_DIR = MIDTERM_DIR / "intermediate_files"

# ------------------------------------------------------------------
# Reconstructed cascades (parquet edge lists + manifest; see pkg.cascade_io)
# ------------------------------------------------------------------
VOSOUGHI_RECON_DIR = VOSOUGHI_DIR / "reconstructed_cascades"
VOSOUGHI_TID_DIR = VOSOUGHI_DIR / "tid_reconstructions"
MIDTERM_RECON_DIR = MIDTERM_DIR / "reconstructed_cascades"
BLUESKY_RECON_DIR = BLUESKY_DIR / "reconstructed_cascades"

# ------------------------------------------------------------------
# Aggregated networks and their statistics
# ------------------------------------------------------------------
MIDTERM_NETWORKS_DIR = MIDTERM_DIR / "networks"
MIDTERM_NETWORKS_STATS_DIR = MIDTERM_DIR / "networks_stats"
BLUESKY_NETWORKS_DIR = BLUESKY_DIR / "networks"
BLUESKY_NETWORKS_STATS_DIR = BLUESKY_DIR / "networks_stats"

# ------------------------------------------------------------------
# Bluesky pipeline inputs (collected data, shared with free-text columns removed)
# ------------------------------------------------------------------
BLUESKY_SAMPLED_CASCADES_DIR = BLUESKY_DIR / "sampled_cascades"
BLUESKY_AUTHORS_DIR = BLUESKY_DIR / "author_profiles"
FOLLOW_ACTIONS_CSV = BLUESKY_DIR / "follower_network" / "follow_actions_all.csv"

# ------------------------------------------------------------------
# Bluesky follower-only analyses
# ------------------------------------------------------------------
FOLLOWER_ONLY_DIR = BLUESKY_DIR / "follower_only"
FO_TID_CASCADES_DIR = FOLLOWER_ONLY_DIR / "tid_cascades"
FO_RECON_DIR = FOLLOWER_ONLY_DIR / "reconstructed_cascades"
FO_NETWORKS_DIR = FOLLOWER_ONLY_DIR / "networks"
FO_NETWORKS_STATS_DIR = FOLLOWER_ONLY_DIR / "networks_stats"

# ------------------------------------------------------------------
# Generative (beta) model analyses
# ------------------------------------------------------------------
GM_SYNTHETIC_CASCADES_DIR = GENERATIVE_MODEL_DIR / "synthetic_cascades"
GM_TID_RECONSTRUCTIONS_DIR = GENERATIVE_MODEL_DIR / "tid_reconstructions"
GM_TID_JACCARD_DIR = GENERATIVE_MODEL_DIR / "tid_jaccard"


def param_dir_name(param, value):
    """
    Build a parameter directory name in the project's convention.

    E.g., ("gamma", 0.25) -> "gamma_0_25"

    Parameters:
    -----------
    - param (str) : the parameter name, e.g. "gamma" or "alpha"
    - value (float) : the parameter value

    Returns:
    ----------
    - dir_name (str) : the directory name
    """
    return f"{param}_{value}".replace(".", "_")


def version_fname(version):
    """
    Build a version filename in the project's convention.

    E.g., 7 -> "v_007.parquet"

    Parameters:
    -----------
    - version (int) : the cascade version number (1-indexed)

    Returns:
    ----------
    - fname (str) : the version filename
    """
    return f"v_{str(version).zfill(3)}.parquet"


def version_path(recon_dir, gamma, alpha, version):
    """
    Build the full path of one reconstructed-cascades version file.

    E.g., (BLUESKY_RECON_DIR, 0.25, 1.1, 7)
        -> DATA_ROOT/bluesky/reconstructed_cascades/gamma_0_25/alpha_1_1/v_007.parquet

    Parameters:
    -----------
    - recon_dir (str or Path) : a dataset's reconstructed-cascades directory
    - gamma (float) : the gamma parameter value
    - alpha (float) : the alpha parameter value
    - version (int) : the cascade version number (1-indexed)

    Returns:
    ----------
    - path (Path) : the version file's full path
    """
    return (
        Path(recon_dir)
        / param_dir_name("gamma", gamma)
        / param_dir_name("alpha", alpha)
        / version_fname(version)
    )
