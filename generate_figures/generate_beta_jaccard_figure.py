"""
Purpose:
    Generate the figure showing how well the Time-Inferred Diffusion (TID) heuristic
    recovers synthetic cascades whose true generative process is known, as a
    function of beta. beta controls how far the generative process departs from TID's own
    assumptions (latest-reshare parent, follower-only exposure).

    At beta = 0 the generative process is TID's assumption set and TID recovers the truth
    almost perfectly. As beta grows, the same reconstruction method degrades sharply.

Input:
    None. Data loaded with constants defined in the script.

Output:
    - Multiple versions of the figure (PNG, PDF, and SVG) in the OUTPUT_DIR directory.
        Filename form: `beta_model_tid_jaccard.{png,pdf,svg}`

Author: Matthew DeVerna
"""

import os

import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt

from pkg.figures import save_figure, seed_figure_randomness

from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Ensures the relative paths work when running the script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

seed_figure_randomness()

from pkg.paths import GM_TID_JACCARD_DIR

mpl.rcParams["font.size"] = 11

# Constants
JACCARD_DIR = str(GM_TID_JACCARD_DIR)
SUMMARY_FILE = os.path.join(JACCARD_DIR, "tid_jaccard_summary.parquet")
PER_CASCADE_FILE = os.path.join(JACCARD_DIR, "tid_jaccard_per_cascade.parquet")
OUTPUT_DIR = "figures"
OUTPUT_FNAME = "beta_model_tid_jaccard"
# Size bin edges for panel (b). Cascades range from 3 to a few hundred nodes.
SIZE_BINS = [3, 4, 6, 10, 20, 50, 1000]
SIZE_BIN_LABELS = ["3", "4-5", "6-9", "10-19", "20-49", "50+"]
LINE_COLOR = "0.45"  # neutral connector, so the viridis markers carry beta identity
GRID_KWARGS = dict(color="0.85", linewidth=0.6, zorder=0)


def bin_cascade_sizes(sizes):
    """
    Assign each cascade to a size bin.

    Parameters:
    -----------
    - sizes (pandas.Series) : cascade sizes (number of nodes)

    Returns:
    ----------
    - binned (pandas.Categorical) : the size bin label for each cascade
    """
    return pd.cut(
        sizes,
        bins=SIZE_BINS,
        labels=SIZE_BIN_LABELS,
        right=False,
        include_lowest=True,
    )


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading data...")
    summary_df = pd.read_parquet(SUMMARY_FILE).sort_values("beta")
    per_cascade_df = pd.read_parquet(PER_CASCADE_FILE)
    per_cascade_df["size_bin"] = bin_cascade_sizes(per_cascade_df["size"])
    betas = list(summary_df.beta)
    print(f"\t - Beta values: {betas}")
    print(f"\t - Cascade-replicate observations: {len(per_cascade_df):,}")

    # A sequential ramp keyed to beta ties the two panels together
    norm = Normalize(vmin=min(betas), vmax=max(betas))
    cmap = plt.cm.viridis
    beta_colors = {beta: cmap(norm(beta)) for beta in betas}

    fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(7.2, 3.2))

    ############################################
    ####### PANEL (a): Jaccard vs. beta #######
    ############################################
    ax1.set_axisbelow(True)
    ax1.yaxis.grid(True, **GRID_KWARGS)

    baseline = float(summary_df.jaccard_mean.iloc[0])
    ax1.axhline(
        baseline,
        color="0.55",
        linestyle="--",
        linewidth=1,
        zorder=1,
        label=rf"$\beta = 0$ reference ({baseline:.2f})",
    )
    ax1.fill_between(
        summary_df.beta,
        summary_df.jaccard_ci_low,
        summary_df.jaccard_ci_hi,
        color="0.5",
        alpha=0.3,
        linewidth=0,
        zorder=2,
    )
    ax1.plot(
        summary_df.beta,
        summary_df.jaccard_mean,
        color=LINE_COLOR,
        linewidth=1.5,
        zorder=3,
    )
    ax1.scatter(
        summary_df.beta,
        summary_df.jaccard_mean,
        c=[beta_colors[b] for b in summary_df.beta],
        s=60,
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )

    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel("Jaccard similarity\n(TID vs. ground truth)")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlim(-0.03, max(betas) + 0.03)
    ax1.legend(frameon=False, fontsize=9, loc="lower left")
    ax1.spines[["top", "right"]].set_visible(False)

    ############################################
    ####### PANEL (b): by cascade size #######
    ############################################
    ax2.set_axisbelow(True)
    ax2.yaxis.grid(True, **GRID_KWARGS)

    binned = (
        per_cascade_df.groupby(["beta", "size_bin"], observed=True)["jaccard"]
        .mean()
        .reset_index()
    )
    for beta in betas:
        frame = binned[binned.beta == beta]
        ax2.plot(
            frame.size_bin.astype(str),
            frame.jaccard,
            color=beta_colors[beta],
            marker="o",
            markersize=5,
            linewidth=1.8,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )

    ax2.set_xlabel("Cascade size (nodes)")
    ax2.tick_params(axis="x", labelrotation=45)
    for label in ax2.get_xticklabels():
        label.set_horizontalalignment("right")
    ax2.set_ylabel("Jaccard similarity")
    ax2.set_ylim(0, 1.05)
    ax2.spines[["top", "right"]].set_visible(False)

    # A colorbar carries beta identity for the eight lines in panel (b)
    scalar_map = ScalarMappable(norm=norm, cmap=cmap)
    scalar_map.set_array([])
    cbar = fig.colorbar(scalar_map, ax=ax2, pad=0.02)
    cbar.set_label(r"$\beta$")
    cbar.outline.set_visible(False)

    # Panel letters
    for ax, letter in zip((ax1, ax2), ("a", "b")):
        ax.text(
            -0.2,
            1.05,
            f"({letter})",
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            va="top",
            ha="left",
        )

    plt.tight_layout()

    print(f"Saving figures to {OUTPUT_DIR}/")
    for ext in ["png", "pdf", "svg"]:
        output_path = os.path.join(OUTPUT_DIR, f"{OUTPUT_FNAME}.{ext}")
        save_figure(plt.gcf(), output_path, dpi=800, bbox_inches="tight")
        print(f"\t - {output_path}")

    print("--- Script complete ---")
