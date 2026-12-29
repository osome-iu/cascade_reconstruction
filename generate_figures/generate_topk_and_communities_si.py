"""
Purpose:
    Supplementary Information analogue of the bottom two rows of Figure 4, for the Bluesky
    follower-graph reconstructions.

    (a) Jaccard similarity between the top k% of influential nodes (by node strength) in the
        naive network and in the follower-restricted reconstructions.
    (b) Raincloud distributions of the Jaccard similarity between community partitions:
        the naive network against itself across 100 Louvain runs (the algorithmic baseline),
        against the TID network, and against each PDI-follower-only network version.

Input:
    None. Data loaded with constants defined in the script.

Output:
    - Multiple versions of the figure (PNG, PDF, and SVG) in the OUTPUT_DIR directory.
        Filename form: `topk_and_communities_follower_only.{png,pdf,svg}`

Author: Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd
import seaborn as sns

import matplotlib as mpl
import matplotlib.pyplot as plt

from pkg.figures import save_figure, seed_figure_randomness

from matplotlib.patches import Patch

# Ensures the relative paths work when running the script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

seed_figure_randomness()

from pkg.paths import FO_NETWORKS_STATS_DIR

mpl.rcParams["font.size"] = 9

# Constants
STATS_DIR = str(FO_NETWORKS_STATS_DIR)
JACCARD_FILE = os.path.join(STATS_DIR, "jaccard_coefficients_vs_naive.parquet")
COMMUNITY_FILE = os.path.join(STATS_DIR, "communities", "jaccard_similarities.parquet")
OUTPUT_DIR = "figures"
OUTPUT_FNAME = "topk_and_communities_follower_only"

# The parameter setting highlighted in the main text
PLOT_GAMMA = 0.25
PLOT_ALPHA = 3.0

# Colors chosen so the two reconstruction methods stay distinguishable in grayscale
# and for common forms of color vision deficiency
PDI_FO_COLOR = "#1185fe"  # the project's Bluesky blue
TID_COLOR = "#d1495b"
NAIVE_COLOR = "#6c757d"

COMPARISON_ORDER = ["Naive vs. Naive", "Naive vs. TID", "Naive vs. PDI-F"]
COMPARISON_PALETTE = {
    "Naive vs. Naive": NAIVE_COLOR,
    "Naive vs. TID": TID_COLOR,
    "Naive vs. PDI-F": PDI_FO_COLOR,
}


def raincloud_platform(
    ax,
    df: pd.DataFrame,
    x: str,
    y: str,
    hue: str,
    order: list,
    hue_order: list,
    palette: dict,
    violin_width=1,
    box_width=0.2,
    jitter=0.1,
    n_points=8000,
    seed=0,
    offset_span=0.18,
):
    """
    Create a raincloud plot on the given axis.

    Reproduced from `generate_figures/generate_top_k_influence_comparison_with_communities.py`,
    with one addition: `offset_span` controls how far the hue groups are nudged off their
    category's centerline. The main-text figure plots two hue groups within each platform, so
    it needs a nonzero span. Here each comparison gets its own row, so we pass 0 to keep every
    distribution centered on its own tick.
    """
    rng = np.random.default_rng(seed)

    y_map = {cat: i for i, cat in enumerate(order)}
    offsets = (
        np.zeros(len(hue_order))
        if offset_span == 0
        else np.linspace(-offset_span, offset_span, num=len(hue_order))
    )

    for h_i, h in enumerate(hue_order):
        color = palette[h]
        off = offsets[h_i]

        for cat in order:
            vals = df[(df[hue] == h) & (df[y] == cat)][x].dropna().to_numpy()
            if vals.size == 0:
                continue

            if vals.size > n_points:
                vals = rng.choice(vals, size=n_points, replace=False)

            pos = y_map[cat] + off

            # Half violin ("cloud")
            parts = ax.violinplot(
                dataset=[vals],
                positions=[pos],
                vert=False,
                widths=violin_width,
                showmeans=False,
                showmedians=False,
                showextrema=False,
            )
            body = parts["bodies"][0]
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.35)

            # Clip to top half (y >= pos)
            verts = body.get_paths()[0].vertices
            verts[:, 1] = np.maximum(verts[:, 1], pos)

            # Box ("umbrella")
            ax.boxplot(
                [vals],
                positions=[pos],
                vert=False,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor="white", edgecolor=color, linewidth=1.2),
                medianprops=dict(color=color, linewidth=1.2),
                whiskerprops=dict(color=color, linewidth=1.0),
                capprops=dict(color=color, linewidth=1.0),
            )

            # Rain (jittered points below centerline)
            y_jit = pos - (np.abs(rng.normal(0, jitter, size=vals.size)) + 0.01)
            ax.scatter(vals, y_jit, s=4, alpha=0.35, linewidths=0, color=color)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("Jaccard similarity")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)

    ax.grid(True, axis="x", alpha=0.35)
    ax.grid(False, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles = [
        Patch(facecolor=palette[h], edgecolor="none", alpha=0.8, label=h)
        for h in hue_order
    ]
    ax.legend(handles=handles, title="", loc="upper right", fontsize=6)

    return ax


def label_comparison(network_type):
    """
    Convert a `network_type` value into the label used in the community panel.

    Parameters:
    -----------
    - network_type (str) : "naive", "tid", or "pdi_follower_only"

    Returns:
    ----------
    - label (str) : the human-readable comparison label
    """
    return {
        "naive": "Naive vs. Naive",
        "tid": "Naive vs. TID",
        "pdi_follower_only": "Naive vs. PDI-F",
    }[network_type]


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading top-k influence data...")
    jaccard_df = pd.read_parquet(JACCARD_FILE)
    jaccard_df = jaccard_df[(jaccard_df.metric == "strength") & (jaccard_df.k < 101)]

    pdi_fo_topk = jaccard_df[
        (jaccard_df.network_type == "pdi_follower_only")
        & (jaccard_df.gamma == PLOT_GAMMA)
        & (jaccard_df.alpha == PLOT_ALPHA)
    ]
    tid_topk = jaccard_df[jaccard_df.network_type == "tid"].sort_values("k")
    print(f"\t- PDI-follower-only points: {len(pdi_fo_topk):,}")
    print(f"\t- TID points: {len(tid_topk):,}")

    print("Loading community detection data...")
    community_df = pd.read_parquet(COMMUNITY_FILE)
    community_df["comparison"] = community_df.network_type.map(label_comparison)
    # A single category keeps the raincloud helper's grouping API satisfied
    community_df["platform"] = "Bluesky"
    print(f"\t- Community comparisons: {len(community_df):,}")
    print(
        community_df.groupby("comparison").jaccard_sim.median().round(3).to_string()
    )

    ############################################
    ####### BEGIN PLOTTING FIGURE #######
    ############################################
    fig, (ax1, ax2) = plt.subplots(
        nrows=2, figsize=(5.5, 6.0), gridspec_kw={"height_ratios": [1, 1.1]}
    )

    ####### PANEL (a): top-k% influentials #######
    sns.stripplot(
        data=pdi_fo_topk,
        x="k",
        y="jaccard_sim",
        orient="vertical",
        s=3,
        color=PDI_FO_COLOR,
        marker="x",
        alpha=0.75,
        jitter=0.25,
        linewidth=0.5,
        ax=ax1,
    )

    # TID is deterministic, so it contributes one value per k. Draw it as a line so it
    # reads as a single reconstruction rather than a cloud of versions.
    k_order = [int(t.get_text()) for t in ax1.get_xticklabels()]
    tid_lookup = dict(zip(tid_topk.k, tid_topk.jaccard_sim))
    ax1.plot(
        range(len(k_order)),
        [tid_lookup[k] for k in k_order],
        color=TID_COLOR,
        marker="o",
        markersize=4,
        linewidth=1.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label="TID",
        zorder=5,
    )

    ax1.set_ylabel("similarity\n(reconstructed vs. naive)")
    ax1.set_xlabel(r"top $k$% influentials")
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, axis="y", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines[["top", "right"]].set_visible(False)

    handles = [
        plt.Line2D(
            [], [], color=PDI_FO_COLOR, marker="x", linestyle="none", markersize=5,
            label=rf"PDI-F ($\gamma$={PLOT_GAMMA}, $\alpha$={PLOT_ALPHA})",
        ),
        plt.Line2D([], [], color=TID_COLOR, marker="o", markersize=4, label="TID"),
    ]
    ax1.legend(handles=handles, loc="lower right", fontsize=6, frameon=False)

    ####### PANEL (b): community detection #######
    # Each comparison gets its own row. With `hue` equal to `y`, every hue/category pair
    # except the matching one is empty and skipped, so each row is drawn once in its own color.
    raincloud_platform(
        ax=ax2,
        df=community_df,
        x="jaccard_sim",
        y="comparison",
        hue="comparison",
        order=COMPARISON_ORDER,
        hue_order=COMPARISON_ORDER,
        palette=COMPARISON_PALETTE,
        violin_width=0.8,
        offset_span=0,
    )
    # Row labels carry the identity, so the legend would be redundant
    if ax2.get_legend() is not None:
        ax2.get_legend().remove()
    ax2.tick_params(axis="y", length=0)
    ax2.set_ylim(-0.6, len(COMPARISON_ORDER) - 0.2)

    # Panel letters. Placed inside the axes because the two panels have very different
    # y-label widths, so a shared negative x-offset would sit in a different place on each.
    for ax, letter in zip((ax1, ax2), ("a", "b")):
        ax.text(
            0.015,
            0.97,
            f"({letter})",
            transform=ax.transAxes,
            fontsize=11,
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
