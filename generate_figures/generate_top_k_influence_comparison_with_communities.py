"""
Purpose:
    Generate a seven-panel figure illustrating the effect of reconstruction on
    node influence for both Bluesky and Twitter data, comparing top k% influentials,
    with an additional panel showing community detection Jaccard similarities.

Inputs:
    - None

Outputs:
    - The figure in three forms: .png, .pdf, and .svg


Author:
    - Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde

from pkg.figures import save_figure, seed_figure_randomness
from pkg.paths import DATA_ROOT

mpl.rcParams.update(
    {
        "font.size": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# Change the current working directory to the script's location
os.chdir(os.path.dirname(os.path.abspath(__file__)))

seed_figure_randomness()

# Define the output directory
OUTPUT_DIR = "figures"

# PDI parameter setting shown in panels (a-f)
GAMMA = 0.25
ALPHA = 3.0

# Width of one density bin, in axis units of the symmetric log scale
BIN_STEP = 0.07

INK = "#0f1419"
MUTED = "#6b7280"
GRID = "#e5e7eb"
MEDIAN = "#e03131"
PLATFORMS = {
    "Bluesky": dict(
        dir="bluesky",
        color="#1185fe",
        cmap=LinearSegmentedColormap.from_list(
            "b", ["#cfe6ff", "#1185fe", "#062f66"]
        ),
    ),
    "Twitter": dict(
        dir="midterm",
        color="#0f1419",
        cmap=LinearSegmentedColormap.from_list(
            "t", ["#dcdfe3", "#6b7280", "#0f1419"]
        ),
    ),
}


def load(platform_dir):
    """
    Load one platform's data for all panels.

    Returns the node strengths in one reconstructed network, the average strength
    change per node, its median at each naive strength, the top-k Jaccard
    similarities, and the community Jaccard similarities.
    """
    d = DATA_ROOT / platform_dir / "networks_stats"
    sd = d / "strength_differences"
    raw = pd.read_parquet(sd / f"strength_change_gamma_{GAMMA}_alpha_{ALPHA}.parquet")
    raw = raw[raw.net_v == 1]
    mean = pd.read_parquet(
        sd / f"mean_strength_change_gamma_{GAMMA}_alpha_{ALPHA}.parquet"
    )
    med = (
        mean.groupby("strength_naive")["mean_strength_diff_recon_minus_naive"]
        .median()
        .reset_index()
    )
    jac = pd.read_parquet(d / "jaccard_coefficients_pdi_vs_naive.parquet")
    jac = jac[
        (jac.metric == "strength")
        & (jac.gamma == GAMMA)
        & (jac.alpha == ALPHA)
        & (jac.k < 101)
    ]
    com = pd.read_parquet(d / "communities/jaccard_similarities.parquet")
    com["comparison"] = np.where(com.net_version.isna(), "naive", "pdi")
    return raw, mean, med, jac, com


DATA = {name: load(p["dir"]) for name, p in PLATFORMS.items()}


def t(v):
    """Symmetric log transform, used for the axes of panels (a, b, d, e)."""
    v = np.asarray(v, dtype=float)
    return np.sign(v) * np.log10(1 + np.abs(v))


def tick_label(v):
    """Format a tick value with thousands separators."""
    if v == 0:
        return "0"
    sign = "\u2212" if v < 0 else ""
    a = abs(v)
    return f"{sign}{a:,g}"


def set_symlog_ticks(ax, axis, majors, lim):
    """Set limits and ticks, given in data units, on a symmetric log axis."""
    minors = []
    top = max(abs(lim[0]), abs(lim[1]))
    dec = 1
    while dec <= top:
        for m in range(2, 10):
            minors += [m * dec, -m * dec]
        dec *= 10
    minors = [m for m in minors + [1, -1] if lim[0] <= m <= lim[1]]
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_ticks(t(majors))
    a.set_ticklabels([tick_label(v) for v in majors])
    if axis == "x":
        plt.setp(a.get_majorticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", which="major", pad=1.5)
    a.set_ticks(t(minors), minor=True)
    (ax.set_xlim if axis == "x" else ax.set_ylim)(t(lim[0]), t(lim[1]))


def int_edges(vmax, step=BIN_STEP):
    """Bin edges at half-integers; each bin at least `step` wide on the axis."""
    edges = [-0.5]
    while edges[-1] < vmax:
        nxt = edges[-1] + 1
        while t(nxt) - t(edges[-1]) < step:
            nxt += 1
        edges.append(nxt)
    return np.array(edges)


def cont_edges(lo, hi, step=BIN_STEP):
    """Evenly spaced bin edges on the axis, covering lo to hi."""
    a, b = t(lo), t(hi)
    n = int(np.ceil((b - a) / step))
    return np.linspace(a, a + n * step, n + 1)


def scatter_bins(name):
    """Bin edges (x, y) for the strength comparison panels (a, d)."""
    raw = DATA[name][0]
    vmax = max(raw.strength_naive.max(), raw.strength_reconstruct.max())
    e = t(int_edges(vmax))
    return e, e, (-0.5, vmax * 1.3)


def change_bins(name):
    """Bin edges (x, y) and axis limits for the strength change panels (b, e)."""
    mean = DATA[name][1]
    y = mean.mean_strength_diff_recon_minus_naive
    xlim = (-0.5, mean.strength_naive.max() * 1.3)
    ylim = (y.min() * 1.4, y.max() * 2.5)
    xe = t(int_edges(mean.strength_naive.max()))
    return xe, cont_edges(ylim[0], ylim[1]), xlim, ylim


def count_nodes(x, y, xe_t, ye_t):
    """Number of nodes in each density bin."""
    h, _, _ = np.histogram2d(t(x), t(y), bins=[xe_t, ye_t])
    return h.T


def density(ax, x, y, xe_t, ye_t, cmap, norm):
    """Draw the number of nodes per bin, leaving empty bins blank."""
    h = np.ma.masked_equal(count_nodes(x, y, xe_t, ye_t), 0)
    return ax.pcolormesh(
        xe_t, ye_t, h, cmap=cmap, norm=norm, linewidth=0, rasterized=True
    )


def panel_scatter(ax, name, norm):
    """Panels (a, d): reconstructed vs. naive strength in one reconstruction."""
    raw = DATA[name][0]
    e, _, lim = scatter_bins(name)
    ylim = lim
    ax.plot(t(lim), t(lim), color=INK, lw=0.6, ls=(0, (4, 2)), zorder=4)
    density(
        ax,
        raw.strength_naive,
        raw.strength_reconstruct,
        e,
        e,
        PLATFORMS[name]["cmap"],
        norm,
    )
    majors = [0, 1, 10, 100, 1000, 10000]
    set_symlog_ticks(ax, "x", [m for m in majors if m <= lim[1]], lim)
    set_symlog_ticks(ax, "y", [m for m in majors if m <= ylim[1]], ylim)


def panel_change(ax, name, norm):
    """Panels (b, e): average strength change vs. naive strength, with medians."""
    _, mean, med, _, _ = DATA[name]
    y = mean.mean_strength_diff_recon_minus_naive
    xe, ye, xlim, ylim = change_bins(name)
    ax.axhline(0, color=INK, lw=0.6, ls=(0, (4, 2)), zorder=4)
    density(
        ax,
        mean.strength_naive,
        y,
        xe,
        ye,
        PLATFORMS[name]["cmap"],
        norm,
    )
    ax.plot(
        t(med.strength_naive),
        t(med.mean_strength_diff_recon_minus_naive),
        ls="none",
        marker="o",
        ms=1.9,
        mfc=MEDIAN,
        mec="white",
        mew=0.25,
        zorder=5,
    )
    xm = [m for m in [0, 1, 10, 100, 1000, 10000] if m <= xlim[1]]
    ym = [m for m in [-10000, -1000, -100, -10, 0, 10, 100, 1000] if ylim[0] <= m <= ylim[1]]
    set_symlog_ticks(ax, "x", xm, xlim)
    set_symlog_ticks(ax, "y", ym, ylim)


def panel_topk(ax, name):
    """Panels (c, f): median and range of the top-k Jaccard similarity."""
    jac = DATA[name][3]
    g = jac.groupby("k").jaccard_sim.agg(["min", "median", "max"]).reset_index()
    c = PLATFORMS[name]["color"]
    ax.set_xscale("log")
    for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax.axhline(v, color=GRID, lw=0.5, zorder=0)
    ax.plot(g.k, g["median"], color=c, lw=0.7, alpha=0.45, zorder=2)
    ax.vlines(g.k, g["min"], g["max"], color=c, lw=1.0, zorder=3)
    ax.plot(g.k, g["median"], ls="none", marker="o", ms=3, mfc=c, mec="white", mew=0.5, zorder=4)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(0.8, 125)
    ax.set_xticks([1, 5, 10, 25, 50, 100])
    ax.set_xticklabels(["1", "5", "10", "25", "50", "100"])
    ax.set_xticks([2, 3, 4, 15, 20, 75], minor=True)
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())


def panel_communities(ax, n_points=5000, seed=0):
    """Panel (g): raincloud distributions of the community Jaccard similarity."""
    rng = np.random.default_rng(seed)
    rows = [("pdi", "Bluesky"), ("pdi", "Twitter"), ("naive", "Bluesky"), ("naive", "Twitter")]
    ypos = [3.5, 2.5, 1.0, 0.0]
    grid = np.linspace(0, 1, 600)
    for (comp, name), y0 in zip(rows, ypos):
        com = DATA[name][4]
        vals = com[com.comparison == comp].jaccard_sim.dropna().to_numpy()
        c = PLATFORMS[name]["color"]
        # cloud
        dens = gaussian_kde(vals)(grid)
        dens = dens / dens.max() * 0.43
        keep = dens > 0.002
        ax.fill_between(grid[keep], y0 + 0.14, y0 + 0.14 + dens[keep], color=c, alpha=0.3, lw=0)
        ax.plot(grid[keep], y0 + 0.14 + dens[keep], color=c, lw=0.6)
        # box
        q1, q2, q3 = np.percentile(vals, [25, 50, 75])
        iqr = q3 - q1
        lo = vals[vals >= q1 - 1.5 * iqr].min()
        hi = vals[vals <= q3 + 1.5 * iqr].max()
        ax.plot([lo, hi], [y0, y0], color=c, lw=0.9, solid_capstyle="butt")
        for w in (lo, hi):
            ax.plot([w, w], [y0 - 0.05, y0 + 0.05], color=c, lw=0.9, solid_capstyle="butt")
        ax.add_patch(
            plt.Rectangle((q1, y0 - 0.10), q3 - q1, 0.20, fc="white", ec=c, lw=0.9, zorder=3)
        )
        ax.plot([q2, q2], [y0 - 0.10, y0 + 0.10], color=c, lw=1.4, zorder=4)
        # rain
        pts = (
            vals
            if vals.size <= n_points
            else rng.choice(vals, n_points, replace=False)
        )
        ax.scatter(
            pts,
            y0 - 0.15 - np.abs(rng.normal(0, 0.055, pts.size)),
            s=1.2,
            color=c,
            alpha=0.25,
            lw=0,
            rasterized=True,
        )
    for v in [0.2, 0.4, 0.6, 0.8]:
        ax.axvline(v, color=GRID, lw=0.5, zorder=0)
    ax.axhline(1.95, color=GRID, lw=0.5, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.45, 4.45)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Jaccard similarity")
    kw = dict(fontsize=6.5, color=INK, fontweight="bold")
    ax.text(0.015, 4.42, "Naive vs. PDI", ha="left", va="top", **kw)
    ax.text(0.015, 1.87, "Naive vs. Naive", ha="left", va="top", **kw)


def norm_for(name):
    """Colour scale shared by a platform's two density panels."""
    raw, mean = DATA[name][0], DATA[name][1]
    xe, ye, _ = scatter_bins(name)
    top_scatter = count_nodes(raw.strength_naive, raw.strength_reconstruct, xe, ye).max()
    xe, ye, _, _ = change_bins(name)
    top_change = count_nodes(
        mean.strength_naive, mean.mean_strength_diff_recon_minus_naive, xe, ye
    ).max()
    return LogNorm(vmin=1, vmax=max(top_scatter, top_change))


def colorbar(fig, cax, name, norm):
    """Colour key for the number of nodes per bin."""
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=PLATFORMS[name]["cmap"])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cax.xaxis.set_ticks_position("top")
    ticks = [v for v in [1, 100, 10000] if v <= norm.vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([tick_label(v) for v in ticks])
    cb.ax.minorticks_off()
    cax.tick_params(length=1.5, pad=1, labelsize=5.5)
    return cb


def letter(ax, s, dx=-0.3, dy=1.06):
    """Panel letter, above the top-left corner of the axes."""
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=7, fontweight="bold", va="bottom", ha="left")


############################################
####### BEGIN PLOTTING FIGURE #######
############################################

names = ["Bluesky", "Twitter"]
norms = {n: norm_for(n) for n in names}

fig = plt.figure(figsize=(3.76, 7.43))
gs = GridSpec(
    4, 2, figure=fig, height_ratios=[1, 1, 1, 1.1],
    left=0.16, right=0.97, top=0.905, bottom=0.055, wspace=0.48, hspace=0.62,
)
for j, n in enumerate(names):
    a, b, c = (fig.add_subplot(gs[i, j]) for i in range(3))
    panel_scatter(a, n, norms[n])
    panel_change(b, n, norms[n])
    panel_topk(c, n)
    a.set_xlabel("naive strength")
    b.set_xlabel("naive strength")
    c.set_xlabel(r"top $k$% influentials")
    a.xaxis.set_label_coords(0.5, -0.31)
    b.xaxis.set_label_coords(0.5, -0.31)
    if j == 0:
        a.set_ylabel("reconstructed strength")
        b.set_ylabel("avg. strength change")
        c.set_ylabel("similarity\n(reconstructed vs. naive)", fontsize=6.2)
    for ax, s in zip((a, b, c), ("abc" if j == 0 else "def")):
        letter(ax, f"({s})")
    fig.canvas.draw()
    p = a.get_position()
    cax = fig.add_axes([p.x0 + 0.33 * p.width, p.y1 + 0.028, 0.62 * p.width, 0.007])
    colorbar(fig, cax, n, norms[n])
    fig.text(p.x0 + 0.29 * p.width, p.y1 + 0.0315, "nodes", ha="right", va="center", fontsize=5.5, color=MUTED)
    fig.text(p.x0 + p.width / 2, p.y1 + 0.062, n, ha="center", va="bottom", fontsize=8, fontweight="bold")
g = fig.add_subplot(gs[3, :])
panel_communities(g)
letter(g, "(g)", dx=-0.135, dy=1.0)

# Define the file name and extensions
file_name = "top_k_influence_comparison_with_communities"
extensions = ["pdf", "png", "svg"]

# Save the figure in different formats using a loop
print(f"Saving figures to {OUTPUT_DIR}/")
for ext in extensions:
    output_path = os.path.join(OUTPUT_DIR, f"{file_name}.{ext}")
    save_figure(fig, output_path, dpi=800)
    print(f"\t- {output_path} created")
