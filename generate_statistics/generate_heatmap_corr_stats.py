"""
Purpose:
    Generate heatmap correlation statistics.
    Correlations are between the strength of a node in a naive network and the
    strength of the same node in the reconstructed version of that same network.

Inputs:
    - None. Data read via constants/paths defined in the script.

Outputs:
    - .txt file with the correlation statistics.
    - latex/ .txt file with the same statistics as a LaTeX tabular, for \\input{}.

Author:
    Matthew DeVerna
"""

import pandas as pd
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

OUTDIR = "statistics"
OUTFILE = "naive_vs_reconstructed_node_str_corrs.txt"
LATEX_DIR = os.path.join(OUTDIR, "latex")
os.makedirs(LATEX_DIR, exist_ok=True)

from pkg.paths import BLUESKY_NETWORKS_STATS_DIR, MIDTERM_NETWORKS_STATS_DIR

# Each row in these files contain correlations between the strength of a node in a naive
# network and the strength of the same node in the reconstructed version of that same network..
BLUESKY_NODE_STR_CORRS = str(
    BLUESKY_NETWORKS_STATS_DIR
    / "strength_differences"
    / "bluesky_node_strength_correlations.parquet"
)
MIDTERM_NODE_STR_CORRS = str(
    MIDTERM_NETWORKS_STATS_DIR
    / "strength_differences"
    / "midterm_node_strength_correlations.parquet"
)
bs_corrs = pd.read_parquet(BLUESKY_NODE_STR_CORRS)
mid_corrs = pd.read_parquet(MIDTERM_NODE_STR_CORRS)

# Calculate the mean correlation across all networks within each parameter setting.
bs_mean_corrs = (
    bs_corrs.groupby(["gamma", "alpha"])["spearman_r"]
    .mean()
    .to_frame("mean_correlation")
    .reset_index()
)
bs_std_corrs = (
    bs_corrs.groupby(["gamma", "alpha"])["spearman_r"]
    .std()
    .to_frame("std_correlation")
    .reset_index()
)

# Calculate the standard deviation of the correlation across all networks within each parameter setting.
mid_mean_corrs = (
    mid_corrs.groupby(["gamma", "alpha"])["spearman_r"]
    .mean()
    .to_frame("mean_correlation")
    .reset_index()
)
mid_std_corrs = (
    mid_corrs.groupby(["gamma", "alpha"])["spearman_r"]
    .std()
    .to_frame("std_correlation")
    .reset_index()
)

# Add platform column to each dataframe
bs_mean_corrs["platform"] = "bluesky"
bs_std_corrs["platform"] = "bluesky"
mid_mean_corrs["platform"] = "twitter"
mid_std_corrs["platform"] = "twitter"

# Merge mean and std dataframes for each platform
bs_corrs_combined = pd.merge(
    bs_mean_corrs, bs_std_corrs, on=["gamma", "alpha", "platform"]
)
mid_corrs_combined = pd.merge(
    mid_mean_corrs, mid_std_corrs, on=["gamma", "alpha", "platform"]
)

# Combine both platforms into one dataframe
combined_corrs = pd.concat([bs_corrs_combined, mid_corrs_combined], ignore_index=True)

# Sort to match the manuscript
combined_corrs = combined_corrs.sort_values(["gamma", "alpha"])

# Open the file in write mode
output_path = os.path.join(OUTDIR, OUTFILE)
with open(output_path, "w") as f:
    f.write("NODE STRENGTH CORRELATION STATISTICS\n\n")
    for platform in ["twitter", "bluesky"]:
        platform_corrs = combined_corrs[combined_corrs["platform"] == platform]
        f.write(f"Correlation Statistics for {platform.capitalize()}:\n")
        f.write(platform_corrs.round(4).to_string(index=False))
        f.write("\n\n")

# Write the same statistics as a LaTeX tabular (one row per parameter setting)
wide = combined_corrs.pivot(
    index=["gamma", "alpha"],
    columns="platform",
    values=["mean_correlation", "std_correlation"],
).sort_index()
lines = [
    "\\begin{tabular}{cc cc cc}",
    "&  & \\multicolumn{2}{c}{Twitter} & \\multicolumn{2}{c}{Bluesky} \\\\",
    "\\cmidrule(lr){3-4} \\cmidrule(lr){5-6}",
    "$\\gamma$ & $\\alpha$ & $\\bar{\\rho}$ & $\\sigma$ & $\\bar{\\rho}$ & $\\sigma$ \\\\",
]
previous_gamma = None
for (gamma, alpha), row in wide.iterrows():
    if gamma != previous_gamma:
        lines.append("\\midrule")
        previous_gamma = gamma
    cells = [f"{gamma:g}", f"{alpha:.1f}"]
    for platform in ["twitter", "bluesky"]:
        cells.append(f"{row[('mean_correlation', platform)]:.3f}")
        cells.append(f"{row[('std_correlation', platform)]:.3f}")
    lines.append(" & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
with open(os.path.join(LATEX_DIR, OUTFILE), "w") as f:
    f.write("\n".join(lines) + "\n")
