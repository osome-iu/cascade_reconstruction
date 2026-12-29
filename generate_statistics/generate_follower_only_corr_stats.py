"""
Purpose:
    Generate the node strength correlation statistics for the Bluesky follower-graph
    reconstructions (TID and PDI-follower-only).
    Correlations are between the strength of a node in the naive network and the
    strength of the same node in a reconstructed version of that same network.

Inputs:
    - None. Data read via constants/paths defined in the script.

Outputs:
    - .txt file with the correlation statistics:
        - the single correlation for the TID network (TID is deterministic, so there is
            one network)
        - the mean and standard deviation of the correlations across the 100
            PDI-follower-only networks at each (gamma, alpha) setting
        - how often, in the TID reconstruction of the empirical cascades, the resharer
            follows none of the earlier users in the cascade
    - latex/ .txt file with the PDI-follower-only statistics as a LaTeX tabular, for
        \\input{}.

Author:
    Matthew DeVerna
"""

import os

import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

OUTDIR = "statistics"
OUTFILE = "follower_only_node_str_corrs.txt"
LATEX_DIR = os.path.join(OUTDIR, "latex")
os.makedirs(LATEX_DIR, exist_ok=True)

from pkg.paths import FO_NETWORKS_STATS_DIR, FO_TID_CASCADES_DIR

# Each row is the correlation between node strength in the naive network and node
# strength in one reconstructed network (one TID network; 100 PDI-follower-only
# networks per parameter setting).
NODE_STR_CORRS = str(
    FO_NETWORKS_STATS_DIR / "strength_differences" / "node_strength_correlations.parquet"
)

# Each row is one inferred edge of the TID reconstruction of the empirical cascades.
# `used_fallback` is True when the resharer followed nobody already in the cascade.
TID_CASCADES = str(FO_TID_CASCADES_DIR / "tid_cascades.parquet")

if __name__ == "__main__":
    corrs = pd.read_parquet(NODE_STR_CORRS)
    tid_edges = pd.read_parquet(TID_CASCADES, columns=["cascade_id", "used_fallback"])
    cascade_has_fallback = tid_edges.groupby("cascade_id")["used_fallback"].any()

    tid_corrs = corrs[corrs["network_type"] == "tid"]
    pdi_fo_corrs = corrs[corrs["network_type"] == "pdi_follower_only"]

    # Mean and standard deviation across all networks within each parameter setting
    pdi_fo_stats = (
        pdi_fo_corrs.groupby(["gamma", "alpha"])["spearman_r"]
        .agg(mean_correlation="mean", std_correlation="std", num_networks="count")
        .reset_index()
        .sort_values(["gamma", "alpha"])
    )

    output_path = os.path.join(OUTDIR, OUTFILE)
    with open(output_path, "w") as f:
        f.write("NODE STRENGTH CORRELATION STATISTICS (Bluesky follower-graph reconstructions)\n\n")

        f.write("Correlation for TID (naive vs. TID network):\n")
        f.write(f" num_networks = {len(tid_corrs)}\n")
        for spearman_r in tid_corrs["spearman_r"]:
            f.write(f" spearman_r   = {spearman_r:.4f}\n")
        f.write("\n")

        f.write("Correlation Statistics for PDI-follower-only (naive vs. reconstructed):\n")
        f.write(pdi_fo_stats.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("Range of mean correlations across PDI-follower-only parameter settings:\n")
        f.write(
            f" min = {pdi_fo_stats['mean_correlation'].min():.4f}, "
            f"max = {pdi_fo_stats['mean_correlation'].max():.4f}\n"
        )
        f.write("\n")

        f.write("TID reconstruction of the empirical cascades: follower assumption\n")
        f.write("Inferred edges where the resharer follows none of the earlier users:\n")
        f.write(
            f" {tid_edges['used_fallback'].sum():,} of {len(tid_edges):,} "
            f"({tid_edges['used_fallback'].mean():.1%})\n"
        )
        f.write("Cascades with at least one such edge:\n")
        f.write(
            f" {cascade_has_fallback.sum():,} of {len(cascade_has_fallback):,} "
            f"({cascade_has_fallback.mean():.1%})\n"
        )

    # Write the PDI-follower-only statistics as a LaTeX tabular
    lines = [
        "\\begin{tabular}{cccc}",
        "$\\gamma$ & $\\alpha$ & $\\bar{\\rho}$ & $\\sigma$ \\\\",
    ]
    previous_gamma = None
    for row in pdi_fo_stats.itertuples():
        if row.gamma != previous_gamma:
            lines.append("\\midrule")
            previous_gamma = row.gamma
        lines.append(
            f"{row.gamma:.2f} & {row.alpha:.1f} & {row.mean_correlation:.3f} & "
            f"{row.std_correlation:.3f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(LATEX_DIR, OUTFILE), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved: {output_path}")
