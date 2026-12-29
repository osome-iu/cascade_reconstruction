"""
Purpose:
    Generate the community-detection statistics reported for the Supplementary Information
    analogue of Figure 4(g). The main text supports its community-detection claim with a
    Mann-Whitney test ("reductions that are large and statistically robust, Mann-Whitney
    test p < 0.001"); this script produces the equivalent tests for the follower-graph
    reconstructions.

Approach:
    Repeated Louvain runs on the naive network give the algorithmic baseline: how much the
    partition moves for reasons that have nothing to do with reconstruction. Every test below
    asks whether a reconstruction's partitions are further from the naive reference than that
    baseline is from itself.

    Two families of tests are reported, each Bonferroni-corrected within the family:
        1. Headline comparisons (3 tests): the baseline against TID, the baseline against
            PDI-follower-only, and the two reconstructions against each other.
        2. The baseline against PDI-follower-only at each of the nine (gamma, alpha)
            settings (9 tests).

Inputs:
    None. Data read via constants/paths defined in the script.

Outputs:
    - .txt file with the statistics.

Author:
    Matthew DeVerna
"""

import os

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# Change the current working directory to the script's location
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from pkg.paths import FO_NETWORKS_STATS_DIR


OUTPUT_DIR = "statistics"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "community_detection_stats.txt")

COMMUNITY_FILE = str(
    FO_NETWORKS_STATS_DIR / "communities" / "jaccard_similarities.parquet"
)
MODULARITY_FILE = str(
    FO_NETWORKS_STATS_DIR / "communities" / "modularities.parquet"
)

LABELS = {
    "naive": "Naive vs. Naive (algorithmic baseline)",
    "tid": "Naive vs. TID",
    "pdi_follower_only": "Naive vs. PDI-follower-only",
}


def format_p(p_value):
    """
    Format a p-value, guarding against underflow to exactly zero.

    Parameters:
    -----------
    - p_value (float) : the p-value

    Returns:
    ----------
    - formatted (str) : a readable representation
    """
    if p_value == 0:
        return "< 1e-308 (underflow)"
    if p_value < 0.001:
        return f"{p_value:.3e}"
    return f"{p_value:.4f}"


def run_test(baseline_vals, comparison_vals, label):
    """
    Run a two-sided Mann-Whitney U test and compute effect sizes.

    Parameters:
    -----------
    - baseline_vals (numpy.ndarray) : the reference group's Jaccard values
    - comparison_vals (numpy.ndarray) : the comparison group's Jaccard values
    - label (str) : a human-readable name for this comparison

    Returns:
    ----------
    - record (dict) : the test result, including the U statistic, the uncorrected p-value,
        the common-language effect size, the rank-biserial correlation, group medians, and
        group sizes
    """
    result = mannwhitneyu(baseline_vals, comparison_vals, alternative="two-sided")

    # U is computed for the first sample, so this reads as
    # P(a random baseline value > a random comparison value)
    n_pairs = len(baseline_vals) * len(comparison_vals)
    cles = result.statistic / n_pairs

    # A common-language effect size of exactly 1 (or 0) means the two distributions do not
    # overlap at all. The ranges are reported so the separation is visible.
    return {
        "comparison": label,
        "n_baseline": len(baseline_vals),
        "n_comparison": len(comparison_vals),
        "median_baseline": float(np.median(baseline_vals)),
        "median_comparison": float(np.median(comparison_vals)),
        "range_baseline": (float(baseline_vals.min()), float(baseline_vals.max())),
        "range_comparison": (float(comparison_vals.min()), float(comparison_vals.max())),
        "u_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "cles": float(cles),
        "rank_biserial": float(2 * cles - 1),
        "disjoint": bool(
            baseline_vals.min() > comparison_vals.max()
            or comparison_vals.min() > baseline_vals.max()
        ),
    }


def write_test_block(lines, records, family_name):
    """
    Append a Bonferroni-corrected block of test results to the output lines.

    Parameters:
    -----------
    - lines (list[str]) : the output buffer, appended to in place
    - records (list[dict]) : results from `run_test`
    - family_name (str) : the name of this family of tests

    Returns:
    ----------
    - None
    """
    _, p_adjusted, _, _ = multipletests(
        [r["p_value"] for r in records], method="bonferroni"
    )

    lines.append(f"{family_name}")
    lines.append("-" * len(family_name))
    lines.append(
        f"Bonferroni correction applied across the {len(records)} tests in this family."
    )
    lines.append("")

    for record, p_adj in zip(records, p_adjusted):
        lines.append(f"  {record['comparison']}")
        lines.append(
            f"    median: {record['median_baseline']:.4f} (n={record['n_baseline']:,}) "
            f"vs. {record['median_comparison']:.4f} (n={record['n_comparison']:,})"
        )
        lines.append(f"    Mann-Whitney U      = {record['u_statistic']:,.0f}")
        lines.append(f"    p (uncorrected)     = {format_p(record['p_value'])}")
        lines.append(f"    p (Bonferroni)      = {format_p(p_adj)}")
        lines.append(
            f"    range:  [{record['range_baseline'][0]:.4f}, {record['range_baseline'][1]:.4f}] "
            f"vs. [{record['range_comparison'][0]:.4f}, {record['range_comparison'][1]:.4f}]"
        )
        lines.append(
            f"    common-language ES  = {record['cles']:.4f}  "
            f"(P[first > second]; 0.5 = no difference)"
        )
        lines.append(f"    rank-biserial r     = {record['rank_biserial']:.4f}")
        if record["disjoint"]:
            lines.append(
                "    NOTE: the two distributions do not overlap at all, which is why the"
            )
            lines.append(
                "          effect size is exactly 1."
            )
        lines.append("")


if __name__ == "__main__":
    print("Loading community detection data...")
    community_df = pd.read_parquet(COMMUNITY_FILE)
    modularity_df = pd.read_parquet(MODULARITY_FILE)

    groups = {
        network_type: frame.jaccard_sim.to_numpy()
        for network_type, frame in community_df.groupby("network_type")
    }
    for network_type, values in groups.items():
        print(f"\t- {network_type}: {len(values):,} observations")

    lines = []
    lines.append("COMMUNITY DETECTION STATISTICS (Bluesky follower-graph reconstructions)")
    lines.append("=" * 70)
    lines.append("")
    lines.append(
        "All comparisons are Jaccard similarities between a Louvain partition and the"
    )
    lines.append(
        "naive network's reference partition, computed with clusim. 100 Louvain runs per"
    )
    lines.append("network. Tests are two-sided Mann-Whitney U.")
    lines.append("")

    lines.append("Median Jaccard by comparison")
    lines.append("-" * 28)
    for network_type in ["naive", "tid", "pdi_follower_only"]:
        values = groups[network_type]
        lines.append(
            f"  {LABELS[network_type]:42s} {np.median(values):.4f}  (n={len(values):,})"
        )
    lines.append("")

    lines.append("Median modularity by network")
    lines.append("-" * 28)
    for network_type, frame in modularity_df.groupby("network_type"):
        lines.append(
            f"  {LABELS[network_type]:42s} {frame.modularity.median():.4f}"
        )
    lines.append("")
    lines.append("")

    print("Running the headline comparisons...")
    headline = [
        run_test(
            groups["naive"],
            groups["tid"],
            "Baseline vs. TID",
        ),
        run_test(
            groups["naive"],
            groups["pdi_follower_only"],
            "Baseline vs. PDI-follower-only",
        ),
        run_test(
            groups["tid"],
            groups["pdi_follower_only"],
            "TID vs. PDI-follower-only",
        ),
    ]
    write_test_block(lines, headline, "FAMILY 1: Headline comparisons")

    print("Running the per-setting comparisons...")
    pdi_fo = community_df[community_df.network_type == "pdi_follower_only"]
    per_setting = [
        run_test(
            groups["naive"],
            frame.jaccard_sim.to_numpy(),
            f"Baseline vs. PDI-follower-only (gamma={gamma}, alpha={alpha})",
        )
        for (gamma, alpha), frame in pdi_fo.groupby(["gamma", "alpha"])
    ]
    write_test_block(
        lines,
        per_setting,
        "FAMILY 2: Baseline vs. PDI-follower-only, by parameter setting",
    )

    output = "\n".join(lines)
    with open(OUTPUT_FILE, "w") as f:
        f.write(output)

    print(f"\nSaved: {OUTPUT_FILE}")
    print("--- Script complete ---")
