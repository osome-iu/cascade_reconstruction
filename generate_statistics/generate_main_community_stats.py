"""
Purpose:
    Generate the community-detection statistics reported in the main text for the Twitter
    (midterm) and Bluesky analyses (Figure 4g): median Jaccard similarities, median
    modularities, and Mann-Whitney tests comparing the PDI-reconstructed networks to the
    algorithmic baseline.

    This is the main-analysis counterpart of `generate_community_stats.py`, which covers
    the Bluesky follower-graph reconstructions. The test and formatting functions are
    shared with that script.

Approach:
    Repeated Louvain runs on the naive network give the algorithmic baseline (Naive vs.
    Naive). Each test asks whether the partitions of the PDI-reconstructed networks are
    further from the naive reference than that baseline is from itself.

    For each platform, two families of tests are reported, each Bonferroni-corrected
    within the family:
        1. Headline comparison (1 test per platform): the baseline against all
            PDI-reconstructed networks.
        2. The baseline against the PDI-reconstructed networks at each of the nine
            (gamma, alpha) settings (9 tests per platform).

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

# Change the current working directory to the script's location
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from generate_community_stats import run_test, write_test_block
from pkg.paths import BLUESKY_NETWORKS_STATS_DIR, MIDTERM_NETWORKS_STATS_DIR


OUTPUT_DIR = "statistics"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "community_detection_stats_main.txt")

# Platform name -> directory holding its community detection results
COMMUNITY_DIRS = {
    "Twitter": MIDTERM_NETWORKS_STATS_DIR / "communities",
    "Bluesky": BLUESKY_NETWORKS_STATS_DIR / "communities",
}

NAIVE_LABEL = "Naive vs. Naive (algorithmic baseline)"
PDI_LABEL = "Naive vs. PDI"


if __name__ == "__main__":
    lines = []
    lines.append("COMMUNITY DETECTION STATISTICS (main analysis: Twitter and Bluesky)")
    lines.append("=" * 67)
    lines.append("")
    lines.append(
        "All comparisons are Jaccard similarities between a Louvain partition and the"
    )
    lines.append(
        "naive network's reference partition, computed with clusim. Tests are two-sided"
    )
    lines.append("Mann-Whitney U.")
    lines.append("")

    for platform, community_dir in COMMUNITY_DIRS.items():
        print(f"Loading community detection data for {platform}...")
        community_df = pd.read_parquet(str(community_dir / "jaccard_similarities.parquet"))
        modularity_df = pd.read_parquet(str(community_dir / "modularities.parquet"))

        naive_jaccard = community_df[community_df.net_version.isna()]
        pdi_jaccard = community_df[community_df.net_version.notna()]
        naive_vals = naive_jaccard.jaccard_sim.to_numpy()
        pdi_vals = pdi_jaccard.jaccard_sim.to_numpy()
        print(f"\t- naive: {len(naive_vals):,} observations")
        print(f"\t- pdi: {len(pdi_vals):,} observations")

        naive_modularity = modularity_df[modularity_df.net_version.isna()]
        pdi_modularity = modularity_df[modularity_df.net_version.notna()]

        header = f"{platform.upper()}"
        lines.append("#" * 67)
        lines.append(header)
        lines.append("#" * 67)
        lines.append("")

        lines.append("Median Jaccard by comparison")
        lines.append("-" * 28)
        lines.append(
            f"  {NAIVE_LABEL:42s} {np.median(naive_vals):.4f}  (n={len(naive_vals):,})"
        )
        lines.append(
            f"  {PDI_LABEL:42s} {np.median(pdi_vals):.4f}  (n={len(pdi_vals):,})"
        )
        lines.append("")

        lines.append("Median Jaccard for Naive vs. PDI, by parameter setting")
        lines.append("-" * 54)
        for (gamma, alpha), frame in pdi_jaccard.groupby(["gamma", "alpha"]):
            lines.append(
                f"  gamma={gamma}, alpha={alpha}: {frame.jaccard_sim.median():.4f}  "
                f"(n={len(frame):,})"
            )
        lines.append("")

        lines.append("Median modularity by network")
        lines.append("-" * 28)
        lines.append(
            f"  {'Naive':42s} {naive_modularity.modularity.median():.4f}  "
            f"(n={len(naive_modularity):,})"
        )
        lines.append(
            f"  {'PDI (all parameter settings)':42s} {pdi_modularity.modularity.median():.4f}  "
            f"(n={len(pdi_modularity):,})"
        )
        for (gamma, alpha), frame in pdi_modularity.groupby(["gamma", "alpha"]):
            label = f"PDI (gamma={gamma}, alpha={alpha})"
            lines.append(f"  {label:42s} {frame.modularity.median():.4f}")
        lines.append("")
        lines.append("")

        print("\t- Running the headline comparison...")
        headline = [run_test(naive_vals, pdi_vals, f"{platform}: Baseline vs. PDI")]
        write_test_block(lines, headline, f"{platform} FAMILY 1: Headline comparison")

        print("\t- Running the per-setting comparisons...")
        per_setting = [
            run_test(
                naive_vals,
                frame.jaccard_sim.to_numpy(),
                f"{platform}: Baseline vs. PDI (gamma={gamma}, alpha={alpha})",
            )
            for (gamma, alpha), frame in pdi_jaccard.groupby(["gamma", "alpha"])
        ]
        write_test_block(
            lines,
            per_setting,
            f"{platform} FAMILY 2: Baseline vs. PDI, by parameter setting",
        )
        lines.append("")

    output = "\n".join(lines)
    with open(OUTPUT_FILE, "w") as f:
        f.write(output)

    print(f"\nSaved: {OUTPUT_FILE}")
    print("--- Script complete ---")
