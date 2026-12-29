"""
Purpose:
    Report how often TID's follower assumption fails, in the empirical Bluesky cascades
    and in the synthetic ground-truth cascades generated at beta = 0.

Inputs:
    - None. Data read via constants/paths defined in the script.

Outputs:
    - `tid_failures.txt`:
        - empirical cascades: inferred TID edges where the resharer follows none of the
            earlier users, and cascades with at least one such edge
        - synthetic cascades at beta = 0: generation steps where the parent had no
            follower left to add, and cascades that TID does not recover exactly

Author:
    Matthew DeVerna
"""

import os

import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))

from pkg.paths import FO_TID_CASCADES_DIR, GM_SYNTHETIC_CASCADES_DIR, GM_TID_JACCARD_DIR

OUTDIR = "statistics"
OUTFILE = "tid_failures.txt"
os.makedirs(OUTDIR, exist_ok=True)

# Each row is one inferred edge of the TID reconstruction of the empirical cascades.
# `used_fallback` is True when the resharer followed nobody already in the cascade.
TID_CASCADES = str(FO_TID_CASCADES_DIR / "tid_cascades.parquet")

# Each row is one replicate of the beta = 0 generation run.
GENERATION_SUMMARY_BETA_0 = str(
    GM_SYNTHETIC_CASCADES_DIR / "generation_summary_beta_0_00.parquet"
)

# Each row is one synthetic cascade (three or more nodes) in one replicate at one beta.
PER_CASCADE_JACCARD = str(GM_TID_JACCARD_DIR / "tid_jaccard_per_cascade.parquet")

if __name__ == "__main__":
    tid_edges = pd.read_parquet(TID_CASCADES, columns=["cascade_id", "used_fallback"])
    cascade_has_fallback = tid_edges.groupby("cascade_id")["used_fallback"].any()

    generation = pd.read_parquet(GENERATION_SUMMARY_BETA_0)
    n_fallback_steps = generation.n_child_follower_fallback.sum()
    n_steps = generation.n_steps.sum()

    jaccard = pd.read_parquet(PER_CASCADE_JACCARD)
    jaccard = jaccard[jaccard.beta == 0]
    not_recovered = jaccard.jaccard < 1
    per_replicate = not_recovered.groupby(jaccard.replicate).mean()

    lines = [
        "TID FAILURES",
        "============",
        "",
        "EMPIRICAL BLUESKY CASCADES (TID reconstruction)",
        "-----------------------------------------------",
        "Inferred edges where the resharer follows none of the earlier users:",
        f" {tid_edges['used_fallback'].sum():,} of {len(tid_edges):,} "
        f"({tid_edges['used_fallback'].mean():.1%})",
        "Cascades with at least one such edge:",
        f" {cascade_has_fallback.sum():,} of {len(cascade_has_fallback):,} "
        f"({cascade_has_fallback.mean():.1%})",
        "",
        "SYNTHETIC GROUND-TRUTH CASCADES AT BETA = 0.00",
        "----------------------------------------------",
        "Generation steps where the parent had no follower left to add (child drawn at",
        f"random), over all cascades and {len(generation)} replicates:",
        f" {n_fallback_steps:,} of {n_steps:,} ({n_fallback_steps / n_steps:.1%})",
        "Cascades that TID does not recover exactly (edge-set Jaccard below 1), over",
        f"{jaccard.cascade_id.nunique():,} cascades with three or more nodes x "
        f"{jaccard.replicate.nunique()} replicates:",
        f" {not_recovered.sum():,} of {len(jaccard):,} ({not_recovered.mean():.1%})",
        "Range of that share across replicates:",
        f" min = {per_replicate.min():.1%}, max = {per_replicate.max():.1%}",
        "",
    ]

    output_path = os.path.join(OUTDIR, OUTFILE)
    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"Saved: {output_path}")
