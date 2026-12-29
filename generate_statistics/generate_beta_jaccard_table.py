"""
Purpose:
    Report the summary table: how well TID recovers the synthetic ground-truth
    cascades as a function of the generative model's beta parameter.

    Two forms are written:
        1. A plain text report, for reading in the terminal or pasting into notes.
        2. A LaTeX `tabular` block, intended to be pulled into an Overleaf document with
            \\input{} from inside a table environment the author controls. The file therefore
            contains ONLY the tabular: no table environment, no caption, no label.

Inputs:
    None. Data read via constants/paths defined in the script.

Outputs:
    - `beta_jaccard_table.txt`: the plain text report.
    - `latex/beta_jaccard_table.txt`: the LaTeX tabular, for \\input{}.

Author:
    Matthew DeVerna
"""

import os

import pandas as pd

# Change the current working directory to the script's location
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from pkg.paths import GM_SYNTHETIC_CASCADES_DIR, GM_TID_JACCARD_DIR


OUTPUT_DIR = "statistics"
os.makedirs(OUTPUT_DIR, exist_ok=True)
TEXT_FILE = os.path.join(OUTPUT_DIR, "beta_jaccard_table.txt")
LATEX_DIR = os.path.join(OUTPUT_DIR, "latex")
os.makedirs(LATEX_DIR, exist_ok=True)
LATEX_FILE = os.path.join(LATEX_DIR, "beta_jaccard_table.txt")

SUMMARY_FILE = str(GM_TID_JACCARD_DIR / "tid_jaccard_summary.parquet")
GENERATION_SUMMARY_BETA_0 = str(
    GM_SYNTHETIC_CASCADES_DIR / "generation_summary_beta_0_00.parquet"
)

# Number of decimal places for the Jaccard values. The confidence intervals are ~0.003 to
# ~0.008 wide, so three places is enough to keep the bounds distinguishable.
DECIMALS = 3


def build_rows(summary_df):
    """
    Build the formatted table rows shared by both output forms.

    Parameters:
    -----------
    - summary_df (pandas.DataFrame) : the per-beta summary, one row per beta value

    Returns:
    ----------
    - rows (list[tuple]) : (beta, mean, ci) strings, already formatted
    """
    rows = []
    for record in summary_df.sort_values("beta").itertuples():
        rows.append(
            (
                f"{record.beta:.2f}",
                f"{record.jaccard_mean:.{DECIMALS}f}",
                f"[{record.jaccard_ci_low:.{DECIMALS}f}, "
                f"{record.jaccard_ci_hi:.{DECIMALS}f}]",
            )
        )
    return rows


def build_text_report(rows, n_obs, n_cascades, n_replicates, fallback_rate):
    """
    Build the plain text report.

    Parameters:
    -----------
    - rows (list[tuple]) : output of `build_rows`
    - n_obs (int) : observations behind each mean
    - n_cascades (int) : cascades contributing to each mean
    - n_replicates (int) : replicates per cascade
    - fallback_rate (float) : share of generation steps at beta = 0 where the parent had
        no follower left to add

    Returns:
    ----------
    - report (str) : the full plain text report
    """
    headers = ("beta", "Mean Jaccard", "95% CI")
    widths = [
        max(len(headers[i]), max(len(row[i]) for row in rows)) for i in range(len(headers))
    ]

    lines = []
    lines.append("TID RECOVERY OF SYNTHETIC GROUND-TRUTH CASCADES")
    lines.append("=" * 46)
    lines.append("")
    lines.append(
        "Edge-set Jaccard between each synthetic cascade's known ground truth and its"
    )
    lines.append(
        "TID reconstruction, averaged over all cascade-replicate observations at each beta."
    )
    lines.append(
        f"Each mean aggregates {n_obs:,} observations "
        f"({n_cascades:,} cascades x {n_replicates} replicates)."
    )
    lines.append("Confidence intervals are bootstrapped with 1,000 resamples.")
    lines.append("Cascades with fewer than three nodes are excluded, as no inference is")
    lines.append("required when the only possible parent is the root.")
    lines.append("")

    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    lines.append(header_line)
    lines.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    lines.append("")
    lines.append(
        "Generation steps at beta = 0.00 where the parent had no follower left to add"
    )
    lines.append(f"(child drawn at random): {fallback_rate:.1%}")
    lines.append("")

    return "\n".join(lines)


def build_latex_table(rows):
    """
    Build the LaTeX tabular block.

    The block is meant to be \\input{} from inside a table environment supplied by the
    author, so it deliberately omits \\begin{table}, \\caption, \\label, and \\centering.

    Parameters:
    -----------
    - rows (list[tuple]) : output of `build_rows`

    Returns:
    ----------
    - table (str) : the LaTeX tabular block
    """
    lines = []
    lines.append("\\begin{tabular}{ccc}")
    lines.append("\\toprule")
    lines.append("$\\beta$ & Mean Jaccard & 95\\% CI \\\\")
    lines.append("\\midrule")
    for beta, mean, ci in rows:
        # Braces keep the bracketed interval from being read as an optional argument
        lines.append(f"{beta} & {mean} & {{{ci}}} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    return "\n".join(lines)


if __name__ == "__main__":
    print("Loading the beta summary...")
    summary_df = pd.read_parquet(SUMMARY_FILE)

    n_obs = int(summary_df.n_cascades.iloc[0])
    if summary_df.n_cascades.nunique() != 1:
        raise ValueError(
            "Expected the same number of observations behind every beta value."
        )

    # Recover the cascade/replicate split from the per-cascade file for the report header
    per_cascade_file = os.path.join(
        GM_TID_JACCARD_DIR, "tid_jaccard_per_cascade.parquet"
    )
    per_cascade_df = pd.read_parquet(
        per_cascade_file, columns=["cascade_id", "replicate"]
    )
    n_cascades = per_cascade_df.cascade_id.nunique()
    n_replicates = per_cascade_df.replicate.nunique()

    generation_df = pd.read_parquet(GENERATION_SUMMARY_BETA_0)
    fallback_rate = (
        generation_df.n_child_follower_fallback.sum() / generation_df.n_steps.sum()
    )

    rows = build_rows(summary_df)

    print("Writing the plain text report...")
    text_report = build_text_report(rows, n_obs, n_cascades, n_replicates, fallback_rate)
    with open(TEXT_FILE, "w") as f:
        f.write(text_report)
    print(f"\t- Saved: {TEXT_FILE}")

    print("Writing the LaTeX table...")
    latex_table = build_latex_table(rows)
    with open(LATEX_FILE, "w") as f:
        f.write(latex_table + "\n")
    print(f"\t- Saved: {LATEX_FILE}")

    print()
    print(text_report)

    print("--- Script complete ---")
