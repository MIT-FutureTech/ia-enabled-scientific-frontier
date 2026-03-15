#!/usr/bin/env python3
"""
Figure 2: Corpus Composition — Domain Breakdown
=================================================

Stacked horizontal bars showing TS% vs SC% per research domain,
using ALL cross-family AI comparisons (replacement + augmentation):

    Replacement : 825 TS + 297 SC  = 1,122
    Augmentation: 65 SC/SC+AI + 14 SC+TS/SC+AI = 79  (all SC-baseline)
    Total N = 1,201  (TS = 825, SC = 376)

Outputs
-------
  paper/figs/fig2_domain_breakdown.png
  paper/figs/data/fig2_data.csv
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset from ``paper/data/processed_db.csv``."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def get_cross_family_ai(df: pd.DataFrame) -> pd.DataFrame:
    """Return AI-replacement comparisons only, rebased so the baseline is TS or SC.

    Rebasing rules:
      - TS/AI  → kept (baseline = TS, new = AI)
      - AI/TS  → flipped to TS/AI (swap baseline/new)
      - SC/AI  → kept (baseline = SC, new = AI)
      - AI/SC  → flipped to SC/AI (swap baseline/new)

    Returns a DataFrame with columns:
        rebased_type, baseline_family, baseline_method, new_method,
        paper_domain, paper_granular_domain
    """
    rows = []
    for _, row in df.iterrows():
        ct = str(row["comparison_type"])

        if ct == "TS/AI":
            rows.append({
                "rebased_type": "TS/AI",
                "baseline_family": "TS",
                "baseline_method": row["baseline_method"],
                "new_method": row["new_method"],
                "paper_domain": row["paper_domain"],
                "paper_granular_domain": row["paper_granular_domain"],
            })
        elif ct == "AI/TS":
            # Rebase: swap baseline ↔ new so TS is the baseline
            rows.append({
                "rebased_type": "TS/AI",
                "baseline_family": "TS",
                "baseline_method": row["new_method"],
                "new_method": row["baseline_method"],
                "paper_domain": row["paper_domain"],
                "paper_granular_domain": row["paper_granular_domain"],
            })
        elif ct == "SC/AI":
            rows.append({
                "rebased_type": "SC/AI",
                "baseline_family": "SC",
                "baseline_method": row["baseline_method"],
                "new_method": row["new_method"],
                "paper_domain": row["paper_domain"],
                "paper_granular_domain": row["paper_granular_domain"],
            })
        elif ct == "AI/SC":
            # Rebase: swap baseline ↔ new so SC is the baseline
            rows.append({
                "rebased_type": "SC/AI",
                "baseline_family": "SC",
                "baseline_method": row["new_method"],
                "new_method": row["baseline_method"],
                "paper_domain": row["paper_domain"],
                "paper_granular_domain": row["paper_granular_domain"],
            })

    return pd.DataFrame(rows)


def get_all_cross_family_ai(df: pd.DataFrame) -> pd.DataFrame:
    """Return ALL cross-family AI comparisons: replacement + augmentation.

    Replacement  (N ≈ 1,122): via ``get_cross_family_ai()``
    Augmentation (N ≈ 79):    SC/SC+AI  (65) + SC+TS/SC+AI (14)
                              — all SC-baseline, kept as-is

    Total N ≈ 1,201.
    """
    # Start with replacement comparisons
    replacement = get_cross_family_ai(df)

    # Add augmentation comparisons (all have SC as the baseline family)
    aug_rows = []
    for _, row in df.iterrows():
        ct = str(row["comparison_type"])
        if ct in ("SC/SC+AI", "SC+TS/SC+AI"):
            aug_rows.append({
                "rebased_type": ct,
                "baseline_family": "SC",
                "baseline_method": row["baseline_method"],
                "new_method": row["new_method"],
                "paper_domain": row["paper_domain"],
                "paper_granular_domain": row["paper_granular_domain"],
            })

    augmentation = pd.DataFrame(aug_rows)
    return pd.concat([replacement, augmentation], ignore_index=True)


# ============================================================================
# DOMAIN BREAKDOWN CHART
# ============================================================================

def plot_domain_breakdown(cross_fam: pd.DataFrame, save_path: str) -> None:
    """Stacked horizontal bars showing the TS% vs SC% split per research domain."""
    domain_counts = (
        cross_fam
        .groupby(["paper_domain", "baseline_family"])
        .size()
        .unstack(fill_value=0)
    )

    # Ensure both family columns exist even if one is absent
    for col in ["TS", "SC"]:
        if col not in domain_counts.columns:
            domain_counts[col] = 0

    domain_counts["total"] = domain_counts["TS"] + domain_counts["SC"]
    domain_counts = domain_counts.sort_values("total", ascending=True)

    ts_pct = domain_counts["TS"] / domain_counts["total"] * 100
    sc_pct = domain_counts["SC"] / domain_counts["total"] * 100

    fig, ax = plt.subplots(figsize=(14, 8))
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#FAFBFC")

    y_pos = np.arange(len(domain_counts))
    bar_height = 0.7

    # TS segment (orange)
    ax.barh(
        y_pos, ts_pct.values, bar_height,
        color="#f48c06", alpha=0.85,
        edgecolor="white", linewidth=1.5, label="TS baseline",
    )
    # SC segment (purple), stacked to the right
    ax.barh(
        y_pos, sc_pct.values, bar_height,
        left=ts_pct.values,
        color="#6f2dbd", alpha=0.85,
        edgecolor="white", linewidth=1.5, label="SC baseline",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(domain_counts.index, fontsize=11, fontweight="bold")
    ax.set_xlabel("Percentage (%)", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 100)

    # Sample-size annotation to the right of each bar
    for i, (domain, row) in enumerate(domain_counts.iterrows()):
        ax.text(
            102, i, f"(N={int(row['total'])})",
            va="center", fontsize=10, color="#4A5568", fontweight="bold",
        )

    # Percentage labels inside segments (only when segment is wide enough)
    for i in range(len(domain_counts)):
        ts_val = ts_pct.values[i]
        sc_val = sc_pct.values[i]
        if ts_val > 8:
            ax.text(
                ts_val / 2, i, f"{ts_val:.1f}%",
                ha="center", va="center", fontsize=10, color="white", fontweight="bold",
            )
        if sc_val > 8:
            ax.text(
                ts_val + sc_val / 2, i, f"{sc_val:.1f}%",
                ha="center", va="center", fontsize=10, color="white", fontweight="bold",
            )

    ax.legend(loc="lower right", fontsize=12, frameon=True, fancybox=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Entry point: generate Fig 2 domain breakdown and export supporting CSV."""
    print("Figure 2: Generating corpus composition chart...")
    df = load_data()

    base_dir = Path(__file__).resolve().parent.parent
    output_dir = base_dir / "figs"
    data_dir = output_dir / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # All cross-family AI = replacement + augmentation (N ≈ 1,201)
    all_cross = get_all_cross_family_ai(df)
    ts_all = (all_cross["baseline_family"] == "TS").sum()
    sc_all = (all_cross["baseline_family"] == "SC").sum()
    print(f"  All cross-family AI: {len(all_cross)} (TS={ts_all}, SC={sc_all})")

    # Print per-domain summary for verification
    domain_summary = (
        all_cross
        .groupby("paper_domain")["baseline_family"]
        .value_counts()
        .unstack(fill_value=0)
    )
    for col in ["TS", "SC"]:
        if col not in domain_summary.columns:
            domain_summary[col] = 0
    domain_summary["total"] = domain_summary["TS"] + domain_summary["SC"]
    print("  Domain breakdown:")
    for domain in sorted(domain_summary.index):
        row = domain_summary.loc[domain]
        print(f"    {domain}: {int(row['total'])} (TS={int(row['TS'])}, SC={int(row['SC'])})")
    print(
        f"    TOTAL: {domain_summary['total'].sum()} "
        f"(TS={domain_summary['TS'].sum()}, SC={domain_summary['SC'].sum()})"
    )

    # Generate plot
    plot_domain_breakdown(all_cross, str(output_dir / "fig2_domain_breakdown.png"))

    # Export supporting data CSV
    domain_summary.to_csv(str(data_dir / "fig2_data.csv"))
    print(f"  Exported: {data_dir / 'fig2_data.csv'}")
    print("  Done.")


if __name__ == "__main__":
    main()
