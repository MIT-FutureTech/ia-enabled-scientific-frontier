#!/usr/bin/env python3
"""
Figure 3E: Domain Quadrant Distribution
=========================================

Horizontal stacked bar chart showing how AI-replacement outcomes
distribute across the four performance-cost quadrants, broken out
by research domain.

Uses ONLY cross-family AI replacement comparisons (rebased):
    TS/AI  (755) + AI/TS → TS/AI (70, signs flipped)  +  SC/AI (297)
    Total N ≈ 1,122

Quadrant definitions (same encoding as Fig 3A-B):
    perf_binary : +1 = AI better,  0 = tie,  -1 = AI worse
    cost_binary : +1 = AI costlier, 0 = tie, -1 = AI cheaper

Outputs
-------
  paper/figs/fig3e_domain_quadrants.svg
  paper/figs/data/fig3e_domain_quadrants.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict


# ============================================================================
# CONFIGURATION
# ============================================================================

COLORS = {
    "quadrants": {
        "superior": "#4CAF50",         # Green  — Win-Win
        "high_performance": "#FF7043", # Orange — Perf-Prioritization
        "cost_efficient": "#2196F3",   # Blue   — Eff-Prioritization
        "inferior": "#9E9E9E",         # Grey   — Lose-Lose
    },
    "background": {"main": "#FAFBFC"},
    "text": {"primary": "#1A202C", "secondary": "#4A5568"},
}

QUADRANT_LABELS = {
    "superior": "WIN-WIN",
    "high_performance": "PERFORMANCE-PRIORITIZATION",
    "cost_efficient": "EFFICIENCY-PRIORITIZATION",
    "inferior": "LOSE-LOSE",
}

FONT_CONFIGS = {"axis_tick": 12, "legend": 11}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def get_ai_replacement_only(df: pd.DataFrame) -> pd.DataFrame:
    """Extract AI replacement comparisons and rebase so AI is always 'new'.

    TS/AI  → kept as-is
    AI/TS  → rebased to TS/AI  (flip perf_binary and cost_binary)
    SC/AI  → kept as-is
    AI/SC  → rebased to SC/AI  (flip perf_binary and cost_binary)

    All other comparison types (augmentation, within-family) are excluded.
    """
    rows = []
    for _, row in df.iterrows():
        ct = str(row["comparison_type"]) if pd.notna(row["comparison_type"]) else ""

        if ct == "TS/AI":
            rows.append(row.to_dict())
        elif ct == "AI/TS":
            d = row.to_dict()
            d["comparison_type"] = "TS/AI"
            if pd.notna(row["perf_binary"]):
                d["perf_binary"] = -row["perf_binary"]
            if pd.notna(row["cost_binary"]):
                d["cost_binary"] = -row["cost_binary"]
            rows.append(d)
        elif ct == "SC/AI":
            rows.append(row.to_dict())
        elif ct == "AI/SC":
            d = row.to_dict()
            d["comparison_type"] = "SC/AI"
            if pd.notna(row["perf_binary"]):
                d["perf_binary"] = -row["perf_binary"]
            if pd.notna(row["cost_binary"]):
                d["cost_binary"] = -row["cost_binary"]
            rows.append(d)

    return pd.DataFrame(rows)


def classify_quadrants(df: pd.DataFrame) -> Dict[str, int]:
    """Classify comparisons into the four performance-cost quadrants.

    Returns ``{quadrant_key: count}`` dict.
    """
    counters = {q: 0 for q in QUADRANT_LABELS}

    for _, row in df.iterrows():
        perf, cost = row["perf_binary"], row["cost_binary"]
        if pd.isna(perf) or pd.isna(cost):
            continue
        perf, cost = int(perf), int(cost)

        if (perf == 1 and cost in [-1, 0]) or (perf == 0 and cost == -1) or (perf == 0 and cost == 0):
            counters["superior"] += 1
        elif perf == 1 and cost == 1:
            counters["high_performance"] += 1
        elif perf == -1 and cost in [-1, 0]:
            counters["cost_efficient"] += 1
        elif (perf == -1 and cost == 1) or (perf == 0 and cost == 1):
            counters["inferior"] += 1

    return counters


# ============================================================================
# PLOTTING
# ============================================================================

def create_domain_chart(
    cluster_quadrants: Dict[str, Dict[str, int]], save_path: str
) -> None:
    """Horizontal stacked bar chart — one bar per domain, segments = quadrants."""
    clusters = list(cluster_quadrants.keys())
    quadrants = ["superior", "high_performance", "cost_efficient", "inferior"]

    # Compute percentages and totals per domain
    data: dict = {}
    percentages: dict = {}
    totals: dict = {}

    for cluster in clusters:
        data[cluster] = [cluster_quadrants[cluster].get(q, 0) for q in quadrants]
        total = sum(data[cluster])
        totals[cluster] = total
        percentages[cluster] = [c / total * 100 if total > 0 else 0 for c in data[cluster]]

    # Sort domains by ascending Win-Win %
    clusters_sorted = sorted(clusters, key=lambda c: percentages[c][0], reverse=False)

    fig, ax = plt.subplots(figsize=(16, 10))
    fig.patch.set_facecolor(COLORS["background"]["main"])
    ax.set_facecolor(COLORS["background"]["main"])

    y_pos = np.arange(len(clusters_sorted))
    bar_width = 0.8
    colors = [COLORS["quadrants"][q] for q in quadrants]

    # Build stacked bars
    bottom = np.zeros(len(clusters_sorted))
    for i, quadrant in enumerate(quadrants):
        values = [percentages[cluster][i] for cluster in clusters_sorted]
        ax.barh(
            y_pos, values, bar_width, left=bottom,
            color=colors[i], alpha=0.85,
            edgecolor="white", linewidth=1.5,
            label=QUADRANT_LABELS[quadrant],
        )
        bottom += values

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        clusters_sorted, fontsize=FONT_CONFIGS["axis_tick"],
        fontweight="bold", color=COLORS["text"]["primary"],
    )

    ax.legend(
        loc="upper right", fontsize=FONT_CONFIGS["legend"],
        frameon=True, fancybox=True, shadow=True,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["text"]["secondary"])
    ax.spines["bottom"].set_color(COLORS["text"]["secondary"])
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_axisbelow(True)
    ax.set_xlim(0, 100)

    # N annotations to the right of each bar
    for i, cluster in enumerate(clusters_sorted):
        total = totals[cluster]
        ax.text(
            102, i, f"(N={total})",
            va="center", fontsize=FONT_CONFIGS["axis_tick"] - 1,
            color=COLORS["text"]["secondary"], fontweight="bold",
        )

    # Percentage labels inside segments (skip when too narrow)
    for i, cluster in enumerate(clusters_sorted):
        left = 0
        for j, quadrant in enumerate(quadrants):
            pct = percentages[cluster][j]
            if pct > 4:
                ax.text(
                    left + pct / 2, i, f"{pct:.1f}%",
                    va="center", ha="center",
                    fontsize=FONT_CONFIGS["axis_tick"] - 2,
                    color="white", fontweight="bold",
                )
            left += pct

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Generate the domain quadrant distribution chart and export data CSV."""
    print("Figure 3E: Generating domain quadrant chart...")
    df = load_data()

    base_dir = Path(__file__).resolve().parent.parent
    output_dir = base_dir / "figs"
    data_dir = output_dir / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Use ONLY AI replacement comparisons (rebased)
    df_ai = get_ai_replacement_only(df)
    df_clean = df_ai.dropna(subset=["perf_binary", "cost_binary"])

    # Classify quadrants per domain
    cluster_quadrants: Dict[str, Dict[str, int]] = {}
    for cluster in df_clean["paper_domain"].unique():
        cluster_data = df_clean[df_clean["paper_domain"] == cluster]
        cluster_quadrants[cluster] = classify_quadrants(cluster_data)

    print(f"  Found {len(cluster_quadrants)} domains, N={len(df_clean)} (AI replacements only)")

    # Print verification values
    for cluster in sorted(cluster_quadrants.keys()):
        quads = cluster_quadrants[cluster]
        total = sum(quads.values())
        ww_pct = quads["superior"] / total * 100 if total > 0 else 0
        ll_pct = quads["inferior"] / total * 100 if total > 0 else 0
        print(f"    {cluster}: N={total}, WW={ww_pct:.1f}%, LL={ll_pct:.1f}%")

    # Generate chart
    save_path = str(output_dir / "fig3e_domain_quadrants.svg")
    create_domain_chart(cluster_quadrants, save_path)

    # Export supporting data CSV
    rows = []
    for cluster, quads in cluster_quadrants.items():
        total = sum(quads.values())
        for q, count in quads.items():
            rows.append({
                "domain": cluster,
                "quadrant": q,
                "count": count,
                "total": total,
                "percentage": count / total * 100 if total > 0 else 0,
            })
    csv_path = str(data_dir / "fig3e_domain_quadrants.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  Exported: {csv_path}")
    print("  Done.")


if __name__ == "__main__":
    main()
