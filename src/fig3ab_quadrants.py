#!/usr/bin/env python3
"""
Figure 3A–B: Quadrant Distribution — Stacked Bar Charts
========================================================

For each comparison family (TS/AI, SC/AI), shows a single horizontal
stacked bar that decomposes AI-replacement outcomes into four quadrants:

  1. Win-Win (superior)                : AI ≥ perf,  AI ≤ cost
  2. Performance-Prioritization        : AI > perf,  AI > cost
  3. Efficiency-Prioritization         : AI < perf,  AI ≤ cost
  4. Lose-Lose (inferior)              : AI ≤ perf,  AI > cost

Binary encoding
    perf_binary : +1 = AI better,  0 = tie,  -1 = AI worse
    cost_binary : +1 = AI costlier, 0 = tie, -1 = AI cheaper

Data
    AI/TS → TS/AI  (flip signs for AI/TS rows)
    AI/SC → SC/AI  (flip signs for AI/SC rows)
    Augmentation types ("+") are excluded.

Outputs
-------
  paper/figs/fig3a_ts_ai_stack.svg
  paper/figs/fig3b_sc_ai_stack.svg
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# CONSTANTS
# ============================================================================

# Internal keys in the order they appear in the stacked bar
QUADRANT_ORDER = ["superior", "high_performance", "cost_efficient", "inferior"]

# Human-readable labels for the legend
QUADRANT_LABELS = {
    "superior": "Win-Win",
    "high_performance": "Performance-Prioritization",
    "cost_efficient": "Efficiency-Prioritization",
    "inferior": "Lose-Lose",
}

# Color palette for each quadrant
QUADRANT_COLORS = {
    "superior": "#4CAF50",        # Green
    "high_performance": "#FF7043", # Orange
    "cost_efficient": "#2196F3",   # Blue
    "inferior": "#9E9E9E",         # Grey
}


# ============================================================================
# DATA LOADING AND PROCESSING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def normalize_comparison_types(df: pd.DataFrame) -> pd.DataFrame:
    """Rebase comparison types so baseline is always TS or SC.

    AI/TS → TS/AI  (flip perf_binary and cost_binary signs)
    AI/SC → SC/AI  (flip perf_binary and cost_binary signs)
    All other rows keep their original signs.
    """
    df = df.copy()
    df["perf_binary_norm"] = df["perf_binary"]
    df["cost_binary_norm"] = df["cost_binary"]

    for idx, row in df.iterrows():
        ct = str(row["comparison_type"])

        if ct in ["TS/AI", "AI/TS"]:
            df.at[idx, "comparison_type"] = "TS/AI"
            if ct == "AI/TS":
                df.at[idx, "perf_binary_norm"] = -df.at[idx, "perf_binary"]
                df.at[idx, "cost_binary_norm"] = -df.at[idx, "cost_binary"]

        elif ct in ["SC/AI", "AI/SC"]:
            df.at[idx, "comparison_type"] = "SC/AI"
            if ct == "AI/SC":
                df.at[idx, "perf_binary_norm"] = -df.at[idx, "perf_binary"]
                df.at[idx, "cost_binary_norm"] = -df.at[idx, "cost_binary"]

    # Replace originals with normalised columns
    df["perf_binary"] = df["perf_binary_norm"]
    df["cost_binary"] = df["cost_binary_norm"]
    df = df.drop(["perf_binary_norm", "cost_binary_norm"], axis=1)
    return df


def classify_quadrants(df: pd.DataFrame) -> dict:
    """Classify each comparison into one of four performance-cost quadrants.

    Returns a dict  ``{quadrant_key: count}``.
    """
    counters = {q: 0 for q in QUADRANT_ORDER}

    for _, row in df.iterrows():
        perf, cost = row["perf_binary"], row["cost_binary"]
        if pd.isna(perf) or pd.isna(cost):
            continue
        perf, cost = int(perf), int(cost)

        # Win-Win: AI better/same perf AND AI cheaper/same cost
        if (perf == 1 and cost in [-1, 0]) or (perf == 0 and cost == -1) or (perf == 0 and cost == 0):
            counters["superior"] += 1
        # Performance-Prioritization: AI better perf BUT costlier
        elif perf == 1 and cost == 1:
            counters["high_performance"] += 1
        # Efficiency-Prioritization: AI worse perf BUT cheaper/same cost
        elif perf == -1 and cost in [-1, 0]:
            counters["cost_efficient"] += 1
        # Lose-Lose: AI worse/same perf AND costlier
        elif (perf == -1 and cost == 1) or (perf == 0 and cost == 1):
            counters["inferior"] += 1

    return counters


# ============================================================================
# CHART GENERATION
# ============================================================================

def create_horizontal_stack_chart(
    comparison_type: str, quadrants: dict, save_path: str
) -> None:
    """Render a single horizontal stacked bar for one comparison type."""
    values = [quadrants.get(q, 0) for q in QUADRANT_ORDER]
    total = sum(values)
    percentages = [v / total * 100 if total > 0 else 0 for v in values]

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor("#FAFBFC")
    ax.set_facecolor("#FAFBFC")

    y_pos = 0
    bar_width = 0.6
    colors = [QUADRANT_COLORS[q] for q in QUADRANT_ORDER]

    # Build the stacked bar segment by segment
    left = 0
    for i, quadrant in enumerate(QUADRANT_ORDER):
        pct = percentages[i]
        if pct > 0:
            ax.barh(
                y_pos, pct, bar_width, left=left,
                color=colors[i], alpha=0.85,
                edgecolor="white", linewidth=1.5,
                label=QUADRANT_LABELS[quadrant],
            )
            left += pct

    ax.set_yticks([y_pos])
    ax.set_yticklabels([comparison_type], fontsize=14, fontweight="bold", color="#1A202C")
    ax.set_xlabel("Percentage (%)", fontsize=18, fontweight="bold", color="#1A202C")
    ax.set_title(
        f"Quadrant Distribution \u2013 {comparison_type}",
        fontsize=24, fontweight="bold", color="#1A202C", pad=20,
    )

    ax.legend(loc="upper right", fontsize=12, frameon=True, fancybox=True, shadow=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4A5568")
    ax.spines["bottom"].set_color("#4A5568")
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_axisbelow(True)
    ax.set_xlim(0, 100)

    # Total N annotation to the right
    ax.text(
        102, y_pos, f"(N={total})",
        va="center", fontsize=13, color="#4A5568", fontweight="bold",
    )

    # Percentage labels inside segments (skip very narrow ones)
    left = 0
    for i, quadrant in enumerate(QUADRANT_ORDER):
        pct = percentages[i]
        if pct > 4:
            ax.text(
                left + pct / 2, y_pos, f"{pct:.1f}%",
                va="center", ha="center", fontsize=12,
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
    """Generate quadrant stacked bar charts for TS/AI and SC/AI."""
    output_dir = Path(__file__).resolve().parent.parent / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Figure 3A-B: Generating quadrant stacked bar charts...")
    df = load_data()
    df_norm = normalize_comparison_types(df)
    df_clean = df_norm.dropna(subset=["perf_binary", "cost_binary"])

    # ---- Fig 3A: TS/AI (N ≈ 825) ----
    ts_data = df_clean[df_clean["comparison_type"] == "TS/AI"]
    if not ts_data.empty:
        ts_quads = classify_quadrants(ts_data)
        create_horizontal_stack_chart("TS/AI", ts_quads, str(output_dir / "fig3a_ts_ai_stack.svg"))
        total = sum(ts_quads.values())
        print(f"  TS/AI: {ts_quads} (total={total})")
        for q in QUADRANT_ORDER:
            pct = ts_quads[q] / total * 100
            print(f"    {QUADRANT_LABELS[q]}: {ts_quads[q]} ({pct:.1f}%)")

    # ---- Fig 3B: SC/AI (N ≈ 297) ----
    sc_data = df_clean[df_clean["comparison_type"] == "SC/AI"]
    if not sc_data.empty:
        sc_quads = classify_quadrants(sc_data)
        create_horizontal_stack_chart("SC/AI", sc_quads, str(output_dir / "fig3b_sc_ai_stack.svg"))
        total = sum(sc_quads.values())
        print(f"  SC/AI: {sc_quads} (total={total})")
        for q in QUADRANT_ORDER:
            pct = sc_quads[q] / total * 100
            print(f"    {QUADRANT_LABELS[q]}: {sc_quads[q]} ({pct:.1f}%)")

    print("  Done.")


if __name__ == "__main__":
    main()
