#!/usr/bin/env python3
"""
Figure 4A–B: Temporal Windows Charts
======================================

Shows how AI-replacement outcomes have evolved over four time windows:
    pre-2012  |  2012–2015  |  2016–2019  |  2020–<max_year>

Each figure is a two-panel stack:
  Top panel    — Stacked bars showing quadrant percentages per window.
  Bottom panel — Simple bar chart of raw comparison counts per window.

The quadrant colours match Fig 3:
    Green  — Higher Perf., Lower Cost
    Orange — Higher Perf., Higher Cost
    Blue   — Lower Perf., Lower Cost
    Red    — Lower Perf., Higher Cost

Outputs
-------
  paper/figs/fig4a_temporal_TS.png  + paper/figs/data/fig4a_temporal_TS_data.csv
  paper/figs/fig4b_temporal_SC.png  + paper/figs/data/fig4b_temporal_SC_data.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================================
# CONFIGURATION
# ============================================================================

FONT_SIZES = {"title": 18, "axis_label": 14, "tick": 12, "legend": 11}

# Family accent colours (used for the count bars in the lower panel)
COLORS = {"TS": "#f48c06", "SC": "#6f2dbd"}

# Quadrant colours (stacked bars in the upper panel)
QUADRANT_COLORS = {
    "Higher Perf., Lower Cost": "#2ca02c",   # Green
    "Higher Perf., Higher Cost": "#ff7f0e",   # Orange
    "Lower Perf., Lower Cost": "#1f77b4",     # Blue
    "Lower Perf., Higher Cost": "#d62728",    # Red
}

# Display order: from worst (red) at the bottom to best (green) on top
QUADRANT_ORDER = [
    "Lower Perf., Higher Cost",
    "Lower Perf., Lower Cost",
    "Higher Perf., Higher Cost",
    "Higher Perf., Lower Cost",
]


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def rebase_to_ai_new_binary(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rebase comparisons so *target* (TS or SC) is baseline and AI is new.

    Only pure replacement comparisons (no "+" in the type string) are kept.
    For AI/TS → flip signs of perf_binary and cost_binary.
    """
    rows = []
    replacement = df[df["comparison_type"].apply(
        lambda ct: isinstance(ct, str) and "/" in ct and "+" not in ct
    )].copy()

    for _, row in replacement.iterrows():
        ct = str(row["comparison_type"])
        if "/" not in ct:
            continue
        left, right = ct.split("/")
        left, right = left.strip(), right.strip()

        if target == "TS":
            if left == "TS" and ("AI" in right):
                rows.append({
                    "paper_year": row["paper_year"],
                    "comparison_target": "TS",
                    "perf_binary": row["perf_binary"],
                    "cost_binary": row["cost_binary"],
                    "paper_id": row["paper_id"],
                })
            elif right == "TS" and ("AI" in left):
                rows.append({
                    "paper_year": row["paper_year"],
                    "comparison_target": "TS",
                    "perf_binary": -row["perf_binary"] if not pd.isna(row["perf_binary"]) else pd.NA,
                    "cost_binary": -row["cost_binary"] if not pd.isna(row["cost_binary"]) else pd.NA,
                    "paper_id": row["paper_id"],
                })
        elif target == "SC":
            if left == "SC" and ("AI" in right):
                rows.append({
                    "paper_year": row["paper_year"],
                    "comparison_target": "SC",
                    "perf_binary": row["perf_binary"],
                    "cost_binary": row["cost_binary"],
                    "paper_id": row["paper_id"],
                })
            elif right == "SC" and ("AI" in left):
                rows.append({
                    "paper_year": row["paper_year"],
                    "comparison_target": "SC",
                    "perf_binary": -row["perf_binary"] if not pd.isna(row["perf_binary"]) else pd.NA,
                    "cost_binary": -row["cost_binary"] if not pd.isna(row["cost_binary"]) else pd.NA,
                    "paper_id": row["paper_id"],
                })

    return pd.DataFrame(rows)


def get_quadrant_binary(row) -> str | None:
    """Map a single binary row to its human-readable quadrant label."""
    perf = row["perf_binary"]
    cost = row["cost_binary"]
    if pd.isna(perf) or pd.isna(cost):
        return None
    perf, cost = int(perf), int(cost)

    # +1 perf = AI better; +1 cost = AI costlier
    if (perf == 1 and cost in [-1, 0]) or (perf == 0 and cost == -1) or (perf == 0 and cost == 0):
        return "Higher Perf., Lower Cost"
    elif perf == 1 and cost == 1:
        return "Higher Perf., Higher Cost"
    elif perf == -1 and cost in [-1, 0]:
        return "Lower Perf., Lower Cost"
    elif (perf == -1 and cost == 1) or (perf == 0 and cost == 1):
        return "Lower Perf., Higher Cost"
    return None


def create_pre2012_windows(years: pd.Series, max_year: int) -> pd.Series:
    """Bin publication years into four temporal windows."""
    def label_for_year(y):
        if pd.isna(y):
            return pd.NA
        y = int(y)
        if y <= 2011:
            return "pre-2012"
        if 2012 <= y <= 2015:
            return "2012-2015"
        if 2016 <= y <= 2019:
            return "2016-2019"
        return f"2020-{max_year}"
    return years.map(label_for_year)


# ============================================================================
# PLOTTING
# ============================================================================

def plot_temporal_windows(
    df: pd.DataFrame, target: str, out_path: Path, min_year: int, max_year: int
) -> None:
    """Render a two-panel temporal chart for one comparison family.

    Parameters
    ----------
    target   : ``"TS"`` or ``"SC"``
    out_path : Full path for the saved PNG.
    """
    target_data = rebase_to_ai_new_binary(df, target)
    if len(target_data) == 0:
        print(f"  No data for temporal windows ({target})")
        return

    target_data_valid = target_data.dropna(subset=["perf_binary", "cost_binary"]).copy()
    target_data_with_year = target_data.dropna(subset=["paper_year"]).copy()

    if len(target_data_valid) == 0:
        return

    all_windows = ["pre-2012", "2012-2015", "2016-2019", f"2020-{max_year}"]

    # Assign time window labels
    target_data_valid.loc[:, "window"] = create_pre2012_windows(
        target_data_valid["paper_year"], max_year,
    )
    target_data_valid = target_data_valid.dropna(subset=["window"])
    target_data_valid.loc[:, "quadrant"] = target_data_valid.apply(get_quadrant_binary, axis=1)
    target_data_clean = target_data_valid.dropna(subset=["quadrant"])

    # Build quadrant × window crosstab
    if len(target_data_clean) > 0:
        quad_counts = target_data_clean.groupby(["window", "quadrant"]).size().unstack(fill_value=0)
    else:
        quad_counts = pd.DataFrame(index=all_windows, columns=QUADRANT_ORDER).fillna(0)

    quad_counts = quad_counts.reindex(all_windows, fill_value=0)
    for q in QUADRANT_ORDER:
        if q not in quad_counts.columns:
            quad_counts[q] = 0

    row_sums = quad_counts.sum(axis=1)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    quad_pct = quad_counts.div(row_sums, axis=0) * 100

    # Count total comparisons per window (including those missing binary data)
    target_data_with_year.loc[:, "window"] = create_pre2012_windows(
        target_data_with_year["paper_year"], max_year,
    )
    target_data_with_year = target_data_with_year.dropna(subset=["window"])

    window_counts = (
        target_data_with_year.groupby("window").size()
        if len(target_data_with_year) > 0
        else pd.Series(dtype=int)
    )
    window_counts = window_counts.reindex(all_windows, fill_value=0)

    quad_pct = quad_pct.reindex(all_windows)
    window_counts = window_counts.reindex(all_windows)

    # Verification log
    last_window = f"2020-{max_year}"
    last_n = window_counts.get(last_window, 0)
    print(f"  {target} temporal: total={len(target_data)}, {last_window} n={last_n}")

    # ---- Create two-panel figure ----
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 13), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.5},
    )

    plt.style.use("default")

    color = COLORS[target]
    windows = quad_pct.index.values
    n_bars = len(windows)
    x_pos = np.arange(n_bars)
    bar_width = 0.7
    spacing = 0.15
    x_positions = x_pos * (1 + spacing)

    # ---- Upper panel: quadrant percentages ----
    bottom = np.zeros(n_bars)
    for q in QUADRANT_ORDER:
        values = quad_pct[q].values
        ax1.bar(
            x_positions, values, bar_width, bottom=bottom,
            label=q, color=QUADRANT_COLORS[q], alpha=0.9,
            edgecolor="white", linewidth=1.5, zorder=3,
        )

        # In-bar percentage labels
        for i, v in enumerate(values):
            if v >= 5.0:
                y_pos_lbl = bottom[i] + v / 2
                text_color = "white" if v > 20 else "#333333"
                bbox_props = (
                    dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="none")
                    if v <= 20 else {}
                )
                ax1.text(
                    x_positions[i], y_pos_lbl, f"{v:.1f}%",
                    ha="center", va="center",
                    color=text_color, fontsize=11, fontweight="bold",
                    bbox=bbox_props,
                )
        bottom += values

    ax1.set_ylim(0, 100)
    legend_handles, _ = ax1.get_legend_handles_labels()
    ax1.legend(
        handles=legend_handles[::-1],
        labels=[q for q in QUADRANT_ORDER[::-1]],
        bbox_to_anchor=(1.02, 1), loc="upper left",
        ncol=1, frameon=True, fontsize=FONT_SIZES["legend"] + 1,
        fancybox=True, shadow=True, framealpha=0.95,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.3, color="gray", linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax1.spines[spine].set_color("#bdc3c7")
        ax1.spines[spine].set_linewidth(1.2)

    # ---- Lower panel: raw counts ----
    values = window_counts.values
    bars = ax2.bar(
        x_positions, values, bar_width, color=color, alpha=0.9,
        edgecolor="white", linewidth=1.5, zorder=3,
    )

    for i, (bar, v) in enumerate(zip(bars, values)):
        if v > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2, v, f"{int(v)}",
                ha="center", va="bottom",
                fontsize=12, fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.3", facecolor="white",
                    alpha=0.9, edgecolor=color, linewidth=1.5,
                ),
            )

    ax2.set_xticks(x_positions)
    ax2.set_xticklabels(windows, rotation=45, ha="right", fontsize=FONT_SIZES["tick"])
    ax2.grid(axis="y", linestyle="--", alpha=0.3, color="gray", linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax2.spines[spine].set_color("#bdc3c7")
        ax2.spines[spine].set_linewidth(1.2)

    plt.subplots_adjust(bottom=0.15, hspace=0.5, top=0.95, left=0.08, right=0.88)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"  Saved: {out_path}")

    # ---- Export supporting CSV to figs/data/ ----
    data_dir = out_path.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data_out_path = data_dir / f"{out_path.stem}_data.csv"
    export_data = pd.DataFrame({
        "Time_Window": windows,
        "Total_Comparisons": values,
        "Higher_Perf_Lower_Cost_Pct": quad_pct["Higher Perf., Lower Cost"].values,
        "Higher_Perf_Higher_Cost_Pct": quad_pct["Higher Perf., Higher Cost"].values,
        "Lower_Perf_Lower_Cost_Pct": quad_pct["Lower Perf., Lower Cost"].values,
        "Lower_Perf_Higher_Cost_Pct": quad_pct["Lower Perf., Higher Cost"].values,
    })
    export_data.to_csv(data_out_path, index=False)
    print(f"  Exported: {data_out_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Generate temporal window charts for TS and SC."""
    print("Figure 4A-B: Generating temporal windows charts...")
    df = load_data()

    # Determine year range from the combined data
    ts_data = rebase_to_ai_new_binary(df, "TS")
    sc_data = rebase_to_ai_new_binary(df, "SC")
    all_years = pd.concat([ts_data["paper_year"], sc_data["paper_year"]]).dropna()
    min_year = int(all_years.min())
    max_year = int(all_years.max())

    out_dir = Path(__file__).resolve().parent.parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    for target in ["TS", "SC"]:
        suffix = "a" if target == "TS" else "b"
        out_path = out_dir / f"fig4{suffix}_temporal_{target}.png"
        plot_temporal_windows(df, target, out_path, min_year, max_year)

    print("  Done.")


if __name__ == "__main__":
    main()
