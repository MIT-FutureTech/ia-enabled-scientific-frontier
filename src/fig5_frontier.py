#!/usr/bin/env python3
"""
Figure 5: AI-Enabled Frontier — Mean Vectors
==============================================

A single chart with two bold arrows from the origin (baseline = 1×, 1×):
  • Orange arrow — mean AI vs Traditional Statistics (TS)
  • Purple arrow — mean AI vs Scientific Computing (SC)

Each arrow summarises all quantitative AI-replacement comparisons for
that family.  The origin represents the traditional/SC baseline;
arrow direction and length show how AI shifts performance and cost
on average.

Axes are in log₁₀ space:
    x = relative_perf     (positive → AI is better)
    y = −relative_cost     (positive → AI is cheaper)

Outputs
-------
  paper/figs/fig5_frontier.png
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


# ============================================================================
# CONFIGURATION
# ============================================================================

FONT_SIZES = {"title": 18, "axis_label": 14, "tick": 12, "legend": 12}

# Family accent colours
TS_COLOR = "#f48c06"   # Orange
SC_COLOR = "#6f2dbd"   # Purple


# ============================================================================
# DATA LOADING AND PROCESSING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def rebase_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    """Rebase all comparisons to the AI perspective (AI/TS, AI/SC).

    For rows where AI is already on the left (baseline), keep as-is.
    For rows where AI is on the right (new), flip signs and swap to AI/<family>.

    Only pure replacement comparisons (no "+" in the type) are used.
    Requires both relative_cost and relative_perf to be non-null.
    """
    mask = df["comparison_type"].apply(
        lambda ct: isinstance(ct, str) and "/" in ct and "+" not in ct
    )
    filtered = df[mask].copy()
    filtered = filtered[
        ["paper_id", "comparison_type", "relative_cost", "relative_perf"]
    ].dropna(subset=["relative_cost", "relative_perf"])

    if filtered.empty:
        return pd.DataFrame()

    rebased = []
    for _, row in filtered.iterrows():
        ct = row["comparison_type"]
        if "/" not in ct:
            continue
        left, right = ct.split("/")
        left, right = left.strip(), right.strip()

        if left.lower() == "ai":
            rebased.append({
                "paper_id": row["paper_id"],
                "comparison_type": f"{left}/{right}",
                "relative_cost": row["relative_cost"],
                "relative_perf": row["relative_perf"],
            })
        elif right.lower() == "ai":
            rebased.append({
                "paper_id": row["paper_id"],
                "comparison_type": f"{right}/{left}",
                "relative_cost": -row["relative_cost"],
                "relative_perf": -row["relative_perf"],
            })

    return pd.DataFrame(rebased)


# ============================================================================
# TICK FORMATTERS
# ============================================================================

def format_factor_ticks(ticks: list) -> list[str]:
    """Convert log₁₀ values to human-readable multiplicative factor labels."""
    labels = []
    for t in ticks:
        factor = np.power(10.0, float(t))
        if np.isclose(factor, 1.0):
            labels.append("1x")
        elif abs(factor) >= 1000:
            labels.append(f"{int(factor)}x")
        elif abs(factor) >= 10:
            labels.append(f"{factor:.0f}x")
        elif abs(factor) > 1:
            labels.append(f"{factor:.2f}x")
        elif abs(factor) >= 0.1:
            labels.append(f"{factor:.2f}x")
        else:
            labels.append(f"{factor:.3f}x")
    return labels


def format_y_factor_ticks(ticks: list) -> list[str]:
    """Format y-axis ticks; values < 1 displayed as their reciprocal."""
    labels = []
    for t in ticks:
        factor = np.power(10.0, float(t))
        if np.isclose(factor, 1.0):
            labels.append("1x")
        elif factor < 1.0:
            inv = 1.0 / factor
            if abs(inv) >= 1000:
                labels.append(f"{int(inv)}x")
            elif abs(inv) >= 10:
                labels.append(f"{inv:.0f}x")
            else:
                labels.append(f"{inv:.2f}x")
        else:
            if abs(factor) >= 1000:
                labels.append(f"{int(factor)}x")
            elif abs(factor) >= 10:
                labels.append(f"{factor:.0f}x")
            else:
                labels.append(f"{factor:.2f}x")
    return labels


# ============================================================================
# PLOTTING
# ============================================================================

def setup_axes(ax, xlim: tuple, ylim: tuple) -> None:
    """Configure axes: limits, ticks, gridlines, origin cross-hairs.

    X-axis ticks are placed at 0.05× intervals (e.g. 0.90×, 0.95×, 1×, 1.05×).
    Y-axis ticks are at every order of magnitude (10× cheaper … 100× pricier).
    """
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # X-ticks at 0.05× steps (in log₁₀ space)
    x_vals = [0.85, 0.90, 0.95, 1.0, 1.05]
    x_ticks = [np.log10(v) for v in x_vals
               if xlim[0] - 1e-5 <= np.log10(v) <= xlim[1] + 1e-5]
    x_labels = [f"{v:.2f}x" if v != 1.0 else "1x" for v in x_vals
                if xlim[0] - 1e-5 <= np.log10(v) <= xlim[1] + 1e-5]

    # Y-ticks at each order of magnitude
    y_ticks = [y for y in [-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0] if ylim[0] <= y <= ylim[1]]

    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels(x_labels, fontsize=FONT_SIZES["tick"])
    ax.set_yticklabels(format_y_factor_ticks(y_ticks), fontsize=FONT_SIZES["tick"])

    ax.grid(True, alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(0, color="#888", lw=0.8, alpha=0.5)
    ax.axhline(0, color="#888", lw=0.8, alpha=0.5)

    # Y-axis direction labels
    ax.text(-0.05, 0.97, "\u2191 Cheaper", transform=ax.transAxes,
            fontsize=11, color="#2e7d32", fontweight="bold", ha="right", va="top")
    ax.text(-0.05, 0.03, "\u2193 Pricier", transform=ax.transAxes,
            fontsize=11, color="#c62828", fontweight="bold", ha="right", va="bottom")

    ax.set_xlabel("Relative Performance", fontsize=FONT_SIZES["axis_label"])
    ax.set_ylabel("Relative Computational Cost", fontsize=FONT_SIZES["axis_label"])


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Generate the AI-enabled frontier chart with two mean arrows."""
    print("Figure 5: Generating AI-Enabled Frontier (mean vectors)...")
    df = load_data()
    data = rebase_comparisons(df)

    if data.empty:
        print("  No quantitative data available.")
        return

    # Tight axis limits matching the reference chart
    #   X: ~0.85× to ~1.07×  (log₁₀ space)
    #   Y: 100× pricier to 10× cheaper  (log₁₀ space: −2.3 to 1.3)
    xlim = (np.log10(0.84), np.log10(1.07))
    ylim = (-np.log10(700), 1.3)

    fig, ax = plt.subplots(figsize=(12, 8))
    setup_axes(ax, xlim, ylim)

    # Draw one mean arrow per family
    handles = []
    for target, color, label in [
        ("AI/TS", TS_COLOR, "AI vs Traditional Statistics (TS)"),
        ("AI/SC", SC_COLOR, "AI vs Scientific Computing (SC)"),
    ]:
        comp = data[data["comparison_type"] == target]
        if comp.empty:
            continue

        mean_perf = comp["relative_perf"].mean()
        mean_cost = -comp["relative_cost"].mean()
        n = len(comp)

        # Bold mean arrow from origin (AI = 1×, 1×)
        ax.annotate(
            "", xy=(mean_perf, mean_cost), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", lw=4.0, color=color, alpha=0.85),
        )

        # Arrow-tip label (family name)
        ax.annotate(
            label.split("(")[1].rstrip(")"),
            xy=(mean_perf, mean_cost),
            xytext=(8, -12), textcoords="offset points",
            fontsize=11, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
        )

        handles.append(mlines.Line2D(
            [], [], color=color, lw=4.0, label=f"{label} (N={n})",
        ))

    # "AI" label at the origin
    ax.plot(0, 0, "o", color="#4a90d9", markersize=10, zorder=6)
    ax.text(0.003, 0.08, "AI", fontsize=13, fontweight="bold", color="#4a90d9",
            ha="left", va="bottom")

    ax.set_title(
        "AI-Enabled Frontier",
        fontsize=FONT_SIZES["title"], fontweight="bold", pad=20,
    )

    # Centred legend at the top
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02),
        ncol=len(handles), fontsize=FONT_SIZES["legend"],
        frameon=True, fancybox=True, shadow=True,
    )

    plt.tight_layout()

    out_dir = Path(__file__).resolve().parent.parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fig5_frontier.png"

    fig.savefig(str(out_path), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
