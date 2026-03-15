#!/usr/bin/env python3
"""
Figure 3C–D: Radial / Starburst Scatter Charts
================================================

For each comparison family (TS/AI, SC/AI) plot every individual comparison
as a thin vector (arrow) from the origin, with a single thick vector
showing the overall mean.

Axes are in log₁₀ space
    x = relative_perf   (positive → AI is better)
    y = −relative_cost   (positive → AI is cheaper)

Rebasing
    TS/AI : kept as-is
    AI/TS : flipped (negate both relative_perf and relative_cost)
    SC/AI : kept as-is
    AI/SC : flipped

Only "pure replacement" comparisons are used (rows with "+" in the
comparison_type are excluded).

Outputs
-------
  paper/figs/fig3c_radial_TS.png
  paper/figs/fig3d_radial_SC.png
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator


# ============================================================================
# CONFIGURATION
# ============================================================================

# Pastel quadrant background colors (RGBA)
QUADRANT_COLORS = {
    "tl": (214 / 255, 233 / 255, 198 / 255, 0.4),   # Top-left  (better perf, cheaper)
    "tr": (252 / 255, 243 / 255, 207 / 255, 0.4),   # Top-right (better perf, costlier)
    "bl": (205 / 255, 219 / 255, 238 / 255, 0.4),   # Bot-left  (worse perf, cheaper)
    "br": (255 / 255, 220 / 255, 220 / 255, 0.4),   # Bot-right (worse perf, costlier)
}

FONT_SIZES = {"tick": 40}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def rebase_comparisons(
    df: pd.DataFrame,
    base: str,
    domain: str,
    scope: Literal["replacement", "hybrid"],
) -> pd.DataFrame:
    """Rebase comparisons to a specified baseline family.

    Parameters
    ----------
    base   : Target baseline (e.g. ``"TS"`` or ``"SC"``).
    domain : ``"All Domains"`` or a specific domain string.
    scope  : ``"replacement"`` excludes augmentation rows (no "+").
    """
    # Domain filter
    if domain == "All Domains":
        filtered = df.copy()
    else:
        filtered = df[
            (df["paper_domain"] == domain) | (df["paper_granular_domain"] == domain)
        ].copy()

    if filtered.empty:
        return pd.DataFrame()

    # Scope filter: replacement = no "+" in comparison_type
    if scope == "replacement":
        mask = filtered["comparison_type"].apply(
            lambda ct: isinstance(ct, str) and "/" in ct and "+" not in ct
        )
    else:
        mask = filtered["comparison_type"].apply(
            lambda ct: isinstance(ct, str) and "/" in ct and any("+" in s for s in ct.split("/"))
        )

    filtered = filtered[mask]
    if filtered.empty:
        return pd.DataFrame()

    filtered = filtered[["paper_id", "comparison_type", "relative_cost", "relative_perf"]].dropna()
    if filtered.empty:
        return pd.DataFrame()

    # Rebase: ensure *base* is always on the left (baseline) side
    rebased = []
    base_lower = base.lower()

    for _, row in filtered.iterrows():
        ct = row["comparison_type"]
        if "/" not in ct:
            continue
        left, right = ct.split("/")
        left, right = left.strip(), right.strip()

        if left.lower() == base_lower:
            rebased.append({
                "paper_id": row["paper_id"],
                "comparison_type": f"{left}/{right}",
                "relative_cost": row["relative_cost"],
                "relative_perf": row["relative_perf"],
            })
        elif right.lower() == base_lower:
            # Flip signs when reversing direction
            rebased.append({
                "paper_id": row["paper_id"],
                "comparison_type": f"{right}/{left}",
                "relative_cost": -row["relative_cost"],
                "relative_perf": -row["relative_perf"],
            })

    return pd.DataFrame(rebased)


# ============================================================================
# PLOTTING UTILITIES
# ============================================================================

def draw_background(ax, xlim: tuple, ylim: tuple) -> None:
    """Draw pastel quadrant rectangles, gridlines, and axis cross-hairs."""
    x0, x1 = xlim
    y0, y1 = ylim

    # Top-left quadrant (better perf, cheaper)
    if x1 > 0 and y1 > 0:
        ax.add_patch(Rectangle(
            (max(0, x0), max(0, y0)),
            x1 - max(0, x0), y1 - max(0, y0),
            facecolor=QUADRANT_COLORS["tl"], edgecolor="none", zorder=0,
        ))
    # Bottom-left (worse perf, cheaper)
    if x0 < 0 and y1 > 0:
        ax.add_patch(Rectangle(
            (x0, max(0, y0)),
            min(0, x1) - x0, y1 - max(0, y0),
            facecolor=QUADRANT_COLORS["bl"], edgecolor="none", zorder=0,
        ))
    # Top-right (better perf, costlier)
    if x1 > 0 and y0 < 0:
        ax.add_patch(Rectangle(
            (max(0, x0), y0),
            x1 - max(0, x0), min(0, y1) - y0,
            facecolor=QUADRANT_COLORS["tr"], edgecolor="none", zorder=0,
        ))
    # Bottom-right (worse perf, costlier)
    if x0 < 0 and y0 < 0:
        ax.add_patch(Rectangle(
            (x0, y0),
            min(0, x1) - x0, min(0, y1) - y0,
            facecolor=QUADRANT_COLORS["br"], edgecolor="none", zorder=0,
        ))

    ax.grid(True, which="major", linestyle="--", linewidth=0.8, alpha=0.3, color="#888", zorder=0.2)
    ax.axvline(0, color="#888", lw=1.2, zorder=0.3)
    ax.axhline(0, color="#888", lw=1.2, zorder=0.3)


def draw_broken_arrow(ax, start, end, xlim, ylim, color, lw=1.0, alpha=0.15):
    """Draw an arrow that clips at axis limits to avoid overflowing the plot."""
    x0, y0 = start
    x1, y1 = end

    # If endpoint is inside the plot: draw normally
    if (xlim[0] <= x1 <= xlim[1]) and (ylim[0] <= y1 <= ylim[1]):
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", lw=lw, color=color, alpha=alpha),
        )
        return

    # Clip the arrow at the first boundary crossing
    t_candidates = []
    if x1 != 0:
        t_candidates += [xlim[0] / x1, xlim[1] / x1]
    if y1 != 0:
        t_candidates += [ylim[0] / y1, ylim[1] / y1]

    valid_t = [t for t in t_candidates if 0 < t < 1]
    if valid_t:
        t_clip = min(valid_t)
        clipped_end = (x0 + t_clip * x1, y0 + t_clip * y1)
        ax.annotate(
            "", xy=clipped_end, xytext=start,
            arrowprops=dict(arrowstyle="->", lw=lw, color=color, alpha=alpha),
        )
    else:
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", lw=lw, color=color, alpha=alpha),
        )


# ---- Tick formatting (log₁₀ → multiplicative factor) ----------------------

def format_factor_ticks(ticks):
    """Convert log₁₀ tick values to human-readable factor strings (e.g. '2x')."""
    labels = []
    for t in ticks:
        factor = np.power(10.0, float(t))
        if np.isclose(factor, 1.0):
            labels.append("1x")
        elif abs(factor) >= 1000:
            labels.append(f"{int(factor)}x")
        elif abs(factor) >= 10:
            labels.append(f"{factor:.0f}x")
        elif abs(factor) >= 1:
            labels.append(f"{factor:.1f}x")
        elif abs(factor) >= 0.1:
            labels.append(f"{factor:.1f}x")
        elif abs(factor) >= 0.01:
            labels.append(f"{factor:.2f}x")
        else:
            labels.append(f"{factor:.3f}x")
    return labels


def format_y_factor_ticks(ticks):
    """Format y-axis ticks; values < 1 are shown as inverted (e.g. 0.01 → '100x')."""
    labels = []
    for t in ticks:
        factor = np.power(10.0, float(t))
        if np.isclose(factor, 1.0):
            labels.append("1x")
        elif factor < 1.0:
            inverted = 1.0 / factor
            if abs(inverted) >= 1000:
                labels.append(f"{int(inverted)}x")
            elif abs(inverted) >= 10:
                labels.append(f"{inverted:.0f}x")
            else:
                labels.append(f"{inverted:.1f}x")
        else:
            if abs(factor) >= 1000:
                labels.append(f"{int(factor)}x")
            elif abs(factor) >= 10:
                labels.append(f"{factor:.0f}x")
            else:
                labels.append(f"{factor:.1f}x")
    return labels


# ============================================================================
# MAIN CHART GENERATION
# ============================================================================

def generate_radial_chart(
    domain: str = "All Domains",
    base: str = "AI",
    comparison: str = "AI/TS",
    save_path: str | None = None,
):
    """Generate a radial/starburst chart for one comparison family.

    Individual comparisons are drawn as thin transparent arrows from the
    origin; the mean vector is drawn as a thick, opaque arrow.
    """
    df = load_data()

    # Determine target comparison type after rebasing
    if comparison == "AI/TS":
        data = rebase_comparisons(df, "TS", domain, "replacement")
        target_comparison = "TS/AI"
    elif comparison == "AI/SC":
        data = rebase_comparisons(df, "SC", domain, "replacement")
        target_comparison = "SC/AI"
    else:
        data = rebase_comparisons(df, base, domain, "replacement")
        target_comparison = comparison

    if data.empty:
        return None

    comp_data = data[data["comparison_type"] == target_comparison]
    if comp_data.empty:
        return None

    # Aggregate mean vector
    mean_perf = comp_data["relative_perf"].mean()
    mean_cost = -comp_data["relative_cost"].mean()

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(10, 10))
    xlim = (-0.4, 0.4)
    ylim = (-2.7, 2.7)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    draw_background(ax, xlim, ylim)

    color = "#f48c06" if target_comparison == "TS/AI" else "#6f2dbd"

    # Individual arrows (thin, semi-transparent)
    for _, row in comp_data.iterrows():
        x = row["relative_perf"]
        y = -row["relative_cost"]
        draw_broken_arrow(ax, (0, 0), (x, y), xlim, ylim, color, lw=1.3, alpha=0.22)

    # Mean arrow (thick, opaque)
    draw_broken_arrow(ax, (0, 0), (mean_perf, mean_cost), xlim, ylim, color, lw=9.0, alpha=0.95)

    # Tick setup
    xticks = [x for x in [-0.301, 0.000, 0.301, 0.699, 1.0] if xlim[0] <= x <= xlim[1]]
    yticks = [y for y in [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5] if ylim[0] <= y <= ylim[1]]

    ax.set_xticks(xticks)
    ax.set_xticklabels(format_factor_ticks(xticks), fontsize=FONT_SIZES["tick"])
    ax.set_yticks(yticks)
    ax.set_yticklabels(format_y_factor_ticks(yticks), fontsize=FONT_SIZES["tick"])
    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.yaxis.set_major_locator(FixedLocator(yticks))

    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.subplots_adjust(top=1.0, bottom=0.0, left=0.0, right=1.0)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {save_path}")

    return fig


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Generate radial charts for AI/TS and AI/SC."""
    output_dir = Path(__file__).resolve().parent.parent / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Figure 3C-D: Generating radial/scatter charts...")

    # Fig 3C — TS baseline, quantitative perf & cost subset
    fig_ts = generate_radial_chart(
        "All Domains", "AI", "AI/TS",
        str(output_dir / "fig3c_radial_TS.png"),
    )
    if fig_ts:
        plt.close(fig_ts)

    # Fig 3D — SC baseline, quantitative perf & cost subset
    fig_sc = generate_radial_chart(
        "All Domains", "AI", "AI/SC",
        str(output_dir / "fig3d_radial_SC.png"),
    )
    if fig_sc:
        plt.close(fig_sc)

    print("  Done.")


if __name__ == "__main__":
    main()
