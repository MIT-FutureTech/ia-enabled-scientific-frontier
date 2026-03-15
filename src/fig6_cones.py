#!/usr/bin/env python3
"""
Figure 6: Expanding Cones of Possibility
==========================================

Generates a Pareto-style vector chart illustrating the "efficiency
frontier" concept:

  • Two bold arrows from the origin represent the mean AI-replacement
    vectors for AI/TS and AI/SC (rebased so AI is the baseline).

  • At the origin and at each arrow tip, a translucent "cone" (polygon
    fan) is drawn from within-family comparisons (AI/AI, TS/TS, SC/SC),
    showing the range of natural variation within each method family.

Together, the arrows show "how far AI takes you" and the cones show
"how much further you could still go by optimising within the family".

Axes are in log₁₀ space:
    x = relative_perf     (positive → new method is better)
    y = −relative_cost     (positive → new method is cheaper)

Outputs
-------
  paper/figs/fig6_cones.png
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


# ============================================================================
# CONFIGURATION
# ============================================================================

FONT_SIZES = {"tick": 24}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def rebase_comparisons(
    df: pd.DataFrame, base: str, domain: str, scope: str
) -> pd.DataFrame:
    """Rebase comparisons to a given baseline family.

    Parameters
    ----------
    base   : e.g. ``"AI"``
    domain : ``"All Domains"`` or a specific domain.
    scope  : ``"replacement"`` (no "+") or ``"hybrid"`` (with "+").
    """
    if domain == "All Domains":
        filtered = df.copy()
    else:
        filtered = df[
            (df["paper_domain"] == domain) | (df["paper_granular_domain"] == domain)
        ].copy()

    if filtered.empty:
        return pd.DataFrame()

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
    """Convert log₁₀ values to multiplicative factor labels."""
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
        else:
            formatted = f"{factor:.2f}x" if abs(factor) >= 0.1 else f"{factor:.3f}x"
            formatted = re.sub(r"(\d+)\.(\d*?)0+x$", r"\1.\2x", formatted)
            formatted = formatted.replace(".x", "x")
            labels.append(formatted)
    return labels


def format_y_factor_ticks(ticks: list) -> list[str]:
    """Format y-axis ticks; values < 1 displayed as reciprocals."""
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
                formatted = f"{inverted:.2f}x"
                formatted = re.sub(r"(\d+)\.(\d*?)0+x$", r"\1.\2x", formatted)
                formatted = formatted.replace(".x", "x")
                labels.append(formatted)
        else:
            if abs(factor) >= 1000:
                labels.append(f"{int(factor)}x")
            elif abs(factor) >= 10:
                labels.append(f"{factor:.0f}x")
            else:
                formatted = f"{factor:.2f}x"
                formatted = re.sub(r"(\d+)\.(\d*?)0+x$", r"\1.\2x", formatted)
                formatted = formatted.replace(".x", "x")
                labels.append(formatted)
    return labels


# ============================================================================
# QUADRANT VECTOR HELPERS
# ============================================================================

def classify_to_quadrants(data_df: pd.DataFrame) -> dict:
    """Classify points into four performance-cost quadrants.

    Returns  ``{quadrant_name: [(x, y), ...]}``
    """
    quadrants = {
        "Q1 (top-right)": [],   # Better + cheaper
        "Q2 (top-left)": [],    # Worse  + cheaper
        "Q3 (bottom-left)": [], # Worse  + costlier
        "Q4 (bottom-right)": [],# Better + costlier
    }
    for _, row in data_df.iterrows():
        x = row["relative_perf"]
        y = -row["relative_cost"]
        if x >= 0 and y >= 0:
            quadrants["Q1 (top-right)"].append((x, y))
        elif x < 0 and y >= 0:
            quadrants["Q2 (top-left)"].append((x, y))
        elif x < 0 and y < 0:
            quadrants["Q3 (bottom-left)"].append((x, y))
        else:
            quadrants["Q4 (bottom-right)"].append((x, y))
    return quadrants


def draw_quadrant_fan(ax, origin: tuple, quadrants: dict, color: str,
                      draw_quads: list | None = None) -> dict:
    """Draw mean quadrant vectors and a shading polygon from *origin*.

    Returns a dict of ``{quadrant_name: (tip_x, tip_y)}``.
    """
    if draw_quads is None:
        draw_quads = ["Q1 (top-right)", "Q2 (top-left)", "Q4 (bottom-right)"]

    endpoints = {}
    for quad_name in draw_quads:
        points = quadrants[quad_name]
        if points:
            avg_x = np.mean([p[0] for p in points])
            avg_y = np.mean([p[1] for p in points])
            final_x = origin[0] + avg_x
            final_y = origin[1] + avg_y
            endpoints[quad_name] = (final_x, final_y)
            ax.annotate(
                "", xy=(final_x, final_y), xytext=origin,
                arrowprops=dict(arrowstyle="->", lw=2.5, color=color, alpha=0.8),
            )

    # Fill a translucent polygon between the vectors
    if len(endpoints) >= 3:
        ep_list = list(endpoints.values())
        ep_list.sort(key=lambda p: np.arctan2(p[1] - origin[1], p[0] - origin[0]))
        polygon_points = [origin] + ep_list
        polygon = Polygon(
            polygon_points, closed=True,
            facecolor=color, alpha=0.15, edgecolor="none", zorder=1,
        )
        ax.add_patch(polygon)

    return endpoints


# ============================================================================
# MAIN CHART GENERATION
# ============================================================================

def generate_pareto_chart(
    domain: str = "All Domains",
    base: str = "AI",
    scope: str = "replacement",
    save_path: str | None = None,
):
    """Generate the full Pareto / cones chart.

    Steps:
      1. Compute mean AI/TS and AI/SC vectors (bold arrows from origin).
      2. Draw AI/AI cone at origin.
      3. Draw TS/TS cone at the AI/TS arrow tip.
      4. Draw SC/SC cone at the AI/SC arrow tip.
    """
    if scope == "replacement" and base != "AI":
        return None

    df = load_data()
    data = rebase_comparisons(df, base, domain, scope)

    if data.empty:
        return None

    types = ["AI/TS", "AI/SC"]
    available = data["comparison_type"].unique()
    types = [t for t in types if t in available]
    if not types:
        return None

    # Compute mean vectors
    stats = {}
    for comp_type in types:
        comp_data = data[data["comparison_type"] == comp_type]
        if not comp_data.empty:
            stats[comp_type] = {
                "mean": (comp_data["relative_perf"].mean(), -comp_data["relative_cost"].mean()),
                "count": len(comp_data),
                "papers": comp_data["paper_id"].nunique(),
            }

    if not stats:
        return None

    # ---- Create figure ----
    fig, ax = plt.subplots(figsize=(12, 8))
    xlim = (-0.85, 0.5)
    ylim = (-3.2, 2.2)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Bold mean vectors
    for comp_type, info in stats.items():
        ax.annotate(
            "", xy=info["mean"], xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", lw=4.0, color="black", alpha=0.8),
        )

    # ---- Within-family cones ----
    # AI/AI fan at origin
    ai_ai_data = df[df["comparison_type"] == "AI/AI"][["relative_cost", "relative_perf"]].dropna()
    if len(ai_ai_data) > 0:
        ai_quads = classify_to_quadrants(ai_ai_data)
        draw_quadrant_fan(ax, (0, 0), ai_quads, "#6696ff")

    # TS/TS fan from AI/TS endpoint
    if "AI/TS" in stats:
        ts_endpoint = tuple(stats["AI/TS"]["mean"])
        ts_ts_data = df[df["comparison_type"] == "TS/TS"][["relative_cost", "relative_perf"]].dropna()
        if len(ts_ts_data) > 0:
            ts_quads = classify_to_quadrants(ts_ts_data)
            draw_quadrant_fan(ax, ts_endpoint, ts_quads, "#ffb366")

    # SC/SC fan from AI/SC endpoint
    if "AI/SC" in stats:
        sc_endpoint = tuple(stats["AI/SC"]["mean"])
        sc_sc_data = df[df["comparison_type"] == "SC/SC"][["relative_cost", "relative_perf"]].dropna()
        if len(sc_sc_data) > 0:
            sc_quads = classify_to_quadrants(sc_sc_data)
            draw_quadrant_fan(ax, sc_endpoint, sc_quads, "#b19cd9")

    # ---- Axes formatting ----
    x_ticks = [x for x in [-0.602, -0.301, 0.000, 0.301, 0.699] if xlim[0] <= x <= xlim[1]]
    y_ticks = [y for y in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0] if ylim[0] <= y <= ylim[1]]

    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels(format_factor_ticks(x_ticks), fontsize=FONT_SIZES["tick"])
    ax.set_yticklabels(format_y_factor_ticks(y_ticks), fontsize=FONT_SIZES["tick"])

    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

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
    """Generate the Pareto / expanding-cones chart."""
    output_dir = Path(__file__).resolve().parent.parent / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Figure 6: Generating cones/Pareto chart...")
    fig = generate_pareto_chart(save_path=str(output_dir / "fig6_cones.png"))
    if fig:
        plt.close(fig)
    print("  Done.")


if __name__ == "__main__":
    main()
