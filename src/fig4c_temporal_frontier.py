#!/usr/bin/env python3
"""
Figure 4C: Temporal Frontier — Shifted Vectors (Mean Only)
===========================================================

Visualises how the AI "efficiency barrier" has evolved over time by
plotting mean performance-vs-cost vectors for three temporal bins:
    Pre-2012  |  2012–2019  |  2020+

Each bin produces two arrows from a shared origin dot:
  • Orange arrow — AI vs Traditional Statistics (TS)
  • Purple arrow — AI vs Scientific Computing (SC)

Origins are offset horizontally so time flows left → right on the chart.
The most recent bin (2020+) is drawn with full-saturation colours; older
bins are drawn in muted grey to emphasise the trend.

Tick labels are hidden because the absolute positions are not meaningful—
only the direction and relative length of each vector matters.

Self-contained: all data loading and rebasing logic is included in this
file so there are no external dependencies beyond standard libraries.

Outputs
-------
  paper/figs/fig4c_shifted_vectors_mean.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


# ============================================================================
# CONFIGURATION
# ============================================================================

# Temporal bins (display order: oldest → newest)
TIME_BINS_ORDER = ["Pre-2012", "2012–2019", "2020+"]

# Family accent colours
TS_COLOR = "#f48c06"   # Orange — Traditional Statistics
SC_COLOR = "#6f2dbd"   # Purple — Scientific Computing


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> pd.DataFrame:
    """Load the master processed dataset (all years)."""
    path = Path(__file__).resolve().parent.parent / "data" / "processed_db.csv"
    return pd.read_csv(path)


def rebase_comparisons(df: pd.DataFrame, scope: str = "replacement") -> pd.DataFrame:
    """Rebase all comparisons to the AI perspective (AI/TS, AI/SC).

    For rows where AI is on the baseline side (e.g. AI/TS already), keep as-is.
    For rows where AI is on the new side (e.g. TS/AI), flip signs and swap to AI/TS.

    Only "pure replacement" comparisons are used (no "+" in the type string).
    Requires both ``relative_cost`` and ``relative_perf`` to be non-null.
    """
    if scope == "replacement":
        mask = df["comparison_type"].apply(
            lambda ct: isinstance(ct, str) and "/" in ct and "+" not in ct
        )
    else:
        mask = df["comparison_type"].apply(
            lambda ct: isinstance(ct, str) and "/" in ct and any("+" in s for s in ct.split("/"))
        )

    filtered = df[mask].copy()
    filtered = filtered[
        ["paper_id", "paper_year", "comparison_type", "relative_cost", "relative_perf"]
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
            # AI is already on the left — keep orientation
            rebased.append({
                "paper_id": row["paper_id"],
                "paper_year": row["paper_year"],
                "comparison_type": f"{left}/{right}",
                "relative_cost": row["relative_cost"],
                "relative_perf": row["relative_perf"],
            })
        elif right.lower() == "ai":
            # AI is on the right — flip to put AI on the left
            rebased.append({
                "paper_id": row["paper_id"],
                "paper_year": row["paper_year"],
                "comparison_type": f"{right}/{left}",
                "relative_cost": -row["relative_cost"],
                "relative_perf": -row["relative_perf"],
            })

    return pd.DataFrame(rebased)


# ============================================================================
# TIME BINNING
# ============================================================================

def get_time_bin_custom(year) -> str | None:
    """Classify a publication year into one of three custom bins."""
    if pd.isna(year):
        return None
    if year < 2012:
        return "Pre-2012"
    elif 2012 <= year <= 2019:
        return "2012–2019"
    elif year >= 2020:
        return "2020+"
    return None


# ============================================================================
# STATISTICS
# ============================================================================

def compute_bin_stats(data: pd.DataFrame) -> list[dict]:
    """Compute per-bin mean vectors for AI/TS and AI/SC.

    Returns a list of dicts, one per bin, each containing:
      time_bin, ts_p, ts_c, sc_p, sc_c
    where p = mean relative_perf, c = mean −relative_cost.

    A bin is skipped if either TS or SC data is missing.
    """
    data = data.copy()
    data["time_bin"] = data["paper_year"].apply(get_time_bin_custom)

    stats = []
    for tbin in TIME_BINS_ORDER:
        bin_data = data[data["time_bin"] == tbin]
        if bin_data.empty:
            continue

        ts_data = bin_data[bin_data["comparison_type"] == "AI/TS"]
        sc_data = bin_data[bin_data["comparison_type"] == "AI/SC"]

        # Require at least one observation in each family
        if len(ts_data) < 1 or len(sc_data) < 1:
            continue

        # Mean aggregation only (median removed per request)
        ts_p = ts_data["relative_perf"].mean()
        ts_c = -ts_data["relative_cost"].mean()
        sc_p = sc_data["relative_perf"].mean()
        sc_c = -sc_data["relative_cost"].mean()

        stats.append({
            "time_bin": tbin,
            "ts_p": ts_p, "ts_c": ts_c,
            "sc_p": sc_p, "sc_c": sc_c,
        })

    return stats


# ============================================================================
# PLOTTING
# ============================================================================

def plot_shifted_vectors(df: pd.DataFrame, save_path: str) -> None:
    """Render the horizontal shifted-origin vector chart (mean only).

    Each temporal bin gets its own origin, offset in X.  Two arrows per
    origin show the mean AI vs TS and AI vs SC vectors.
    """
    data = rebase_comparisons(df)
    stats = compute_bin_stats(data)

    if not stats:
        print("  No data for shifted vector chart.")
        return

    fig, ax = plt.subplots(figsize=(14, 8))

    # Horizontal offset between successive origin dots
    OFFSET_X = -0.7
    n_bins = len(stats)

    # Compute origin positions (oldest on the right, newest on the left)
    origins_x = [(n_bins - 1 - i) * OFFSET_X for i in range(n_bins)]
    origins_y = [0.0] * n_bins

    for i, row in enumerate(stats):
        origin_x = origins_x[i]
        origin_y = origins_y[i]

        # Emphasise the most recent bin
        is_newest = (row["time_bin"] == "2020+")
        color_ts = TS_COLOR if is_newest else "#555"
        color_sc = SC_COLOR if is_newest else "#555"
        lw = 4.5 if is_newest else 3.5
        alpha = 1.0 if is_newest else 0.6

        # TS vector (orange / grey)
        ax.annotate(
            "",
            xy=(origin_x + row["ts_p"], origin_y + row["ts_c"]),
            xytext=(origin_x, origin_y),
            arrowprops=dict(arrowstyle="->", lw=lw, color=color_ts, alpha=alpha, capstyle="round"),
        )
        # SC vector (purple / grey)
        ax.annotate(
            "",
            xy=(origin_x + row["sc_p"], origin_y + row["sc_c"]),
            xytext=(origin_x, origin_y),
            arrowprops=dict(arrowstyle="->", lw=lw, color=color_sc, alpha=alpha, capstyle="round"),
        )

        # Origin dot
        ax.scatter(origin_x, origin_y, color="black", s=80, zorder=10)

        # Bin label above the origin
        ax.annotate(
            row["time_bin"],
            xy=(origin_x, 0.2),
            textcoords="data", fontweight="bold",
            ha="center", va="bottom",
            fontsize=14,
            color=color_ts if is_newest else "black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ccc", alpha=0.9),
            zorder=12,
        )

    # Dotted line connecting all origin dots (visual continuity)
    ax.plot(origins_x, origins_y, color="gray", linestyle=":", lw=2, zorder=1)

    # ---- Axis limits (with padding) ----
    all_x = (
        origins_x
        + [o + row["ts_p"] for o, row in zip(origins_x, stats)]
        + [o + row["sc_p"] for o, row in zip(origins_x, stats)]
    )
    all_y = (
        origins_y
        + [o + row["ts_c"] for o, row in zip(origins_y, stats)]
        + [o + row["sc_c"] for o, row in zip(origins_y, stats)]
    )

    xmin = min(all_x) - 0.2
    xmax = max(all_x) + 0.2
    ymin = -5.5   # Enough room for the 100 000× tick
    ymax = 2.5

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Hide numeric tick labels (positions are relative, not absolute)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.grid(True, alpha=0.2, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_alpha(0.3)
    ax.spines["left"].set_alpha(0.3)

    ax.set_xlabel("Relative Performance", fontsize=16, labelpad=20)
    ax.set_ylabel("Relative Cost", fontsize=16, labelpad=20)

    # Direction helper labels
    ax.text(
        -0.02, 0.98, "\u2191 Cheaper",
        transform=ax.transAxes, fontsize=12, color="#2e7d32", fontweight="bold",
        ha="right", va="top",
    )
    ax.text(
        -0.02, 0.02, "\u2193 Pricier",
        transform=ax.transAxes, fontsize=12, color="#c62828", fontweight="bold",
        ha="right", va="bottom",
    )

    ax.set_title(
        "Evolution of the AI 'Barrier' (Mean)",
        fontsize=20, fontweight="bold", pad=40,
    )

    # Legend at the top
    handles = [
        mlines.Line2D([], [], color=TS_COLOR, lw=4, label="AI vs Traditional Stats"),
        mlines.Line2D([], [], color=SC_COLOR, lw=4, label="AI vs Scientific Computing"),
        mlines.Line2D([], [], color="#555", lw=3.0, alpha=0.6, label="Past Frontiers"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=len(handles), fontsize=12, frameon=True, fancybox=True, shadow=True,
    )

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  Saved: {save_path}")


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    """Generate the shifted-vector temporal frontier chart (mean only)."""
    print("Figure 4C: Generating shifted vector chart (mean only)...")
    df = load_data()

    out_dir = Path(__file__).resolve().parent.parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_shifted_vectors(df, str(out_dir / "fig4c_shifted_vectors_mean.png"))
    print("  Done.")


if __name__ == "__main__":
    main()
