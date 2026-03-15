#!/usr/bin/env bash
# ===========================================================================
#  run_all.sh — Replication Package
# ===========================================================================
#
#  Generates every figure in the paper from paper/data/processed_db.csv.
#  Outputs go to paper/figs/ (PNGs, SVGs) and paper/figs/data/ (CSVs).
#
#  Usage:
#      ./run_all.sh            # from the repository root
#      bash run_all.sh         # alternative
#
#  Prerequisites:
#      pip install pandas matplotlib seaborn numpy
#
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$SCRIPT_DIR/paper/src"

# Activate the project virtualenv if it exists, so dependencies are available
if [ -f "$SCRIPT_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.venv/bin/activate"
fi

PYTHON="${PYTHON:-python3}"

echo "============================================================"
echo "  REPLICATION PACKAGE — run_all.sh"
echo "============================================================"
echo ""
echo "  Using Python: $($PYTHON --version 2>&1)"
echo "  Working dir : $SCRIPT_DIR"
echo ""

# Ensure output directories exist
mkdir -p "$SCRIPT_DIR/paper/figs/data"

# ── Script registry (matches the files in paper/src/) ──────────────────────
SCRIPTS=(
    "fig2_corpus.py|Figure 2   : Corpus Composition — Domain Breakdown"
    "fig3ab_quadrants.py|Figure 3A-B: Quadrant Distribution — Stacked Bar Charts"
    "fig3cd_scatter.py|Figure 3C-D: Radial / Starburst Scatter Charts"
    "fig3e_domains.py|Figure 3E  : Domain Quadrant Distribution"
    "fig4ab_temporal.py|Figure 4A-B: Temporal Windows Charts"
    "fig4c_temporal_frontier.py|Figure 4C  : Temporal Frontier — Shifted Vectors (Mean Only)"
    "fig5_frontier.py|Figure 5   : AI-Enabled Frontier — Mean Vectors"
    "fig6_cones.py|Figure 6   : Expanding Cones of Possibility"
    "../supplementary/src/generate_supplemental_report.py|Supplement : Supplemental Materials Report (S1-S8)"
)

SUCCESS=0
FAILED=0

for entry in "${SCRIPTS[@]}"; do
    IFS='|' read -r script desc <<< "$entry"
    echo ""
    echo "────────────────────────────────────────────────────────────"
    echo "  $desc"
    echo "────────────────────────────────────────────────────────────"
    if "$PYTHON" "$SRC_DIR/$script"; then
        SUCCESS=$((SUCCESS + 1))
    else
        echo "  ✗ FAILED: $script"
        FAILED=$((FAILED + 1))
    fi
done

# ── Summary ────────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  COMPLETE: $SUCCESS succeeded, $FAILED failed"
echo "============================================================"

# Count outputs
FIGS_DIR="$SCRIPT_DIR/paper/figs"
DATA_DIR="$FIGS_DIR/data"

PNG_COUNT=$(find "$FIGS_DIR" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l | tr -d ' ')
SVG_COUNT=$(find "$FIGS_DIR" -maxdepth 1 -name '*.svg' 2>/dev/null | wc -l | tr -d ' ')
CSV_COUNT=$(find "$DATA_DIR" -maxdepth 1 -name '*.csv' 2>/dev/null | wc -l | tr -d ' ')

echo ""
echo "  Main figures : ${PNG_COUNT} PNGs, ${SVG_COUNT} SVGs"
echo "  Data exports : ${CSV_COUNT} CSVs"
echo ""
echo "============================================================"
