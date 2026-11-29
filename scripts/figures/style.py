"""Shared figure style for the manuscript (colour-blind-safe palette, 8 pt, vector PDF)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results/tables"
OUTDIR = ROOT / "paper/figures"

EEG = "#7f7f7f"       # EEG-only
FUSED = "#1f77b4"     # fused (teacher-forced)
DECODED = "#ff7f0e"   # fused, decoded context
INK = "#222222"
LIGHT = "#d9d9d9"
CONDITION_MARKERS = {"ColorIntensification": "o", "Grey-to-Color": "s", "Grey-to-White": "^"}

SINGLE_COL_IN = 3.5
DOUBLE_COL_IN = 7.2


def apply():
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 7, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
    })


def save(fig, name):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    path = OUTDIR / name
    fig.savefig(path, metadata={"CreationDate": None, "Creator": "scripts/figures"})
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")
    return path
