"""Shared matplotlib style: fixed experiment colours (categorical, never cycled),
thin marks, recessive grid, light surface.  Palette validated for CVD separation."""
from __future__ import annotations
import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# fixed assignment: experiment -> categorical slot
EXP_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "F": "#eda100"}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK2, "text.color": INK,
        "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 1.4, "lines.markersize": 4, "font.family": "DejaVu Sans",
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def exp_legend(ax, exps=("A", "B", "C", "F"), **kw):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=EXP_COLORS[e], lw=2, label=f"Exp-{e}") for e in exps]
    ax.legend(handles=handles, **kw)
