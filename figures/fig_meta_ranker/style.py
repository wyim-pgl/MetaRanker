"""Minimal, portable figure style (Arial or Liberation Sans when installed, else DejaVu Sans; 7 pt text)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

NPG = {"red": "#EE0000", "cyan": "#008280", "green": "#008B45", "navy": "#3B4992", "salmon": "#A20056",
       "lavender": "#5F559B", "brown": "#631879", "beige": "#808180"}
INK = "#000000"
NEUTRAL = "#4D4D4D"
LIGHT = "#CFCFCF"
WIDTH_MM = {"single": 88.9, "onehalf": 127.0, "double": 185.4}


def size(width="double", height_mm=100):
    return WIDTH_MM[width] / 25.4, height_mm / 25.4


def _families():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    picked = [f for f in ("Arial", "Liberation Sans") if f in installed]
    return picked + ["DejaVu Sans"]


def apply():
    fam = _families()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fam, "font.size": 7, "axes.labelsize": 8,
        "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "legend.frameon": False, "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "svg.hashsalt": "metaranker",
    })


def panel_letter(ax, letter, x=-0.08, y=1.03, size_pt=9):
    ax.text(x, y, letter.upper(), transform=ax.transAxes, fontweight="bold", fontsize=size_pt, color=INK,
            va="bottom")


def save(fig, out_dir, name):
    """Write PDF, SVG and 300-dpi PNG with no timestamps or software metadata."""
    meta = {"pdf": {"Creator": None, "Producer": None, "CreationDate": None},
            "svg": {"Creator": None, "Date": None}, "png": {"Software": None}}
    for ext in ("pdf", "svg", "png"):
        fig.savefig(Path(out_dir) / f"{name}.{ext}", metadata=meta[ext], dpi=300)
    plt.close(fig)
