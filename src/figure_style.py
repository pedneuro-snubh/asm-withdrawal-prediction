"""
One visual style for every figure, matching the paper: Times New Roman (Liberation
Serif and Tinos are metric-compatible substitutes on Linux), large type for
figures reduced to column width, and series separated by lightness or marker,
never by hue alone, so a greyscale print still reads.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Real Times New Roman first, then the metric-compatible substitutes.
FONT_STACK = ["Times New Roman", "Liberation Serif", "Tinos", "Nimbus Roman",
              "DejaVu Serif"]

INK = "#1E1E24"        # body text
AXIS = "#4A4A50"       # axis lines, tick labels and row labels
MUTED = "#6E6E76"      # captions, secondary annotation
RULE = "#C9C9D2"       # gridlines, hairlines

# Decision-curve colours.
MODEL_BLUE = "#2A7DE1"     # the model
TAPER_ALL = "#F07030"      # taper-all reference
TAPER_NONE = "#8C8C8C"     # taper-none reference

PRIMARY = "#5D519E"    # development / positive class
ACCENT = "#C85A2A"     # temporal / the number that fails
NEUTRAL = "#9B9B9B"    # negative class

DISPLAY_NAMES = {
    "all_epilepsies": "All types of epilepsies",
    "self_limited_excluded": "Self-limited epilepsies excluded",
}

# Point sizes: the figures are reduced to column or page width.
SIZE_BASE = 15
SIZE_TICK = 14
SIZE_LABEL = 15
SIZE_TITLE = 16        # bold "(a) All types of epilepsies (n = 314)"
SIZE_PANEL = 16
SIZE_SMALL = 14        # in-plot annotation and legends

RC = {
    "font.family": "serif",
    "font.serif": FONT_STACK,
    "font.size": SIZE_BASE,
    "mathtext.fontset": "stix",

    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "xtick.color": AXIS,
    "ytick.color": AXIS,

    "axes.labelsize": SIZE_LABEL,
    "axes.labelweight": "normal",
    "axes.titlesize": SIZE_TITLE,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8.0,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": False,
    "axes.grid.axis": "y",
    "grid.color": RULE,
    "grid.linewidth": 0.7,
    "grid.alpha": 1.0,
    "axes.axisbelow": True,

    "xtick.labelsize": SIZE_TICK,
    "ytick.labelsize": SIZE_TICK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,

    "legend.fontsize": SIZE_SMALL,
    "legend.frameon": False,
    "legend.handlelength": 1.9,
    "legend.borderaxespad": 0.4,

    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,     # embed as TrueType, so reviewers can select text
    "ps.fonttype": 42,
}


def apply():
    """Install the style globally. Call once, before building any figure."""
    plt.rcdefaults()
    matplotlib.rcParams.update(RC)


def panel_title(ax, letter, text, n=None, pad=10):
    """
    The panel heading the revised figures use: "(a) All types of epilepsies
    (n = 314)", bold, flush left, with no em dash and no model name.
    """
    label = f"({letter}) {text}" + (f" (n = {n})" if n is not None else "")
    ax.set_title(label, loc="left", fontsize=SIZE_TITLE, fontweight="bold",
                 color=INK, pad=pad)


def panel_tag(ax, letter, dx=-0.09, dy=1.06):
    """The bold (a) / (b) a journal expects at the top-left of each panel."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=SIZE_PANEL, fontweight="bold", color=INK,
            ha="left", va="top")


def save(fig, out_dir, stem, formats=("png", "pdf")):
    """
    Write one figure under every requested extension and return the paths.

    PDF for print, PNG at 600 dpi for screens and slides.
    """
    import os
    paths = []
    for ext in formats:
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path)
        paths.append(path)
    return paths
