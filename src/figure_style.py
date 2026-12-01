"""
One visual style for every figure: Arial metrics (Liberation Sans as the
metric-compatible substitute), series separated by lightness and line style so
a greyscale print still reads, and plain axes.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Real Arial first, then the metric-compatible substitutes.
FONT_STACK = ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"]

INK = "#1E1E24"        # body text and axis lines
MUTED = "#6E6E76"      # captions, secondary annotation
RULE = "#C9C9D2"       # gridlines, hairlines

PRIMARY = "#5D519E"    # development / positive class
ACCENT = "#C85A2A"     # temporal / the number that fails
NEUTRAL = "#9B9B9B"    # negative class

# Model families on one axis. Ordered dark-to-light within each hue family so
# the set stays distinguishable in greyscale; the line styles below do the
# real work when it does not.
FAMILY_COLORS = {
    "lr":   "#5D519E",
    "enet": "#8F86C4",
    "svm":  "#2F6F7E",
    "rf":   "#C85A2A",
    "gb":   "#8A3B1A",
    "xgb":  "#4A4A55",
    "lgbm": "#9B9B9B",
}
FAMILY_STYLES = {
    "lr":   "-",
    "enet": "--",
    "svm":  "-.",
    "rf":   "-",
    "gb":   "--",
    "xgb":  "-.",
    "lgbm": (0, (1, 1)),
}
FAMILY_LABELS = {
    "lr": "Logistic regression (L2)",
    "enet": "Elastic net",
    "svm": "Support vector machine",
    "rf": "Random forest",
    "gb": "Gradient boosting",
    "xgb": "XGBoost",
    "lgbm": "LightGBM",
}

# Point sizes. A figure printed at one journal column is about 8.5 cm wide, so
# nothing below 7 pt survives; 8 pt is the floor used here.
SIZE_BASE = 10
SIZE_TICK = 10
SIZE_LABEL = 11
SIZE_TITLE = 12
SIZE_PANEL = 14        # the bold (a) / (b) tag
SIZE_SMALL = 9         # in-plot annotation and legends

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": FONT_STACK,
    "font.size": SIZE_BASE,
    "mathtext.fontset": "dejavusans",

    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,

    "axes.labelsize": SIZE_LABEL,
    "axes.labelweight": "bold",
    "axes.titlesize": SIZE_TITLE,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8.0,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,

    "axes.grid": True,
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
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,     # embed as TrueType, so reviewers can select text
    "ps.fonttype": 42,
}


def apply():
    """Install the style globally. Call once, before building any figure."""
    plt.rcdefaults()
    matplotlib.rcParams.update(RC)


def panel_tag(ax, letter, dx=-0.09, dy=1.06):
    """The bold (a) / (b) a journal expects at the top-left of each panel."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes,
            fontsize=SIZE_PANEL, fontweight="bold", color=INK,
            ha="left", va="top")


def save(fig, out_dir, stem, formats=("png", "pdf")):
    """
    Write one figure under every requested extension and return the paths.

    PDF is what the journal submission wants; PNG at 600 dpi is what goes into
    the slide deck and the PowerPoint hand-off.
    """
    import os
    paths = []
    for ext in formats:
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path)
        paths.append(path)
    return paths
