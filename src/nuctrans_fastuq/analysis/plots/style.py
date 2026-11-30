import matplotlib.pyplot as plt

SURROGATE, OGS, THRESHOLD = "#2ca02c", "#1f4fd8", "#d62a3c"
SITES = ["#2a6fdb", "#ee6c2f"]  # one colour per site in comparisons
SOBOL = {"S1": "#2a6fdb", "ST": "#bcd3f4"}  # dark first order, light total
GRID, LEGEND_EDGE = "#dddddd", "#cccccc"
HIST, KDE = "#b0b0b0", "#e2d0ea"
RIDGE_CMAP, SOBOL_CMAP, HEXBIN_CMAP = "magma", "YlGnBu", "Purples"

FONT_RC = {
    "font.size": 7, "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.titlesize": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none",
}


def save_figure(fig, path, formats=("svg", "png", "pdf"), dpi=600):
    """Save any figure as path.svg / path.png / path.pdf (formats: one name or several); text stays editable."""
    with plt.rc_context(FONT_RC):
        for f in [formats] if isinstance(formats, str) else formats:
            fig.savefig(f"{path}.{f}", dpi=dpi, bbox_inches="tight")
