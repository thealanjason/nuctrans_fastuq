import textwrap

import numpy as np
from matplotlib import colormaps
from scipy.stats import gaussian_kde

from ..io import parameter_rows
from .style import RIDGE_CMAP


def site_layers(site):
    """(name, top, bottom) per stratigraphic unit, as parameter_rows expects."""
    return [(u.name, u.top, u.bottom) for u in site.units]


def plot_input_ridges(spec, propagation, layers, rows=None):
    """Sampled inputs as ridgelines inside `spec` (a SubplotSpec): one panel per property, one ridge per layer from the top."""
    X = propagation["input/X"]
    rows = rows or parameter_rows(propagation["axes/parameter_names"], layers)
    groups = {}
    for label, j in rows:
        name, _, prop = label.rpartition(" ")
        groups.setdefault(prop, []).append((name, j))
    gs = spec.subgridspec(len(groups), 1, height_ratios=[len(g) + 1 for g in groups.values()], hspace=0.6)
    fig = spec.get_gridspec().figure
    for k, (prop, group) in enumerate(groups.items()):
        ax = fig.add_subplot(gs[k])
        values = [X[:, j] for _, j in group]
        low, high = min(v.min() for v in values), max(v.max() for v in values)
        grid = np.linspace(low - 0.05 * (high - low), high + 0.05 * (high - low), 400)
        colors = colormaps[RIDGE_CMAP](np.linspace(0.15, 0.85, len(group)))
        for n, ((name, _), v) in enumerate(zip(group, values)):
            density = gaussian_kde(v)(grid)
            density /= density.max()
            base = (len(group) - 1 - n) * 0.77
            ax.fill_between(grid, base, base + density, color=colors[n], alpha=0.75, lw=0)
            ax.plot(grid, base + density, color="black", lw=0.6)
        ax.set(yticks=[(len(group) - 1 - n) * 0.77 for n in range(len(group))], yticklabels=[textwrap.fill(name, 12) for name, _ in group], ylim=(0, None))
        ax.set_title(prop.capitalize(), loc="left", fontweight="bold")
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=3)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
        ax.spines[["top", "right", "left"]].set_visible(False)
