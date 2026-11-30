from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from ..io import parameter_labels, read_uq
from .propagation_plot import peaks_of, plot_exceedance, plot_peak_distribution
from .quantities_plot import QuantityPanel, plot_quantity
from .sensitivity_plot import peak_time, plot_sobol_bars
from .style import FONT_RC, SITES
from .validation_plot import plot_validation_bars


def make_comparison_figure(sites, threshold=None, depth=0.0, rows=None, groups=None, t_max=1e6, validation=None, width=7.2, shared_legend=False):
    """Sites side by side: time series (b), peak histogram (c), exceedance (d), Sobol at peak time (e); `validation` adds panel a;
    Legends sit inside each panel; shared_legend=True draws one below the figure instead.
    Proportions follow the paper figure (wide top row with a narrow validation panel, three equal panels below).

    sites = {name: {"propagation": path, "sensitivity": path, "ensembles": [Ensemble, ...], "color": optional, "site": optional Site}},
    depth = depth key (name or metres) or {site: key}; 0.0 for an aggregated QoI, rows = [(label, index)] of the Sobol parameters.
    """
    colors = {name: s.get("color", SITES[k % len(SITES)]) for k, (name, s) in enumerate(sites.items())}
    prop = {name: s["propagation"] if isinstance(s["propagation"], dict) else read_uq(Path(s["propagation"])) for name, s in sites.items()}
    sens = {name: s["sensitivity"] if isinstance(s["sensitivity"], dict) else read_uq(Path(s["sensitivity"])) for name, s in sites.items()}
    first = next(iter(prop.values()))
    rows = rows or list(zip(parameter_labels(first["axes/parameter_names"]), range(len(first["axes/parameter_names"]))))
    pick = lambda name: depth[name] if isinstance(depth, dict) else depth  # noqa: E731
    peaks = {name: peaks_of(p, pick(name), t_max, sites[name].get("site")) for name, p in prop.items()}

    with plt.rc_context(FONT_RC):
        fig = plt.figure(figsize=(width, 0.62 * width))
        rows_gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=0.5, bottom=0.17 if shared_legend else 0.1, top=0.95, left=0.08, right=0.98)
        top, bottom = rows_gs[0], rows_gs[1]
        labelled = []  # one letter per paper panel (b covers all site panels)
        if validation is None:
            b_spec = top
        else:
            gs = top.subgridspec(1, 2, width_ratios=[0.6, 2])
            labelled.append(fig.add_subplot(gs[0]))
            plot_validation_bars(labelled[0], validation, colors)
            b_spec = gs[1]
        b_axes = b_spec.subgridspec(1, len(sites), wspace=0.1)
        for k, name in enumerate(sites):
            ax = fig.add_subplot(b_axes[k], sharey=fig.axes[-1] if k else None)
            plot_quantity(ax, QuantityPanel(sites[name]["ensembles"], title=name, threshold=threshold, examples=3, legend=not shared_legend))
            ax.set_ylabel("" if k else ax.get_ylabel())
        b0 = fig.axes[-len(sites)]
        labelled.append(b0)
        gs = bottom.subgridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.7)
        labelled += [fig.add_subplot(gs[k]) for k in range(3)]
        plot_peak_distribution(labelled[-3], peaks, colors, threshold, legend=not shared_legend)
        plot_exceedance(labelled[-2], peaks, colors, threshold, legend=not shared_legend)
        plot_sobol_bars(labelled[-1], sens, depth, rows, {name: peak_time(p, pick(name), sites[name].get("site")) for name, p in prop.items()}, colors, groups, legend=not shared_legend, sites={n: v["site"] for n, v in sites.items() if "site" in v})
        for ax, letter in zip(labelled, "abcde"[0 if validation is not None else 1:]):
            ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right")
        if shared_legend:
            handles = [Patch(color=c, label=n) for n, c in colors.items()] + b0.get_legend_handles_labels()[0]
            fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    return fig
