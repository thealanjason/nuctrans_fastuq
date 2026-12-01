import matplotlib.pyplot as plt

from ..io import read_uq
from .inputs_plot import plot_input_ridges, site_layers
from .stratigraphy_plot import lithology_handles, plot_stratigraphy
from .style import FONT_RC


def make_inputs_figure(site, propagation, width=5.0, height=5.5, z_limit=None, host_color=None):
    """Stratigraphy column (left) and input ridges (right); `propagation` is a path or a read_uq dict."""
    if not isinstance(propagation, dict):
        propagation = read_uq(propagation)
    with plt.rc_context(FONT_RC):
        fig = plt.figure(figsize=(width, height))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.5], wspace=0.5)
        plot_stratigraphy(fig.add_subplot(gs[0]), site, z_limit=z_limit, host_color=host_color)
        plot_input_ridges(gs[1], propagation, site_layers(site))
        fig.legend(handles=lithology_handles([site]), loc="lower left", ncol=2, frameon=False)
    return fig
