import textwrap

import numpy as np
from scipy.stats import gaussian_kde

from ..io import depth_index
from ..stats import sample_peaks
from .style import HEXBIN_CMAP, HIST, KDE, THRESHOLD


def plot_peak_distribution(ax, peaks, colors, threshold=None, bins=40, legend=True):
    """Step histograms of per-sample peaks, one per site: peaks = {name: values}, colors = {name: color}."""
    all_peaks = np.abs(np.concatenate(list(peaks.values())))
    edges = np.logspace(np.log10(all_peaks[all_peaks > 0].min()), np.log10(all_peaks.max()), bins)
    for name, v in peaks.items():
        ax.hist(np.abs(v), edges, histtype="stepfilled", color=colors[name], alpha=0.25)
        ax.hist(np.abs(v), edges, histtype="step", color=colors[name], label=name)
    if threshold is not None:
        ax.axvline(threshold, color=THRESHOLD, ls="--", label=f"q* = {threshold:g}")
    ax.set(xscale="log", xlabel="Max. value per sample", ylabel="Number of samples")
    if legend:
        ax.legend(frameon=False, loc="upper right")


def plot_exceedance(ax, peaks, colors, threshold=None, legend=True):
    """P(peak > q) against q, one curve per site; the probability at `threshold` is annotated."""
    all_peaks = np.abs(np.concatenate(list(peaks.values())))
    q = np.logspace(np.log10(all_peaks[all_peaks > 0].min()), np.log10(all_peaks.max()), 300)
    for k, (name, v) in enumerate(peaks.items()):
        ax.plot(q, (np.abs(v)[:, None] > q).mean(axis=0), color=colors[name], label=name)
        if threshold is not None:
            p = (np.abs(v) > threshold).mean()
            ax.annotate(f"P = {p:.2g}", (threshold, p), xytext=(6, -12 - 9 * k), textcoords="offset points", color=colors[name], bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.5})
    if threshold is not None:
        ax.axvline(threshold, color=THRESHOLD, ls="--")
    ax.set(xscale="log", ylim=(0, 1), xlabel="Threshold q", ylabel="P(max > q)")
    if legend:
        ax.legend(frameon=False, loc="lower left", handlelength=0.8, handletextpad=0.3, borderaxespad=0.2)


def plot_distribution(ax, propagation, depth, time, threshold=None, bins=20, site=None):
    """Histogram, KDE and median of the samples at one depth and time."""
    i = depth_index(propagation, depth, site)[0]
    v = propagation["output/mean"][:, np.abs(propagation["axes/time"] - time).argmin(), i]
    grid = np.linspace(v.min(), v.max(), 400)
    ax.hist(v, bins, density=True, color=HIST, edgecolor="white")
    ax.fill_between(grid, gaussian_kde(v)(grid), color=KDE, alpha=0.7, lw=0)
    ax.axvline(np.median(v), ls="--", label="median")
    if threshold is not None:
        ax.axvline(threshold, color=THRESHOLD, ls=":", label="threshold")
    ax.set(yticks=[], ylim=(0, None), title=f"t = {time:g} yr")
    ax.legend(frameon=False)


def plot_dependence(spec, propagation, depth, rows, time=None, columns=3, site=None):
    """Output against each input as density maps in a grid inside `spec`; rows = [(label, index)]."""
    i = depth_index(propagation, depth, site)[0]
    t = len(propagation["axes/time"]) - 1 if time is None else np.abs(propagation["axes/time"] - time).argmin()
    X, y = propagation["input/X"], propagation["output/mean"][:, t, i]
    gs = spec.subgridspec(-(-len(rows) // columns), columns, hspace=0.9, wspace=0.35)
    fig = spec.get_gridspec().figure
    for k, (label, j) in enumerate(rows):
        ax = fig.add_subplot(gs[k // columns, k % columns])
        ax.hexbin(X[:, j], y, gridsize=30, cmap=HEXBIN_CMAP, bins="log", mincnt=1, linewidths=0)
        r = np.nan_to_num(np.corrcoef(X[:, j], y)[0, 1])
        ax.set_xlabel(textwrap.fill(label, 12) + f"\nr = {r:+.2f}")
        ax.locator_params(axis="x", nbins=3)
        ax.spines[["top", "right"]].set_visible(False)


def peaks_of(propagation, depth, t_max=None, site=None):
    """Per-sample peaks at one depth."""
    return sample_peaks(propagation, t_max)[:, depth_index(propagation, depth, site)[0]]
