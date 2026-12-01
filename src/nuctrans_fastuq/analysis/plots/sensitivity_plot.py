import textwrap

import numpy as np
from matplotlib.colors import LogNorm, to_rgb

from ..io import depth_index
from .style import SOBOL, SOBOL_CMAP


def peak_time(propagation, depth, site=None):
    """Time of the peak of the median output at one depth."""
    return propagation["axes/time"][np.abs(np.nanmedian(propagation["output/mean"][:, :, depth_index(propagation, depth, site)[0]], axis=0)).argmax()]


def plot_sobol_bars(ax, sensitivities, depth, rows, time=None, colors=None, groups=None, legend=True, min_index=0.01, sites=None):
    """S1 (dark) over ST (light) per parameter, one bar pair per site; S1 gets a 95% bootstrap interval.

    sensitivities = {name: read_uq(sensitivity.h5)}, rows = [(label, index)], colors = {name: color},
    depth and time = value or {name: value} (time None: last step); sites = {name: Site} resolves names like Host_rock_top. Rows with ST < min_index at every site are dropped;
    groups = [(heading, n_rows)] prints headings above row blocks (counted after dropping).
    """
    pick = lambda v, name: v[name] if isinstance(v, dict) else v  # noqa: E731
    at = {}
    for name, sens in sensitivities.items():
        t = pick(time, name)
        at[name] = depth_index(sens, pick(depth, name), (sites or {}).get(name))[0], -1 if t is None else np.abs(sens["axes/time"] - t).argmin()
    rows = [(l, j) for l, j in rows if max(np.nanmax(sens["ST"][j, at[n][1], at[n][0]]) for n, sens in sensitivities.items()) >= min_index]
    j = [j for _, j in rows]
    h = 0.8 / len(sensitivities)
    for s, (name, sens) in enumerate(sensitivities.items()):
        i, n = at[name]
        dark = (colors or {}).get(name, SOBOL["S1"])
        light = tuple(0.35 * c + 0.65 for c in to_rgb(dark))
        y = np.arange(len(rows)) + (s - (len(sensitivities) - 1) / 2) * h
        s1, st = sens["S1"][j, n, i], sens["ST"][j, n, i]
        ax.barh(y, st, h, color=light, label=f"{name} ST (total)")
        ax.barh(y, s1, h, color=dark, label=f"{name} S1 (first order)")
        boot = sens.get("bootstrap/S1")
        if boot is not None and boot.shape[0] > 1:
            lo, hi = np.nanpercentile(boot[:, j, n, i], [2.5, 97.5], axis=0)
            ax.errorbar(s1, y, xerr=[s1 - lo, hi - s1], fmt="none", ecolor="black", lw=0.6, capsize=1)
        for yk, v in zip(y, st):
            ax.text(v + 0.03, yk, f"{v:.2f}", va="center", fontsize=6)
    ax.set_yticks(range(len(rows)), [textwrap.fill(label, 18) for label, _ in rows])
    ax.set(xlim=(0, None), xlabel="Sobol index")
    ax.set_ylim(len(rows) - 0.4, -1.2 if groups else -0.5)
    ax.spines[["top", "right"]].set_visible(False)
    start = 0
    for heading, count in groups or []:
        ax.text(0, start - 0.55, heading, ha="left", va="bottom", fontweight="bold")
        start += count
    if legend:
        ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.4), fontsize=5)


def plot_sobol_heatmap(ax, sensitivity, depth, rows, index="ST", log_color=True, site=None):
    """Sobol index of every parameter over time (log axis) at one depth; rows = [(label, index)]."""
    i = depth_index(sensitivity, depth, site)[0]
    t = sensitivity["axes/time"]
    keep = t > 0
    t, values = t[keep], sensitivity[index][[j for _, j in rows]][:, keep, i]
    mid = np.sqrt(t[1:] * t[:-1])
    edges = np.r_[t[0] ** 2 / mid[0], mid, t[-1] ** 2 / mid[-1]]
    mesh = ax.pcolormesh(edges, np.arange(len(rows) + 1) - 0.5, np.clip(values, 1e-3, 1) if log_color else values, cmap=SOBOL_CMAP, norm=LogNorm(1e-3, 1) if log_color else None)
    ax.set(xscale="log", yticks=range(len(rows)), yticklabels=[textwrap.fill(label, 18) for label, _ in rows], xlabel="Time [yr]")
    ax.invert_yaxis()
    ax.figure.colorbar(mesh, ax=ax, label=f"Sobol {index} index")
