# Plots

Everything is imported from `nuctrans_fastuq.analysis.plots.<module>` and reads from file paths (or already loaded objects).
Axes-level `plot_*(ax, ...)` functions draw into your axes; `make_*_figure` functions build a whole figure.
All figures save with `save_figure`.

| Module | Draws |
|---|---|
| `category_map`, `map_plot` | host-rock category map (`load_map(dir)`, `plot_map`) |
| `analysis/site.py` | `load_site(case_dir, case_yaml)`, `Site`, `Unit`, `resolve_depth`, `boundary_key` (no plotting) |
| `stratigraphy_plot` | stratigraphic column (`plot_stratigraphy`, `lithology_handles`) |
| `quantities_plot` | time series and depth profiles, surrogate and high-fidelity (OGS) |
| `compose_figure` | map + stratigraphy + quantity panels (`make_figure`) |
| `inputs_plot`, `inputs_figure` | input ridges (`plot_input_ridges`), stratigraphy + ridges (`make_inputs_figure`) |
| `propagation_plot` | output histogram, input-output density maps, per-sample peaks, exceedance |
| `sensitivity_plot` | Sobol bars (S1 over ST), Sobol heatmap |
| `validation_plot` | surrogate validation bars (stub until the `valid_tests` branch is merged) |
| `comparison_figure` | several sites side by side (`make_comparison_figure`) |
| `style` | palette, `FONT_RC`, `save_figure` |

## Save

```python
from nuctrans_fastuq.analysis.plots.style import save_figure
save_figure(fig, "out/figure")                 # figure.svg, .png (600 dpi), .pdf
save_figure(fig, "out/figure", formats="pdf")  # one format
```

## Map, stratigraphy, quantities

```python
map_data = load_map("map_data")
site = load_site(case_dir, case_yaml=scenario_yaml)      # scenario.yaml carries the analysis block
e = ensemble_from_surrogate("propagation.h5", "Host_rock_top", site=site, factor=qoi["factor"], unit=qoi.get("unit"))
panel = QuantityPanel([e], depth="Host_rock_top", yscale="symlog", threshold=1e-7)
fig = make_figure([SiteBlock(site, panels=[panel], location=(11.3, 52.8))], map_data=map_data)
```

- Any combination works: map only, map + stratigraphy, stratigraphy + panels, panels only, several `SiteBlock`s stacked.
- Depths can be a number or a name (`"Host_rock_top"`); names are resolved from the case's `rock_interface.yaml` through `site`.
- High-fidelity overlays: `ensemble_from_high_fidelity(path, "I-129", "flux", z=..., site=site)`, zone totals: `ensemble_from_leakage(path, zone="host rock", kind="release_rate")`.
- Depth profiles: `depth_profile_from_surrogate` / `depth_profile_from_high_fidelity` with `DepthPanel`, `SiteBlock(depth_panels=[...])`.
- Log scales: `QuantityPanel(xscale="log", yscale="log" or "symlog")`, `DepthPanel(xscale=...)`.
- `QuantityPanel(examples=3)` adds sample curves circled at their maximum.
- `make_figure` options: `show_map`, `show_stratigraphy`, `color_mode`, `quantity_legend`, `lithology_mode`, `layout=Layout(width=...)`.

## Inputs

```python
fig = make_inputs_figure(site, "propagation.h5", z_limit=(0, -1000))   # column left, ridges right
```

`plot_input_ridges(spec, propagation, site_layers(site))` draws the ridges into a `SubplotSpec` of your own figure.

## Output statistics and sensitivity

```python
prop, sens = read_uq("propagation.h5"), read_uq("sensitivity.h5")
rows = list(zip(parameter_labels(prop["axes/parameter_names"]), range(len(prop["axes/parameter_names"]))))

plot_distribution(ax, prop, "Host_rock_top", 1e6, site=site)       # histogram + KDE at one time
plot_dependence(spec, prop, "Host_rock_top", rows, site=site)      # density maps, output against each input
plot_sobol_bars(ax, {"North": sens}, "Host_rock_top", rows, sites={"North": site})
plot_sobol_heatmap(ax, sens, "Host_rock_top", rows, site=site)     # index over time, log axis
peaks = peaks_of(prop, "Host_rock_top", t_max=1e6, site=site)      # per-sample maximum
```

- `plot_sobol_bars`: one bar pair per site, S1 dark over ST light, 95% bootstrap interval on S1, rows below `min_index` dropped, `groups=[("Material properties", 3), ...]` for headings. `time` defaults to the last step; `peak_time(prop, depth)` gives the time of the median peak.
- `plot_peak_distribution(ax, {name: peaks}, {name: color}, threshold)` and `plot_exceedance(...)` take peaks of several sites.

## Comparing sites

```python
sites = {
    "North": {"propagation": p1, "sensitivity": s1, "ensembles": [e1], "site": site1},
    "South": {"propagation": p2, "sensitivity": s2, "ensembles": [e2], "site": site2},
}
fig = make_comparison_figure(sites, threshold=2e-7, depth="Host_rock_top")   # depth: one key or {site: key}
```

Panels: time series (b), peak histogram (c), exceedance (d), Sobol at the time of the peak (e); `validation=` adds panel a once it is implemented.
Legends are inside each panel; `shared_legend=True` draws one below the figure. Site colours come from `style.SITES`, override with `"color"` per site.

## Notes carried over from the old per-module docs

- **Site:** `load_site` (in `analysis/site.py`) reads `site_data/*.yaml` and `geometry/rock_interface.yaml` into ordered `Unit`s (`name`, `top`, `bottom`, `lithologies`; depths in m, negative down). The datastore keeps cases under a hash directory, so pass `case_yaml` (use the resolved `scenario.yaml`: only it has the `analysis:` block with `labels` and `qoi`). `site.host`, `site.unit(name)`, `site.repository_depth` are the handy accessors.
- **Depth names:** `"<unit>_top"` / `"<unit>_bottom"` resolve through `resolve_depth(site, z)`; `boundary_key(site, z)` gives the underlying `rock_interface.yaml` key. When the geometry is uncertain (`site.boundary_ranges`), the stratigraphy shows a hatched band at that boundary and `ensemble_from_*` follow each sample's own boundary depth.
- **Lithology colours** are in `LITHOLOGY_STYLES` (colour + hatch); add a lithology there. Host-rock fill is tied to the map category colour (`host_color`, `SiteBlock.host_category`, or the map category at the site location).
- **Stratigraphy options:** `z_limit=(top, bottom)`, `color_mode="full"|"host_only"`, `lithology_mode="dominant"|"split"`, `unit_labels={...}`, `show_labels`, `show_repository`, `show_boundary_ranges`; `lithology_handles(sites)` builds one legend for several columns.
- **Map data:** `load_map(dir)` reads `categories.geojson` + `outlines.geojson` (lon/lat) and styles categories from `category_rules.csv` (`label, filter, color`, QGIS-style filters; see `map_data/MAP_STYLE.md`). Editing the csv changes categories and colours, no code. `map_data.category_at(lon, lat)` looks up a point. `plot_map` options: `categories`, `extent`, `outline_scale`, `legend`, `legend_loc`, `legend_ncol`; `map_aspect(bounds)` for your own layout.
- **High-fidelity floor and factor:** a surrogate is trained on floored and scaled values (`surrogate.qoi.floor`, `.factor`). `ensemble_from_high_fidelity`, `ensemble_from_leakage` and `depth_profile_from_high_fidelity` apply the same floor (raw values first) and factor (`surrogate.qoi.factor * analysis.qoi.factor`) when given `site=`, so both fidelities land in the same units. Pass `floor=`, `signed=`, `factor=` to override. The surrogate readers take `factor=` only for the display factor from `analysis.qoi`.
- **Units:** the unit comes from `analysis.qoi.unit`; when a case has none, pass nothing and no unit is shown.
- **`make_figure` details:** `quantity_legend` is `"first"`, `"all"`, `"none"` or one shared legend at `"bottom"`, `"top"`, `"left"`, `"right"` (`quantity_legend_ncol`); `lithology_legend_ncol`; `merge_stratigraphy`; `location_lines`, `depth_lines`; `categories`, `map_extent`, `map_legend`; `layout=Layout(width=..., panel_height=..., margin=...)` for sizes in inches. `NATURE_WIDTH_MM` gives journal widths: `Layout(width=NATURE_WIDTH_MM["2col"] / MM_PER_INCH)`.
- **QuantityPanel:** `absolute`, `quantiles`, `threshold` (value or list), `threshold_label`, `xscale`, `yscale`, `linthresh`, `xlim`, `ylim`, `title`, `ylabel`, `legend`, `examples`.

## Style

Colours and fonts live in `style.py` (`SURROGATE`, `OGS`, `THRESHOLD`, `SITES`, `SOBOL`, `FONT_RC`). Figures are 7 pt text, sized for a two-column journal width.
