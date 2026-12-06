"""
Sobol sensitivity indices of a saved engine: S1 and ST per parameter, time and depth in one HDF5
file (axes under `axes/`, a `dims` attribute on every dataset). Indices are NaN where the output
has no variance.

    python -m nuctrans_fastuq.uq.sensitivity --engine engine.h5 --config sensitivity_opts.yaml --output out.h5

Settings, all optional:
    method: pce (from the PCE coefficients: the means over its bootstrap replicates, which are under
        `bootstrap/`) or monte_carlo (through the surrogate with SALib, in physical units; S1_conf and
        ST_conf are half the width of the 95% confidence interval). Default: pce where it can give the
        indices, else monte_carlo (a log engine, a GP, quantity: peak).
    n_samples (1024) and seed (0): of monte_carlo, (d + 2) * n_samples surrogate runs for d parameters.
    quantity: peak: the indices of each sample's peak instead of the outputs, with one of
        aggregated: true  a spatially aggregated quantity: the peak over time of every output
        depth             in m (the nearest) or an output's name: the peak over time at that depth
        time              in years (the nearest time step): the peak over depth at that time
Any failure stops the task with the error and writes no file.
"""
import argparse
import os
import json
import warnings
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import yaml

from ..surrogate.engine_io import load_engine

METHODS = ("pce", "monte_carlo")
MC_DEFAULTS = {"n_samples": 1024, "seed": 0}
N_RESAMPLES, CONF_LEVEL = 100, 0.95  # bootstrap of the Monte Carlo estimates
_STR = h5py.string_dtype(encoding="utf-8")


def read_header(engine_path):
    with h5py.File(engine_path, "r") as f:
        header = {k: str(f.attrs[k]) for k in ("scenario", "engine_name", "surrogate_type", "output_qoi", "qoi_unit")}
    return header


def sobol_replicates(engine):
    """S1 and ST of every bootstrap replicate: two arrays [b, param, time, depth]."""
    meta = engine.meta_model
    res = meta.calculate_sobol()
    stack = lambda kind: np.stack([  # noqa: E731
        np.stack([res[depth][kind][p] for p in meta.par_names], axis=1)  # [b, param, time]
        for depth in engine.out_names], axis=-1)
    return stack("S1"), stack("ST")


def _dataset(f, name, data, dims, **kwargs):
    ds = f.create_dataset(name, data=data, **kwargs)
    ds.attrs.create("dims", data=dims, dtype=_STR)
    return ds


def _check_mc(n_samples, seed):
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError(f"n_samples must be an integer >= 2, got {n_samples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")


def _value(value, name, names=False):
    """One number (PyYAML reads 1.0e6 as text) or, with names, an output's name; None if left out."""
    if value is None:
        return None
    if not isinstance(value, (bool, list, tuple, dict)):
        try:
            return float(value)
        except (TypeError, ValueError):
            if names and isinstance(value, str) and value.strip():
                return value
    unit = "m or the name of an output" if names else "years"
    raise ValueError(f"{name} must be one {name} in {unit}, got {value!r}")


def _check_peak(quantity, depth, time, aggregated):
    """depth and time of quantity peak, which takes one of aggregated, depth and time."""
    if quantity != "peak":
        if depth is not None or time is not None or aggregated:
            raise ValueError("depth, time and aggregated are settings of quantity: peak")
        return None, None
    if not isinstance(aggregated, bool):
        raise ValueError(f"aggregated must be true or false, got {aggregated!r}")
    if aggregated and (depth is not None or time is not None):
        raise ValueError("aggregated: a spatially aggregated quantity has its peak over time, with no depth or time to give")
    if depth is not None and time is not None:
        raise ValueError("give depth (the peak over time at that depth) or time (the peak over depth at that time), not both")
    if not aggregated and depth is None and time is None:
        raise ValueError("quantity: peak needs depth (the peak over time at that depth, in m or an output's name) or time "
                         "(the peak over depth at that time step, in years); or aggregated: true for a spatially "
                         "aggregated quantity")
    return _value(depth, "depth", names=True), _value(time, "time")


def check_settings(settings):
    """The settings of the task (see the module docstring), with their defaults."""
    settings = dict(settings or {})
    unknown = sorted(set(settings) - {"method", "quantity", "depth", "time", "aggregated", *MC_DEFAULTS})
    if unknown:
        raise ValueError(f"unknown sensitivity settings: {unknown}")
    method, quantity = settings.get("method"), settings.get("quantity")
    if method not in (None, *METHODS):
        raise ValueError(f"sensitivity method must be one of {list(METHODS)}, got {method!r}")
    if quantity not in (None, "peak"):
        raise ValueError(f"sensitivity quantity must be one of ['peak'], got {quantity!r}")
    aggregated = settings.get("aggregated", False)
    depth, time = _check_peak(quantity, settings.get("depth"), settings.get("time"), aggregated)
    checked = {"method": method, "quantity": quantity, "depth": depth, "time": time, "aggregated": aggregated,
               **{k: settings.get(k, v) for k, v in MC_DEFAULTS.items()}}
    _check_mc(checked["n_samples"], checked["seed"])
    return checked


def peak(y, axis=1):
    """Each sample's peak of y [sample, time, depth] over axis 1 (time) or 2 (depth): the value of the largest
    magnitude, with its sign, as analysis.stats.key_numbers takes it."""
    y = np.asarray(y)
    return np.take_along_axis(y, np.expand_dims(np.abs(y).argmax(axis=axis), axis), axis=axis).squeeze(axis)


def _output_at(engine, depth):
    """Index of the output named depth, or of the nearest depth in m."""
    names = [str(name) for name in engine.out_names]
    if depth in names:
        return names.index(depth)
    z = np.array([_to_float(name) for name in names])
    if isinstance(depth, str) or np.isnan(z).all():
        raise ValueError(f"depth {depth!r} is none of the outputs" + ("" if np.isfinite(z).any() else f" {names}"))
    return int(np.nanargmin(np.abs(z - depth)))


def choose_method(engine, method=None, quantity=None):
    """method if given (pce where it cannot give the indices is an error); else pce where it can, else monte_carlo."""
    if method not in (None, *METHODS):
        raise ValueError(f"sensitivity method must be one of {list(METHODS)}, got {method!r}")
    meta = engine.meta_model
    if not callable(getattr(meta, "calculate_sobol", None)):
        why = f"a {type(meta).__name__} surrogate has no PCE coefficients"
    elif (getattr(engine, "scaling_config", None) or {}).get("type") == "log":
        why = "the PCE of a log engine gives the Sobol indices of log(output), not of the output"
    elif quantity is not None:
        why = "the PCE coefficients give the indices of the outputs, not of a quantity computed from them"
    else:
        return method or "pce"
    if method == "pce":
        raise ValueError(f"method pce: {why}. Use method monte_carlo, or leave method out.")
    return "monte_carlo"


def sobol_indices(engine, method=None, quantity=None, depth=None, time=None, aggregated=False,
                  n_samples=MC_DEFAULTS["n_samples"], seed=MC_DEFAULTS["seed"]):
    """Sobol indices of every parameter: {"method": the one used, "S1": ..., "ST": ...}, arrays [param, time, depth].

    quantity: "peak", with aggregated ([param, output]), depth or time ([param, 1], with "depth" or "time" of the
        peak in the result); or a function of the predictions [sample, time, depth] in physical units, e.g.
        lambda y: y[:, -1] - y[:, 0]. Always monte_carlo.
    pce adds S1_bootstrap and ST_bootstrap [b, param, time, depth]; monte_carlo adds S1_conf and ST_conf.
    """
    where = {}
    if isinstance(quantity, str):
        if quantity != "peak":
            raise ValueError(f"quantity must be 'peak' or a function, got {quantity!r}")
        depth, time = _check_peak(quantity, depth, time, aggregated)
        if time is not None:
            times = np.ravel(np.asarray(engine.exp_design.x_values, dtype=float))
            keep = [int(np.abs(times - time).argmin())]
            axis, where = 2, {"time": float(times[keep[0]])}
        elif depth is not None:
            keep = [_output_at(engine, depth)]
            axis, where = 1, {"depth": str(engine.out_names[keep[0]])}
        else:
            axis, keep = 1, slice(None)
        quantity = lambda y: peak(y, axis)[:, keep]  # noqa: E731
    else:
        _check_peak(quantity, depth, time, aggregated)
    method = choose_method(engine, method, quantity)
    if method == "pce":
        s1, st = sobol_replicates(engine)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices stay NaN
            return {"method": method, "S1": np.nanmean(s1, axis=0), "ST": np.nanmean(st, axis=0),
                    "S1_bootstrap": s1, "ST_bootstrap": st}
    _check_mc(n_samples, seed)
    from .propagation import evaluate  # not at the top: propagation imports this module
    from .sobol_mc import analyze, sample
    y = evaluate(engine, sample(engine, n_samples, seed))[0]
    if quantity is not None:
        y = quantity(y)
    return {"method": method, **where, **analyze(engine, y, N_RESAMPLES, CONF_LEVEL, seed)}


def write_sensitivity(engine, path, header, settings=None):
    """Compute the indices of the engine and write them to path (kept untouched if this fails). Returns the settings
    used, as in settings_json."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        settings = check_settings(settings)
        si = sobol_indices(engine, **settings)
        meta = engine.meta_model
        times, depths = np.asarray(engine.exp_design.x_values, dtype=float), list(engine.out_names)
        dims = ["param", "time", "depth"]
        used = {"method": si["method"]}
        attrs = {}
        if settings["quantity"] == "peak":
            used["quantity"] = "peak"
            if "time" in si:  # over depth, at one time step
                used["time"], times, dims = si["time"], np.array([si["time"]]), ["param", "time"]
            else:  # over time, at one depth or of every output
                dims = ["param", "depth"]
                if "depth" in si:
                    z = _to_float(si["depth"])
                    used["depth"], depths = si["depth"] if np.isnan(z) else z, [si["depth"]]
                else:
                    used["aggregated"] = True
            attrs.update(quantity="peak", over="depth" if "time" in si else "time")
        if si["method"] == "pce":
            attrs["n_bootstrap"] = si["S1_bootstrap"].shape[0]
        else:
            used.update(n_samples=settings["n_samples"], seed=settings["seed"])
            attrs.update(n_evaluations=(len(meta.par_names) + 2) * settings["n_samples"],
                         n_resamples=N_RESAMPLES, conf_level=CONF_LEVEL)
        with h5py.File(tmp, "w") as f:
            for key, value in header.items():
                f.attrs[key] = value
            f.attrs["method"] = used["method"]
            f.attrs["settings_json"] = json.dumps(used)
            for key, value in attrs.items():
                f.attrs[key] = value
            f.attrs["created"] = datetime.now().isoformat()

            axes = f.create_group("axes")
            axes.create_dataset("parameter_names", data=np.array(meta.par_names, dtype=object), dtype=_STR)
            axes.create_dataset("time", data=times)
            axes.create_dataset("depth", data=np.array(depths, dtype=object), dtype=_STR)
            axes.create_dataset("depth_z", data=np.array([_to_float(d) for d in depths]))

            for kind in ("S1", "ST", "S1_conf", "ST_conf"):
                if kind in si:
                    _dataset(f, kind, si[kind], dims)
            if si["method"] == "pce":
                group = f.create_group("bootstrap")
                for kind in ("S1", "ST"):
                    _dataset(group, kind, si[f"{kind}_bootstrap"], ["bootstrap"] + dims, compression="gzip",
                             compression_opts=4)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return used


def _to_float(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def main():
    parser = argparse.ArgumentParser(description="Sobol indices of a saved engine.")
    parser.add_argument("--engine", required=True, help="engine.h5 written by the surrogate task.")
    parser.add_argument("--config", required=True, help="yaml with the sensitivity settings (may be empty).")
    parser.add_argument("--output", required=True, help="HDF5 file to write.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f) or {}
    used = write_sensitivity(load_engine(args.engine), args.output, read_header(args.engine), settings)
    print(f"wrote {args.output} ({', '.join(f'{k}: {v}' for k, v in used.items())})")


if __name__ == "__main__":
    main()
