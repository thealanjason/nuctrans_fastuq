"""
Sobol indices by Monte Carlo through the surrogate, with SALib, for what the PCE coefficients cannot give: a log
engine in physical units, a quantity computed from the predictions (e.g. the peak), a GP.

    x = sample(engine, 1024, seed=0)         # (d + 2) * 1024 rows, d = number of parameters
    y = propagation.evaluate(engine, x)[0]   # [row, time, depth], physical units
    si = analyze(engine, y)                  # S1, ST, S1_conf, ST_conf, each [param, time, depth]
"""
import numpy as np
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample

KEYS = ("S1", "ST", "S1_conf", "ST_conf")


def problem(engine):
    """The SALib problem of the engine's parameters, on the unit cube (sample maps it to the input distributions)."""
    names = [str(name) for name in engine.meta_model.par_names]
    return {"num_vars": len(names), "names": names, "bounds": [[0.0, 1.0]] * len(names)}


def sample(engine, n, seed=None):
    """SALib's Sobol' design for n base samples (a power of 2) without second-order indices, (d + 2) * n rows, mapped
    to the engine's input distributions by their inverse CDFs."""
    u = sobol_sample.sample(problem(engine), n, calc_second_order=False, seed=seed)
    return np.asarray(engine.exp_design.j_dist.inv(u.T), dtype=float).reshape(u.shape[1], -1).T


def analyze(engine, y, n_resamples=100, conf_level=0.95, seed=None):
    """S1, ST, S1_conf and ST_conf (half the width of the conf_level confidence interval), each [param, ...], from
    y [row, ...] at the rows of sample. NaN where y does not vary (SALib gives 0 there)."""
    prob = problem(engine)
    d = prob["num_vars"]
    y = np.asarray(y, dtype=float)
    if y.shape[0] % (d + 2) or y.shape[0] < 2 * (d + 2):
        raise ValueError(f"y has {y.shape[0]} rows; sample gives (d + 2) * n = {d + 2} * n rows, n >= 2")
    flat = y.reshape(y.shape[0], -1)
    si = {key: np.full((d, flat.shape[1]), np.nan) for key in KEYS}
    for j in np.flatnonzero(np.ptp(flat, axis=0) > 0):
        # a Generator, not the int: SALib ignores seed=0 ("if seed:") and would draw other intervals every run
        res = sobol.analyze(prob, flat[:, j], calc_second_order=False, num_resamples=n_resamples,
                            conf_level=conf_level, seed=np.random.default_rng(seed))
        for key in KEYS:
            si[key][:, j] = res[key]
    return {key: values.reshape(d, *y.shape[1:]) for key, values in si.items()}
