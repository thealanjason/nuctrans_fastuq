"""Surrogate validation criteria, per output location.

  point-wise      rmse, nrmse, mse, r2, nse, pearson_r: how close each prediction is to
                  its simulator value.
  distributional  mean_error, std_error and the percentile errors: how close the
                  surrogate's output distribution (the bounds the forward UQ reports) is
                  to the simulator's over the same inputs. A good R² does not imply these,
                  nor the reverse, so report both.
  predictive      norm_error, P95, DS: whether the surrogate's own sigma is calibrated.

Every criterion is a mean or an order statistic over the validation rows, so any of them
can be bootstrapped (`bootstrap.criteria`).
"""
import re
import warnings

import numpy as np

# cut-offs are relative to the data, so small-magnitude QoIs (~1e-9) still get metrics
REL_EPS = 1e-12

# Percentiles of the output distribution compared between simulator and surrogate:
# the median and the 5%-95% bounds reported by the forward UQ.
QUANTILES = (5, 50, 95)

# Criteria that need the surrogate's predictive sigma (std_metrics_for).
STD_METRIC_NAMES = ("norm_error", "P95", "DS")

# Bootstrapped, with the percentile errors, when the config names no criteria. The others
# can be asked for by name; they are left out because pearson_r is slow, mse duplicates
# rmse, hf_/sg_ are values rather than errors, and the sigma-based ones need a sigma.
_BASE_BOOTSTRAP_CRITERIA = ("r2", "nse", "rmse", "nrmse", "mean_error", "std_error")

_BOOTSTRAP_KEYS = ("n_boot", "seed", "level", "criteria")

# A quantile key: 'q05', 'q50', 'q95' for whole numbers, 'q02.5', 'q97.5' for fractions.
Q_KEY_PATTERN = r"q\d+(?:\.\d+)?"


def q_key(q):
    """The key fragment naming a quantile: q_key(5) -> 'q05', q_key(2.5) -> 'q02.5'."""
    qf = float(q)
    if qf.is_integer():
        return f"q{int(qf):02d}"
    whole, _, frac = f"{qf:.6f}".rstrip("0").rstrip(".").partition(".")
    return f"q{int(whole):02d}.{frac}"


def q_from_key(key):
    """The number a quantile key names: 'hf_q02.5' -> 2.5, 'q95_error' -> 95.0."""
    match = re.search(rf"_?({Q_KEY_PATTERN})(?:_error)?$", key)
    return float(match.group(1)[1:]) if match else None


def _wants(wanted, *names):
    """True when any of names is asked for; wanted=None means every criterion."""
    return wanted is None or any(n in wanted for n in names)


def _tolerances(mean_t, var_t):
    """(var_tol, mean_tol): below these the simulator's variance and mean count as 0, relative to this output."""
    var_tol = REL_EPS * np.nanmax(var_t) if var_t.size else 0.0
    mean_tol = REL_EPS * np.nanmax(np.abs(mean_t)) if mean_t.size else 0.0
    return var_tol, mean_tol


def _safe_div(num, den, tol):
    """num / |den| where |den| > tol, nan elsewhere (a relative error needs a non-zero reference)."""
    out = np.full(np.shape(num), np.nan, dtype=float)
    ok = np.abs(den) > tol
    out[ok] = num[ok] / np.abs(den[ok])
    return out


def point_metric_names(quantiles=QUANTILES):
    """Every criterion name, to check a bootstrap criteria list.

    Includes the sigma-based ones: whether there is a sigma is only known at run time.
    """
    names = ["rmse", "nrmse", "mse", "r2", "nse", "mean_error", "std_error", "pearson_r"]
    names += list(STD_METRIC_NAMES)
    for q in quantiles:
        names += [f"hf_{q_key(q)}", f"sg_{q_key(q)}", f"{q_key(q)}_error"]
    return names


def default_bootstrap_criteria(quantiles=QUANTILES):
    """The criteria bootstrapped when the config names none."""
    return list(_BASE_BOOTSTRAP_CRITERIA) + [f"{q_key(q)}_error" for q in quantiles]


def point_metrics(t_mat, p_mat, quantiles=QUANTILES, wanted=None):
    """Criteria that need only the simulator and surrogate values, per output location.

    Args:
        t_mat, p_mat: arrays [mc_valid, n_obs], simulator and surrogate outputs.
        quantiles: percentiles to compare between the two output distributions.
        wanted: None for every criterion, or names: then pearson_r and the percentile
            criteria are computed only if named (the rest are cheap and always computed).

    Returns: dict {name: array(n_obs)}, nan where the simulator data is constant or zero.
    """
    n_obs = p_mat.shape[1]

    res = t_mat - p_mat
    mean_t = np.mean(t_mat, axis=0)
    mean_p = np.mean(p_mat, axis=0)
    var_t = np.var(t_mat, axis=0)
    std_t = np.std(t_mat, axis=0)
    std_p = np.std(p_mat, axis=0)

    var_tol, mean_tol = _tolerances(mean_t, var_t)

    out = {}

    # RMSE & MSE
    out['rmse'] = np.sqrt(np.mean(res ** 2, axis=0))
    out['mse'] = np.mean(res ** 2, axis=0)
    out['nrmse'] = _safe_div(out['rmse'], mean_t, mean_tol)

    # R2 & NSE: only defined where true data has meaningful variance
    valid_var = var_t > var_tol
    ss_res = np.sum(res ** 2, axis=0)
    ss_tot = np.sum((t_mat - mean_t) ** 2, axis=0)

    r2_arr = np.full(n_obs, np.nan)
    r2_arr[valid_var] = 1.0 - (ss_res[valid_var] / ss_tot[valid_var])
    out['r2'] = r2_arr
    out['nse'] = r2_arr.copy()

    # Mean error: only defined where the true mean is non-zero
    out['mean_error'] = _safe_div(np.abs(mean_t - mean_p), mean_t, mean_tol)

    # Std error: only defined where the true data varies
    out['std_error'] = _safe_div(np.abs(std_t - std_p), std_t, np.sqrt(var_tol))

    # Percentile errors: the bounds the forward UQ plots, compared over the SAME
    # validation inputs, so the randomness of which inputs were drawn cancels.
    for q in quantiles:
        hf_key, sg_key, err_key = f'hf_{q_key(q)}', f'sg_{q_key(q)}', f'{q_key(q)}_error'
        if not _wants(wanted, hf_key, sg_key, err_key):
            continue
        q_t = np.percentile(t_mat, q, axis=0)
        q_p = np.percentile(p_mat, q, axis=0)
        out[hf_key] = q_t
        out[sg_key] = q_p
        out[err_key] = _safe_div(np.abs(q_t - q_p), q_t, mean_tol)

    # Pearson correlation coefficient R
    if _wants(wanted, 'pearson_r'):
        pearson_arr = np.full(n_obs, np.nan)
        var_p = np.var(p_mat, axis=0)
        p_tol = REL_EPS * np.nanmax(var_p) if var_p.size else 0.0
        for j in range(n_obs):
            if valid_var[j] and var_p[j] > p_tol:
                pearson_arr[j] = np.corrcoef(t_mat[:, j], p_mat[:, j])[0, 1]
        out['pearson_r'] = pearson_arr

    return out


def _predictive_arrays(p_mat, sm_std, center=None, band=None):
    """(center, lower, upper), each shaped like p_mat; by default p_mat and p_mat -/+ 1.96 sigma."""
    shape = np.shape(p_mat)
    center = p_mat if center is None else np.broadcast_to(np.asarray(center, dtype=float), shape)
    if band is None:
        sm_std = np.asarray(sm_std)
        return center, center - 1.96 * sm_std, center + 1.96 * sm_std
    lower, upper = (np.broadcast_to(np.asarray(b, dtype=float), shape) for b in band)
    return center, lower, upper


def std_metrics_for(t_mat, p_mat, sm_std, wanted=None, center=None, band=None):
    """The criteria that need the surrogate's own predictive sigma, per output location.

    norm_error  mean squared distance from the predictive mean in units of sigma,
                ideal around 1.
    P95         fraction of simulator values inside the central 95% predictive
                interval, ideal 0.95.
    DS          the Dawid-Sebastiani score; unbounded, lower is better.

    All three are nan where the simulator values are all about 0 (before arrival), like R2 and nRMSE.

    Args:
        t_mat, p_mat: arrays [mc_valid, n_obs], simulator and surrogate outputs.
        sm_std: array [mc_valid, n_obs], the surrogate's predictive standard deviation.
        wanted: None for all three, or a collection of names to compute only those.
        center: the predictive mean for norm_error and DS. Default p_mat (normal).
        band: (lower, upper), the central 95% predictive interval for P95. Default
            center -/+ 1.96 sm_std, exact only for a normal (see
            scaling.predictive_mean_and_interval for log scaling).

    Returns: dict {name: array(n_obs)}.
    """
    sm_std = np.asarray(sm_std)
    center, lower, upper = _predictive_arrays(p_mat, sm_std, center, band)
    out = {}

    if _wants(wanted, 'norm_error'):
        # only where sigma is not negligible, else the ratio is meaningless
        valid_std = sm_std > REL_EPS * np.nanmax(sm_std)
        ind_val = np.full_like(p_mat, np.nan, dtype=float)
        np.divide(center - t_mat, sm_std, out=ind_val, where=valid_std)
        out['norm_error'] = np.nanmean(ind_val ** 2, axis=0)

    if _wants(wanted, 'P95'):
        inside = (t_mat <= upper) & (t_mat >= lower)
        out['P95'] = np.mean(np.where(inside, 1.0, 0.0), axis=0)

    if _wants(wanted, 'DS'):
        with np.errstate(divide='ignore', invalid='ignore'):
            ds_val = ((center - t_mat) ** 2) / (sm_std ** 2) + np.log(sm_std ** 2)
        out['DS'] = np.nanmean(ds_val, axis=0)

    mean_t, var_t = np.mean(t_mat, axis=0), np.var(t_mat, axis=0)
    var_tol, mean_tol = _tolerances(mean_t, var_t)
    for arr in out.values():
        arr[(var_t <= var_tol) & (np.abs(mean_t) <= mean_tol)] = np.nan
    return out


def check_bootstrap(bootstrap, quantiles=QUANTILES):
    """Normalise the bootstrap settings, or None when no resampling is asked for.

    bootstrap: None/False for no resampling, True for the defaults, or a dict with
        any of n_boot (default 2000), seed (0), level (95) and criteria (see
        default_bootstrap_criteria). An unknown key is an error, so a typo in the
        config does not silently do nothing.
    """
    if bootstrap is None or bootstrap is False:
        return None
    if bootstrap is True:
        bootstrap = {}
    if not isinstance(bootstrap, dict):
        raise ValueError(
            f"bootstrap must be a dict, True, False or None, got {type(bootstrap).__name__}"
        )

    unknown = sorted(set(bootstrap) - set(_BOOTSTRAP_KEYS))
    if unknown:
        raise ValueError(
            f"unknown bootstrap settings: {unknown} (known: {list(_BOOTSTRAP_KEYS)})"
        )

    bootstrap = {k: v for k, v in bootstrap.items() if v is not None}  # null: the default
    n_boot = int(bootstrap.get("n_boot", 2000))
    if n_boot < 2:
        raise ValueError(f"bootstrap n_boot must be at least 2, got {n_boot}")

    level = float(bootstrap.get("level", 95))
    if not 0.0 < level < 100.0:
        raise ValueError(f"bootstrap level must be between 0 and 100, got {level}")

    criteria = bootstrap.get("criteria")
    if criteria is None:
        criteria = default_bootstrap_criteria(quantiles)
    else:
        if isinstance(criteria, str):
            criteria = [criteria]
        criteria = [str(c) for c in criteria]
        known = set(point_metric_names(quantiles))
        bad = sorted(set(criteria) - known)
        if bad:
            raise ValueError(
                f"unknown bootstrap criteria: {bad}. With quantiles={list(quantiles)} "
                f"the available criteria are {sorted(known)}"
            )

    return {"n_boot": n_boot, "seed": int(bootstrap.get("seed", 0)),
            "level": level, "criteria": criteria}


def bootstrap_ci(t_mat, p_mat, criteria, quantiles, n_boot, seed, level, sm_std=None,
                 center=None, band=None):
    """Percentile bootstrap interval of each named criterion: {name: (low, high, undefined)}, each array(n_obs).

    Rows are resampled in pairs (the same indices for t_mat, p_mat, sm_std, center and
    band), so the interval reflects the surrogate's error, not which inputs were drawn.
    It covers sampling error only, not bias. sm_std is needed only for STD_METRIC_NAMES;
    center and band are those of std_metrics_for.

    undefined is the share of the replicates in which the criterion is undefined (nan), e.g. a percentile
    error whose replicate drew enough runs at 0 for the simulator's bound to be 0. The interval comes from
    the other replicates only, so it can be too narrow where this share is not 0.
    """
    rng = np.random.default_rng(seed)
    n = t_mat.shape[0]
    want_std = [c for c in criteria if c in STD_METRIC_NAMES]
    if want_std and sm_std is None:
        raise ValueError(f"bootstrapping {want_std} needs sim_std for this output")
    if want_std:
        sm_std = np.asarray(sm_std)
        center, lower, upper = _predictive_arrays(p_mat, sm_std, center, band)

    draws = {name: [] for name in criteria}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rep = point_metrics(t_mat[idx], p_mat[idx], quantiles, wanted=criteria)
        if want_std:
            rep.update(std_metrics_for(t_mat[idx], p_mat[idx], sm_std[idx], wanted=criteria,
                                       center=center[idx], band=(lower[idx], upper[idx])))
        for name in criteria:
            draws[name].append(rep[name])

    lo = (100.0 - level) / 2.0
    hi = 100.0 - lo
    out = {}
    with warnings.catch_warnings():
        # an output location that is undefined in every replicate gives an all-nan
        # column; nanpercentile warns and returns nan, which is the right answer
        warnings.simplefilter("ignore", RuntimeWarning)
        for name, reps in draws.items():
            arr = np.asarray(reps, dtype=float)
            out[name] = (np.nanpercentile(arr, lo, axis=0),
                         np.nanpercentile(arr, hi, axis=0),
                         np.isnan(arr).mean(axis=0))
    return out


def validation_error(true_y, sim_y, sim_std=None, std_metrics=False,
                     quantiles=QUANTILES, bootstrap=None, pred_mean=None, pred_interval=None):
    """
    Estimates different evaluation (validation) criteria for a surrogate model, for each output location. Results for
    each output type are saved under different keys in a dictionary.
    Args:
        true_y: array [mc_valid, n_obs]
            simulator outputs for valid_samples
        sim_y: dict, with an array [mc_valid, n_obs] for each output type.
            surrogate/emulator's outputs for valid_samples.
        sim_std: dict, with an array [mc_valid, n_obs] for each output type.
            Surrogate/emulator standard deviation. An output type that is missing
            from it, or whose value is None, is skipped by the std-based criteria
            (norm_error, P95, DS) without affecting any other output type.
        std_metrics: bool
            True to estimate error-based validation criteria. Default is False
        quantiles: percentiles of the output distribution to compare between the
            simulator and the surrogate. Default (5, 50, 95), the median and the
            bounds the forward UQ reports.
        bootstrap: None (default) for no resampling, True for the defaults, or a dict
            (see check_bootstrap). Adds "{name}_ci_low" and "{name}_ci_high" for each
            bootstrapped criterion, and "{name}_ci_undefined": the share of the replicates
            in which the criterion is undefined, left out of the interval (see bootstrap_ci).
        pred_mean, pred_interval: dicts, the predictive mean and {key: (lower, upper)}
            central 95% interval for norm_error, DS and P95. Default sim_y and
            sim_y -/+ 1.96 sim_std, exact only for a normal predictive distribution
            (see scaling.predictive_mean_and_interval for log scaling).

    Returns: dict
        with validation criteria, a key for each criteria, and a subkey for each output type
    """
    quantiles = tuple(QUANTILES if quantiles is None else quantiles)
    bad_q = [q for q in quantiles if not 0 <= float(q) <= 100]
    if bad_q:
        raise ValueError(f"quantiles must be between 0 and 100, got {bad_q}")
    boot = check_bootstrap(bootstrap, quantiles)

    criteria_dict = {'rmse': dict(),
                        'nrmse': dict(),
                        'mse': dict(),
                        'nse': dict(),
                        'r2': dict(),
                        'pearson_r': dict(),
                        'mean_error': dict(),
                        'std_error': dict()}
    for q in quantiles:
        criteria_dict[f'hf_{q_key(q)}'] = dict()
        criteria_dict[f'sg_{q_key(q)}'] = dict()
        criteria_dict[f'{q_key(q)}_error'] = dict()

    if boot is not None:
        for name in boot['criteria']:
            criteria_dict[f'{name}_ci_low'] = dict()
            criteria_dict[f'{name}_ci_high'] = dict()
            criteria_dict[f'{name}_ci_undefined'] = dict()

    if std_metrics:
        criteria_dict['norm_error'] = dict()
        criteria_dict['P95'] = dict()
        criteria_dict['DS'] = dict()

    skipped = set()

    for i, key in enumerate(sim_y):
        sm_out = sim_y[key]

        sm_std = sim_std.get(key) if isinstance(sim_std, dict) else None
        do_std = std_metrics and sm_std is not None

        t_mat = np.asarray(true_y[key])
        p_mat = np.asarray(sm_out)

        for name, arr in point_metrics(t_mat, p_mat, quantiles).items():
            criteria_dict[name][key] = arr

        # predictive mean and band, when given (log scaling)
        center = pred_mean.get(key) if isinstance(pred_mean, dict) else None
        band = pred_interval.get(key) if isinstance(pred_interval, dict) else None

        # Norm error, P95, Dawid Score
        if do_std:
            for name, arr in std_metrics_for(t_mat, p_mat, sm_std,
                                             center=center, band=band).items():
                criteria_dict[name][key] = arr

        if boot is not None:
            # sigma-based criteria are skipped (with a warning below) for outputs without sigma
            usable = [c for c in boot['criteria']
                      if do_std or c not in STD_METRIC_NAMES]
            skipped.update(set(boot['criteria']) - set(usable))
            ci = bootstrap_ci(t_mat, p_mat, usable, quantiles,
                               boot['n_boot'], boot['seed'], boot['level'],
                               sm_std=sm_std if do_std else None,
                               center=center, band=band)
            for name, (low, high, share) in ci.items():
                # no estimate, no interval: where the criterion is undefined (e.g. a simulator bound of 0) the
                # replicates that happen to be defined would give an interval around nothing
                undefined = np.isnan(np.asarray(criteria_dict[name][key], dtype=float))
                criteria_dict[f'{name}_ci_low'][key] = np.where(undefined, np.nan, low)
                criteria_dict[f'{name}_ci_high'][key] = np.where(undefined, np.nan, high)
                criteria_dict[f'{name}_ci_undefined'][key] = np.where(undefined, np.nan, share)

    if skipped:
        warnings.warn(
            f"no bootstrap interval for {sorted(skipped)} on some outputs: these need "
            "the surrogate's predictive standard deviation, which was not available "
            "there. Pass sim_std with std_metrics=True, or drop them from "
            "bootstrap.criteria to silence this.",
            stacklevel=2,
        )

    return criteria_dict
