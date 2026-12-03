"""Compute surrogate validation metrics (R², RMSE, Pearson-R, NSE, quantile errors, etc.).

Two groups of criteria, answering different questions:

  point-wise    rmse, nrmse, mse, r2, nse, pearson_r
                how close each individual prediction is to its simulator value.

  distributional
                mean_error, std_error, and the percentile errors below.
                how close the surrogate's output *distribution* is to the
                simulator's, over the same validation inputs. The 5-95% bands the
                forward UQ reports and any comparison against a threshold are
                properties of this distribution, not of individual predictions, so
                the point-wise criteria alone do not validate them: a surrogate can
                score R² = 0.93 while its 95th percentile is displaced by 20%.

Neither group replaces the other. A surrogate whose predictions are all scrambled
scores a perfect percentile error (the set of values is unchanged) and a negative R²;
one that is 50% low everywhere below the 80th percentile scores a perfect q95_error
and a 33% mean_error. Report them together.
"""
import warnings

import numpy as np

# cut-offs are relative to the data, so small-magnitude QoIs (~1e-9) still get metrics
REL_EPS = 1e-12

# Percentiles of the output distribution compared between simulator and surrogate:
# the median and the 5%-95% bounds reported by the forward UQ.
QUANTILES = (5, 50, 95)

# Criteria the bootstrap resamples when the config does not name a list.
# pearson_r is left out on purpose: it is computed in a python loop over the output
# locations, so resampling it costs n_boot * n_obs corrcoef calls and would dominate
# the runtime. mse is left out as redundant with rmse.
_BASE_BOOTSTRAP_CRITERIA = ("r2", "nse", "rmse", "nrmse", "mean_error", "std_error")

_BOOTSTRAP_KEYS = ("n_boot", "seed", "level", "criteria")


def _safe_div(num, den, tol):
    """num / |den| where |den| > tol, nan elsewhere.

    A relative error is only defined where the reference value it is relative to is
    meaningfully non-zero (for example the 5th percentile of a release rate before
    the nuclide arrives is exactly zero).
    """
    out = np.full(np.shape(num), np.nan, dtype=float)
    ok = np.abs(den) > tol
    out[ok] = num[ok] / np.abs(den[ok])
    return out


def point_metric_names(quantiles=QUANTILES):
    """Every name point_metrics produces, for validating a bootstrap criteria list."""
    names = ["rmse", "nrmse", "mse", "r2", "nse", "mean_error", "std_error", "pearson_r"]
    for q in quantiles:
        names += [f"hf_q{q:02d}", f"sg_q{q:02d}", f"q{q:02d}_error"]
    return names


def default_bootstrap_criteria(quantiles=QUANTILES):
    return list(_BASE_BOOTSTRAP_CRITERIA) + [f"q{q:02d}_error" for q in quantiles]


def point_metrics(t_mat, p_mat, quantiles=QUANTILES, with_pearson=True):
    """Criteria that need only the simulator and surrogate values, per output location.

    Args:
        t_mat: array [mc_valid, n_obs], simulator outputs.
        p_mat: array [mc_valid, n_obs], surrogate outputs for the same inputs.
        quantiles: percentiles to compare between the two output distributions.
        with_pearson: False skips pearson_r (a python loop over n_obs), which the
            bootstrap does unless pearson_r is one of its criteria.

    Returns: dict {name: array(n_obs)}. Entries are nan where the reference data is
        constant or zero and the criterion is therefore undefined.
    """
    n_obs = p_mat.shape[1]

    res = t_mat - p_mat
    mean_t = np.mean(t_mat, axis=0)
    mean_p = np.mean(p_mat, axis=0)
    var_t = np.var(t_mat, axis=0)
    std_t = np.std(t_mat, axis=0)
    std_p = np.std(p_mat, axis=0)

    # tolerances scaled to the magnitude of this output
    var_tol = REL_EPS * np.nanmax(var_t) if var_t.size else 0.0
    mean_tol = REL_EPS * np.nanmax(np.abs(mean_t)) if mean_t.size else 0.0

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
        q_t = np.percentile(t_mat, q, axis=0)
        q_p = np.percentile(p_mat, q, axis=0)
        out[f'hf_q{q:02d}'] = q_t
        out[f'sg_q{q:02d}'] = q_p
        out[f'q{q:02d}_error'] = _safe_div(np.abs(q_t - q_p), q_t, mean_tol)

    # Pearson correlation coefficient R
    if with_pearson:
        pearson_arr = np.full(n_obs, np.nan)
        var_p = np.var(p_mat, axis=0)
        p_tol = REL_EPS * np.nanmax(var_p) if var_p.size else 0.0
        for j in range(n_obs):
            if valid_var[j] and var_p[j] > p_tol:
                pearson_arr[j] = np.corrcoef(t_mat[:, j], p_mat[:, j])[0, 1]
        out['pearson_r'] = pearson_arr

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


def bootstrap_ci(t_mat, p_mat, criteria, quantiles, n_boot, seed, level):
    """Percentile bootstrap confidence interval of each named criterion.

    A criterion computed from n validation samples carries sampling error: a different
    n draws would give a different value. Re-drawing needs new simulator runs, so the
    sample in hand is resampled instead - n rows drawn at random WITH replacement,
    the criterion recomputed, n_boot times - and the spread across those replicates
    estimates the spread across real re-draws.

    The rows are resampled in PAIRS: the same indices index both t_mat and p_mat, so
    the randomness of which inputs were drawn is shared and cancels, and the interval
    reflects the surrogate's own error rather than the input sample.

    This quantifies sampling error only. It does not correct a bias (a surrogate
    systematically 20% low in the tail gives an interval centred near 20%, correctly),
    and it says nothing about regions of the input space the validation samples never
    visited - resampling cannot manufacture information that is not in the sample.

    Returns: dict {name: (low, high)}, each array(n_obs).
    """
    rng = np.random.default_rng(seed)
    n = t_mat.shape[0]
    want_pearson = 'pearson_r' in criteria

    draws = {name: [] for name in criteria}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rep = point_metrics(t_mat[idx], p_mat[idx], quantiles, with_pearson=want_pearson)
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
                         np.nanpercentile(arr, hi, axis=0))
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
            with any of n_boot, seed, level and criteria (see check_bootstrap). When
            set, each bootstrapped criterion gains two further criteria,
            "{name}_ci_low" and "{name}_ci_high".
        pred_mean: dict, the mean of the surrogate's predictive distribution, for
            norm_error and DS. Default sim_y, which is right when that distribution is
            symmetric (normal); for a log-scaled surrogate sim_y is the median, below
            the mean. See scaling.predictive_mean_and_interval.
        pred_interval: dict {key: (lower, upper)}, the central 95% interval of the
            predictive distribution, for P95. Default pred_mean -/+ 1.96 sim_std, exact
            only for a normal distribution: for a log-scaled surrogate it reaches far
            below zero and not far enough above.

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
        criteria_dict[f'hf_q{q:02d}'] = dict()
        criteria_dict[f'sg_q{q:02d}'] = dict()
        criteria_dict[f'q{q:02d}_error'] = dict()

    # keyed off the `bootstrap` parameter, which the loop below never rebinds
    if boot is not None:
        for name in boot['criteria']:
            criteria_dict[f'{name}_ci_low'] = dict()
            criteria_dict[f'{name}_ci_high'] = dict()

    if std_metrics:
        criteria_dict['norm_error'] = dict()
        criteria_dict['P95'] = dict()
        criteria_dict['DS'] = dict()

    for i, key in enumerate(sim_y):
        sm_out = sim_y[key]

        sm_std = sim_std.get(key) if isinstance(sim_std, dict) else None
        do_std = std_metrics and sm_std is not None

        t_mat = np.asarray(true_y[key])
        p_mat = np.asarray(sm_out)

        for name, arr in point_metrics(t_mat, p_mat, quantiles).items():
            criteria_dict[name][key] = arr

        if boot is not None:
            ci = bootstrap_ci(t_mat, p_mat, boot['criteria'], quantiles,
                               boot['n_boot'], boot['seed'], boot['level'])
            for name, (low, high) in ci.items():
                criteria_dict[f'{name}_ci_low'][key] = low
                criteria_dict[f'{name}_ci_high'][key] = high

        # Norm error, P95, Dawid Score
        if do_std:
            sm_std = np.asarray(sm_std)
            # centre and band of the predictive distribution: given, or those of a normal
            center = pred_mean.get(key) if isinstance(pred_mean, dict) else None
            center = p_mat if center is None else np.asarray(center, dtype=float)
            band = pred_interval.get(key) if isinstance(pred_interval, dict) else None
            if band is None:
                lower_ci, upper_ci = center - 1.96 * sm_std, center + 1.96 * sm_std
            else:
                lower_ci, upper_ci = (np.asarray(b, dtype=float) for b in band)

            # Normalized error (only where sim_std is not negligible)
            valid_std = sm_std > REL_EPS * np.nanmax(sm_std)
            ind_val = np.full_like(p_mat, np.nan, dtype=float)
            np.divide(center - t_mat, sm_std, out=ind_val, where=valid_std)
            criteria_dict['norm_error'][key] = np.nanmean(ind_val ** 2, axis=0)

            # P95
            p95 = np.where((t_mat <= upper_ci) & (t_mat >= lower_ci), 1.0, 0.0)
            criteria_dict['P95'][key] = np.mean(p95, axis=0)

            # Dawid Score
            ds_val = np.full_like(p_mat, np.nan)
            with np.errstate(divide='ignore', invalid='ignore'):
                ds_val = ((center - t_mat) ** 2) / (sm_std ** 2) + np.log(sm_std ** 2)
            criteria_dict['DS'][key] = np.nanmean(ds_val, axis=0)

    return criteria_dict
