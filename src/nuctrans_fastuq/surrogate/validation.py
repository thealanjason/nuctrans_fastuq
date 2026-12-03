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

  predictive    norm_error, P95, DS. Computed only when the surrogate returns a
                predictive standard deviation; see std_metrics_for.

Neither group replaces the other. A surrogate whose predictions are all scrambled
scores a perfect percentile error (the set of values is unchanged) and a negative R²;
one that is 50% low everywhere below the 80th percentile scores a perfect q95_error
and a 33% mean_error. Report them together.

Every criterion here is a row-wise average or a row-wise order statistic, so any of
them can be bootstrapped - name it in `bootstrap.criteria`. The default list is a small
one rather than a recommended subset or the whole set, because resampling costs both
time and storage per criterion; which criteria to report is the caller's decision, not
this module's.
"""
import re
import warnings

import numpy as np

# cut-offs are relative to the data, so small-magnitude QoIs (~1e-9) still get metrics
REL_EPS = 1e-12

# Percentiles of the output distribution compared between simulator and surrogate:
# the median and the 5%-95% bounds reported by the forward UQ.
QUANTILES = (5, 50, 95)

# Criteria that need the surrogate's own predictive sigma. They live in their own
# function because they take a third array, but like every other criterion here they
# are means over the validation rows, so the bootstrap resamples them the same way.
STD_METRIC_NAMES = ("norm_error", "P95", "DS")

# Criteria the bootstrap resamples when the config does not name a list. A deliberately
# small set, not everything available: resampling costs time per criterion and two more
# arrays per criterion in validation_metrics.json, so the default covers the accuracy
# criteria a run is usually read for and leaves the rest to be asked for by name.
# Everything point_metric_names() lists can be bootstrapped; see `criteria`.
#
# Left out of the default, each still available by name:
#   pearson_r   a python loop over output locations; roughly 5x the cost of all the
#               rest together.
#   mse         rmse squared, so it carries no information rmse does not.
#   hf_qXX      the simulator's and surrogate's bounds themselves rather than the
#   sg_qXX      error between them; useful, but a value, not an accuracy criterion.
#   norm_error  need the surrogate's predictive sigma, which depends on reg_method and
#   P95         is absent for many runs. A default that is silently unavailable half
#   DS          the time is worse than one that has to be requested, and std_metrics
#               is itself opt-in for the same reason.
_BASE_BOOTSTRAP_CRITERIA = ("r2", "nse", "rmse", "nrmse", "mean_error", "std_error")

_BOOTSTRAP_KEYS = ("n_boot", "seed", "level", "criteria")


# A quantile key, and the pattern that reads one back. Whole numbers keep the two-digit
# form the criteria have always used ('q05', 'q50', 'q95'), so every key in an existing
# validation_metrics.json is unchanged; a fraction keeps its decimals ('q02.5', 'q97.5',
# 'q00.5'). Fractions are supported rather than rejected because 2.5 and 97.5 are the
# bounds of a 95% interval - the interval most callers mean - and because this module
# already works in those percentiles for its own bootstrap level.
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
    """Every criterion name, for validating a bootstrap criteria list.

    The sigma-based names are included unconditionally. The config is parsed before it
    is known whether the surrogate returns a sigma, so asking to bootstrap P95 has to
    be accepted here; if no sigma turns up at run time the criterion is skipped for
    that output with a warning, exactly as the criterion itself is.
    """
    names = ["rmse", "nrmse", "mse", "r2", "nse", "mean_error", "std_error", "pearson_r"]
    names += list(STD_METRIC_NAMES)
    for q in quantiles:
        names += [f"hf_{q_key(q)}", f"sg_{q_key(q)}", f"{q_key(q)}_error"]
    return names


def default_bootstrap_criteria(quantiles=QUANTILES):
    """The criteria resampled when the caller names none; see _BASE_BOOTSTRAP_CRITERIA.

    Not a recommended subset and not everything available - just a small default. Pass
    `criteria` to bootstrap any of the names point_metric_names() returns, which costs
    less the fewer are asked for.
    """
    return list(_BASE_BOOTSTRAP_CRITERIA) + [f"{q_key(q)}_error" for q in quantiles]


def point_metrics(t_mat, p_mat, quantiles=QUANTILES, with_pearson=True, wanted=None):
    """Criteria that need only the simulator and surrogate values, per output location.

    Args:
        t_mat: array [mc_valid, n_obs], simulator outputs.
        p_mat: array [mc_valid, n_obs], surrogate outputs for the same inputs.
        quantiles: percentiles to compare between the two output distributions.
        with_pearson: False skips pearson_r (a python loop over n_obs). Ignored when
            `wanted` is given, which says so by naming pearson_r or not.
        wanted: None (default) computes every criterion; a collection of names skips
            the two costly ones - pearson_r and the percentile pairs - that nobody
            asked for, so a bootstrap over a short criteria list pays for a short list.
            The remaining criteria share vectorised intermediates and are computed
            whatever is asked for, since gating them would cost more than it saves.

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
        hf_key, sg_key, err_key = f'hf_{q_key(q)}', f'sg_{q_key(q)}', f'{q_key(q)}_error'
        if not _wants(wanted, hf_key, sg_key, err_key):
            continue
        q_t = np.percentile(t_mat, q, axis=0)
        q_p = np.percentile(p_mat, q, axis=0)
        out[hf_key] = q_t
        out[sg_key] = q_p
        out[err_key] = _safe_div(np.abs(q_t - q_p), q_t, mean_tol)

    # Pearson correlation coefficient R
    if ('pearson_r' in wanted) if wanted is not None else with_pearson:
        pearson_arr = np.full(n_obs, np.nan)
        var_p = np.var(p_mat, axis=0)
        p_tol = REL_EPS * np.nanmax(var_p) if var_p.size else 0.0
        for j in range(n_obs):
            if valid_var[j] and var_p[j] > p_tol:
                pearson_arr[j] = np.corrcoef(t_mat[:, j], p_mat[:, j])[0, 1]
        out['pearson_r'] = pearson_arr

    return out


def _predictive_arrays(p_mat, sm_std, center=None, band=None):
    """(center, lower, upper) of the predictive distribution, each shaped like p_mat.

    center defaults to p_mat and the band to center -/+ 1.96 sigma, which is exact for
    a normal predictive distribution. A log-scaled surrogate passes its own: there p_mat
    is the median of a lognormal, below its mean, and the symmetric band reaches far
    below zero and not far enough above (scaling.predictive_mean_and_interval).
    """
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

    Each of the three is a mean over the validation rows, so resampling rows is as
    valid for them as for the point-wise criteria and they can be bootstrapped the
    same way. They are kept in their own function only because they need a third
    array, which point_metrics does not take.

    Args:
        t_mat, p_mat: arrays [mc_valid, n_obs], simulator and surrogate outputs.
        sm_std: array [mc_valid, n_obs], the surrogate's predictive standard deviation.
        wanted: None for all three, or a collection of names to compute only those.
        center: array [mc_valid, n_obs], the predictive mean for norm_error and DS.
            Default p_mat, right for a normal predictive distribution.
        band: (lower, upper), arrays [mc_valid, n_obs], the central 95% predictive
            interval for P95. Default center -/+ 1.96 sm_std, exact only for a normal.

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


def bootstrap_ci(t_mat, p_mat, criteria, quantiles, n_boot, seed, level, sm_std=None,
                 center=None, band=None):
    """Percentile bootstrap confidence interval of each named criterion.

    The rows are resampled in PAIRS: the same indices index both t_mat and p_mat, so
    the randomness of which inputs were drawn is shared and cancels, and the interval
    reflects the surrogate's own error rather than the input sample.

    This quantifies sampling error only. It does not correct a bias 
    Args:
        sm_std: array [mc_valid, n_obs] or None. Needed only when `criteria` names one
            of STD_METRIC_NAMES; resampled in the same pairing as the other two.
        center, band: the predictive mean and (lower, upper) interval of
            std_metrics_for, or None for its defaults; resampled in the same pairing.

    Returns: dict {name: (low, high)}, each array(n_obs).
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
        criteria_dict[f'hf_{q_key(q)}'] = dict()
        criteria_dict[f'sg_{q_key(q)}'] = dict()
        criteria_dict[f'{q_key(q)}_error'] = dict()

    # keyed off the `bootstrap` parameter, which the loop below never rebinds
    if boot is not None:
        for name in boot['criteria']:
            criteria_dict[f'{name}_ci_low'] = dict()
            criteria_dict[f'{name}_ci_high'] = dict()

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

        # centre and band of the predictive distribution, when given (log scaling)
        center = pred_mean.get(key) if isinstance(pred_mean, dict) else None
        band = pred_interval.get(key) if isinstance(pred_interval, dict) else None

        # Norm error, P95, Dawid Score
        if do_std:
            for name, arr in std_metrics_for(t_mat, p_mat, sm_std,
                                             center=center, band=band).items():
                criteria_dict[name][key] = arr

        if boot is not None:
            # a sigma-based criterion is dropped for an output with no sigma, the same
            # way the criterion itself is, rather than failing the whole run. None is
            # in the default list, so reaching here means the caller asked by name.
            usable = [c for c in boot['criteria']
                      if do_std or c not in STD_METRIC_NAMES]
            skipped.update(set(boot['criteria']) - set(usable))
            ci = bootstrap_ci(t_mat, p_mat, usable, quantiles,
                               boot['n_boot'], boot['seed'], boot['level'],
                               sm_std=sm_std if do_std else None,
                               center=center, band=band)
            for name, (low, high) in ci.items():
                criteria_dict[f'{name}_ci_low'][key] = low
                criteria_dict[f'{name}_ci_high'][key] = high

    if skipped:
        warnings.warn(
            f"no bootstrap interval for {sorted(skipped)} on some outputs: these need "
            "the surrogate's predictive standard deviation, which was not available "
            "there. Pass sim_std with std_metrics=True, or drop them from "
            "bootstrap.criteria to silence this.",
            stacklevel=2,
        )

    return criteria_dict
