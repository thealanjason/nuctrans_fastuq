"""
runner.py - Train a BayesValidRox surrogate on OGS results.
"""
import json
import re
import yaml
from pathlib import Path
import warnings
import numpy as np
import time

from . import prepare_data
from .scaling import (fit_scaling, scale_data, descale_data, descale_prediction, predictive_mean_and_interval,
                      clip_scaled, clipped_fraction, scaled_range, LOG_CLIP_MARGIN)
from .validation import (QUANTILES, Q_KEY_PATTERN, q_from_key,
                         validation_error)
from .engine_io import check_savable, has_predictive_std, save_engine

from .data_io import load_and_extract_data

from ..bayesvalidrox import (PyLinkForwardModel, ExpDesigns, Engine, GPESkl, PCE)


def _build_summary_lines(method, n_tp, t_elapsed, val_metrics, output_names, times=None):
    """Lines for training_summary.txt. times: the time steps, to label the per-time columns."""
    lines = [
        f"Method          : {method}",
        f"Training points : {n_tp}",
        f"Training time   : {t_elapsed:.1f} s",
    ]
    if val_metrics is None:
        lines.append("\nNo validation data provided.")
        return lines

    lines.append("\nValidation metrics (mean over the time steps):")
    nw = _name_width(output_names)
    header = (f"{'Output':<{nw}} {'R2':>8} {'RMSE':>12} {'nRMSE':>9} {'Pearson-R':>12} "
              f"{'NSE':>8} {'Mean Err':>12} {'Std Err':>10}")
    lines.append(header)
    lines.append("-" * len(header))
    for out in output_names:
        if out not in val_metrics.get('r2', {}):
            continue
        r2        = np.nanmean(val_metrics['r2'][out])
        rmse      = np.nanmean(val_metrics['rmse'][out])
        pearson_r = np.nanmean(val_metrics['pearson_r'][out])
        nse       = np.nanmean(val_metrics['nse'][out])
        # nanmean: early time steps have zero concentration, so these are nan there
        mean_err  = np.nanmean(val_metrics['mean_error'][out])
        std_err   = np.nanmean(val_metrics['std_error'][out])
        # nRMSE is relative to the mean, so it is undefined wherever that mean is ~0
        nrmse     = np.nanmean(val_metrics['nrmse'][out]) if 'nrmse' in val_metrics else np.nan
        nrmse_str = "-" if not np.isfinite(nrmse) else f"{nrmse * 100:.1f}%"
        lines.append(
            f"{out:<{nw}} {r2:>8.4f} {rmse:>12.4e} {nrmse_str:>9} {pearson_r:>12.4f} "
            f"{nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}"
        )

    lines += _quantile_summary_lines(val_metrics, output_names)
    lines += _std_summary_lines(val_metrics, output_names)
    lines += _per_time_summary_lines(val_metrics, output_names, times)
    lines += _clip_summary_lines(val_metrics, output_names, times)
    return lines


def _floats(values):
    return np.atleast_1d(np.asarray(values, dtype=float))


def _num(v, spec, factor=1, suffix=""):
    """factor * v with spec and suffix; '-' where v is not finite."""
    return f"{v * factor:{spec}}{suffix}" if np.isfinite(v) else "-"


def _name_width(names):
    """Width of the Output column: 20, or wider for long names (e.g. aggregated zone labels)."""
    return max([20] + [len(str(n)) + 1 for n in names])


def _time_table(title, rows, times=None):
    """title, then the table of rows {output: [cell per time step]}."""
    n_t = max((len(r) for r in rows.values()), default=0)
    labels = ([f"t={t:g}" for t in np.ravel(times)] if times is not None and np.size(times) == n_t
              else [f"t[{i}]" for i in range(n_t)])
    w = max([8] + [len(s) for s in labels] + [len(c) for r in rows.values() for c in r])
    nw = _name_width(rows)
    header = f"{'Output':<{nw}}" + "".join(f" {s:>{w}}" for s in labels)
    return ["", f"{title}:", header, "-" * len(header)] + [
        f"{out:<{nw}}" + "".join(f" {c:>{w}}" for c in r) for out, r in rows.items()]


# The criteria of the first table: (key, title, format spec[, factor, suffix])
_MAIN_CRITERIA = (
    ("r2", "R2", ".4f"),
    ("rmse", "RMSE", ".4e"),
    ("nrmse", "nRMSE", ".1f", 100, "%"),
    ("pearson_r", "Pearson-R", ".4f"),
    ("nse", "NSE", ".4f"),
    ("mean_error", "Mean Err", ".4e"),
    ("std_error", "Std Err", ".4e"),
)


def _undefined(share):
    """' 33% undef.' after an interval whose bootstrap left out replicates in which the criterion is undefined."""
    if not np.isfinite(share) or share <= 0:
        return ""
    return f" {'<1' if share < 0.005 else f'{100 * share:.0f}'}% undef."


def _per_time_summary_lines(val_metrics, output_names, times=None):
    """One table per criterion above, per output and time step, with [low, high] where bootstrapped
    (and the share of the replicates left out of it as undefined, where there are any)."""
    def table(key, title, spec, factor=1, suffix=""):
        lo, hi = val_metrics.get(f"{key}_ci_low", {}), val_metrics.get(f"{key}_ci_high", {})
        und = val_metrics.get(f"{key}_ci_undefined", {})
        rows = {}
        for out in output_names:
            if out not in val_metrics[key]:
                continue
            cells = [_num(v, spec, factor, suffix) for v in _floats(val_metrics[key][out])]
            if out in lo and out in hi:  # without the suffix, as in the table of means: 3.1% [1.4,8.9]
                shares = _floats(und[out]) if out in und else np.zeros(len(cells))
                cells = [c + (f" [{_num(a, spec, factor)},{_num(b, spec, factor)}]{_undefined(u)}"
                              if np.isfinite(a) and np.isfinite(b) else "")
                         for c, a, b, u in zip(cells, _floats(lo[out]), _floats(hi[out]), shares)]
            rows[out] = cells
        return _time_table(f"{title} ([low, high] = bootstrap interval)" if lo else title, rows, times)

    lines = []
    for key, *fmt in _MAIN_CRITERIA:
        if key in val_metrics:
            lines += table(key, *fmt)

    for k in sorted((k for k in val_metrics if re.fullmatch(rf"{Q_KEY_PATTERN}_error", k)), key=q_from_key):
        lines += table(k, f"{k}, relative displacement of the bound", ".1f", 100, "%")

    for name, spec, _ in _STD_CRITERIA:
        if val_metrics.get(name):
            lines += table(name, name, spec)

    head = ["", "Per time step: the criteria above for each output (rows) and time step (columns), not averaged."]
    if any("% undef." in line for line in lines):
        head.append("  n% undef. after an interval: the criterion is undefined in n% of the bootstrap replicates (e.g. the "
                    "simulator's bound is 0 in them); the interval comes from the other replicates only, so it can be too narrow.")
    return head + lines


def _clip_summary_lines(val_metrics, output_names, times=None):
    """The fraction of validation predictions clipped, per output and time step (log scaling only)."""
    if 'clipped_below' not in val_metrics:
        return []
    lines = ["", "Validation predictions clipped to the training range: fraction of the validation runs, "
                 "per output (rows) and time step (columns), not averaged."]
    titles = {"below": "Below the training minimum (raised to it)",
              "above": f"Above the training maximum + {LOG_CLIP_MARGIN:g} log units (lowered to it)"}
    for side in ("below", "above"):
        table = val_metrics[f"clipped_{side}"]
        rows = {out: [f"{v:.2%}" for v in _floats(table[out])] for out in output_names if out in table}
        lines += _time_table(titles[side], rows, times)
    return lines


def _quantile_summary_lines(val_metrics, output_names):
    """The percentile errors, with the bootstrap interval when present."""
    # sorted by the number, not the string: 'q02.5' before 'q50' before 'q97.5'
    q_keys = sorted((k for k in val_metrics
                     if re.fullmatch(rf"{Q_KEY_PATTERN}_error", k)),
                    key=q_from_key)
    if not q_keys:
        return []
    has_ci = any(f"{k}_ci_low" in val_metrics for k in q_keys)
    width = 26 if has_ci else 13

    lines = ["", "Percentile errors, relative displacement of each bound "
                 "(mean over the time steps):"]
    if has_ci:
        lines.append("  [low, high] = mean of the per-time bootstrap intervals, not an interval of the mean "
                     "itself (per time step: see the tables below)")
    nw = _name_width(output_names)
    header = f"{'Output':<{nw}}" + "".join(f"{k:>{width}}" for k in q_keys)
    lines.append(header)
    lines.append("-" * len(header))

    starred = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan output locations
        for out in output_names:
            if out not in val_metrics[q_keys[0]]:
                continue
            cells = []
            for k in q_keys:
                val = np.nanmean(val_metrics[k][out])
                cell = "-" if not np.isfinite(val) else f"{val * 100:.1f}%"
                lo_key, hi_key = f"{k}_ci_low", f"{k}_ci_high"
                if lo_key in val_metrics and out in val_metrics[lo_key]:
                    lo = np.nanmean(val_metrics[lo_key][out])
                    hi = np.nanmean(val_metrics[hi_key][out])
                    if np.isfinite(lo) and np.isfinite(hi):
                        cell += f" [{lo * 100:.1f},{hi * 100:.1f}]"
                        if np.any(_floats(val_metrics.get(f"{k}_ci_undefined", {}).get(out, 0.0)) > 0):
                            cell += "*"
                            starred = True
                cells.append(cell)
            lines.append(f"{out:<{nw}}" + "".join(f"{c:>{width}}" for c in cells))

    if starred:
        lines.append("  * at some time steps the interval leaves out bootstrap replicates in which the criterion is "
                     "undefined (see n% undef. in the per-time tables below)")
    return lines


# (name, format spec, description). DS is left out of the summary (unbounded, no reference
# value); it is still in validation_metrics.json.
_STD_CRITERIA = (
    ("P95", ".3f",
     "fraction of simulator values inside the surrogate's central 95% predictive interval, ideal 0.95"),
    ("norm_error", ".4g",
     "mean squared distance from the predictive mean in units of the surrogate's own sigma, ideal around 1"),
)


def _std_summary_lines(val_metrics, output_names):
    """P95 and norm_error: whether the surrogate's own sigma is calibrated (when computed)."""
    present = [(name, fmt, doc) for name, fmt, doc in _STD_CRITERIA
               if val_metrics.get(name)]
    if not present:
        return []

    lines = ["", "Predictive-uncertainty criteria (mean over the time steps):"]
    lines += [f"  {name:<11}= {doc}" for name, _, doc in present]
    widths = [10 if name == "P95" else 12 for name, _, _ in present]
    nw = _name_width(output_names)
    header = f"{'Output':<{nw}}" + "".join(f"{name:>{w}}" for (name, _, _), w in zip(present, widths))
    lines.append(header)
    lines.append("-" * len(header))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan output locations
        for out in output_names:
            # outputs without a sigma have no entry here
            if not any(out in val_metrics[name] for name, _, _ in present):
                continue
            cells = [_num(np.nanmean(val_metrics[name][out]), spec) if out in val_metrics[name] else "-"
                     for name, spec, _ in present]
            lines.append(f"{out:<{nw}}" + "".join(f"{c:>{w}}" for c, w in zip(cells, widths)))

    return lines


def _check_outputs_vary(outputs):
    """Raise if an output has the same value in every training run at every time step: there is nothing to fit.

    An output that varies at some time steps only (e.g. a deep node the nuclide reaches at the last time step) is
    fitted: every (output, time step) pair gets its own fit, and a step where all runs agree gets a constant one.
    So the result does not depend on how many time steps t_interest asks for.

    outputs: {label: array(n_samples, n_timesteps)}
    """
    dead = []
    for label, arr in outputs.items():
        a = np.asarray(arr)
        if a.ndim == 1:
            a = a[:, None]
        if not a.size or not np.any(a.var(axis=0) > 0):
            dead.append(label)

    if not dead:
        return

    lines = [
        "These outputs have the same value in every training run at every time step, "
        "so a surrogate cannot be fitted to them:",
    ]
    lines += [f"    {label}" for label in dead]
    lines += [
        "",
        "The usual cause is a depth pinned by a boundary condition - the source "
        "location is fixed by construction, so changing the parameters does not "
        "change it. Pick depths away from the source, where the response actually "
        "responds to the inputs. (Outputs that vary at some time steps only are fine.)",
    ]
    raise ValueError("\n".join(lines))


# pce_reg_method values BayesValidRox 2.2.0 gets wrong (case does not matter), with the reason
_REFUSED_REG_METHODS = {
    "ebl": "a PCE fitted with EBL cannot be evaluated (EBLinearRegression keeps every basis term, the PCE only its "
           "nonzero ones)",
    "sgdr": "BayesValidRox marks an SGDR PCE as giving a predictive std, but the std is always 0",
}


def _check_supported(meta_model):
    """Raise before the training for a setting BayesValidRox 2.2.0 gets wrong. RQ: scikit-learn's RationalQuadratic
    has one length scale, but with isotropy False BayesValidRox gives it one per input and the fit fails."""
    if isinstance(meta_model, PCE):
        reason = _REFUSED_REG_METHODS.get(str(meta_model.pce_reg_method).lower())
        if reason:
            raise ValueError(f"PCE reg_method '{meta_model.pce_reg_method}' is not offered: {reason}. "
                             "Use another reg_method, such as FastARD.")
    if isinstance(meta_model, GPESkl):
        if meta_model._auto_select:
            raise ValueError("GP auto_select is not offered: it also tries the RQ kernel, which BayesValidRox cannot "
                             "train with isotropy: false. Set auto_select: false and kernel_type RBF or Matern.")
        if str(meta_model._kernel_type).upper() == "RQ":
            raise ValueError("GP kernel_type 'RQ' is not offered: BayesValidRox cannot train it with "
                             "isotropy: false. Use kernel_type RBF or Matern.")


def train_surrogate(
    meta_model_opts,
    exp_design_opts=None,
    parameters_path="sampling/input/sampling_config.yaml",
    scenario_dir=None,          # output/{Case}/
    config_path=None,       # model config, optional
    training_path=None,
    validation_path=None,
    output_qoi="I-129",
    z_interest=None,
    t_interest=None,
    n_init=500,
    sampling_method=None,  # 'user' or 'sobol'; None -> 'user' when there is training data
    parallel=False,
    verbose=True,
    transform=None,
    qoi=None,            # floor, factor, signed (data_io.QOI_DEFAULT)
    z_range=None,        # (top, bottom) depth window or list of intervals
    z_min_variance=None, # drop depths that do not vary across samples
    engine_path=None,    # where to save engine.h5 (Experiment.engine_path)
    scenario=None,       # scenario name, stored in the engine file
    engine_settings=None,  # settings that define the engine, stored in the engine file
    seed=None,           # seeds the random draws that set the input moments and bounds
    validation=None,     # validation criteria settings (Experiment.validation)
):
    """Load the data, set up the input space and train the surrogate.

    Returns the trained BayesValidRox Engine.
    """
    parameters_path = Path(parameters_path)
    if scenario_dir is None:
        raise ValueError(
            "scenario_dir is required: pass output/{Case}/, the folder holding "
            "rock_data/, geometry/ and the nuclide_*_data/ folders."
        )
    scenario_dir = Path(scenario_dir)
    if seed is None:
        raise ValueError("seed is required: the input moments and bounds are drawn at random.")
    np.random.seed(seed)  # chaospy draws from the global numpy generator

    # 1. Load the sampling config (which parameters are uncertain)
    with open(parameters_path, "r") as f:
        uncertain_parameters = yaml.safe_load(f)

    # Parameter order from the config; X columns and marginals both follow it
    param_names = prepare_data.get_param_names_from_config(uncertain_parameters)

    # Sampled geometry: the interfaces that are not sampled stay at their nominal depths
    interfaces = None
    if any(p.startswith("geometry_rock_interface_") for p in param_names):
        from .geometry import read_interfaces
        try:
            interfaces = read_interfaces(scenario_dir)
        except FileNotFoundError:
            pass  # boundary names are then resolved against the sampled interfaces only

    # 2. Load training and validation data
    if training_path is None or not Path(training_path).exists():
        raise FileNotFoundError(
            f"Training data path is required and must exist. Received: {training_path}"
        )
    if validation_path is not None and not Path(validation_path).exists():
        raise FileNotFoundError(f"Validation data not found: {validation_path}")

    X_train, train_output_at_x, _, t_values_array = load_and_extract_data(
        training_path, output_qoi, z_interest, t_interest,
        param_names=param_names, qoi=qoi,
        z_range=z_range, z_min_variance=z_min_variance, interfaces=interfaces,
    )

    if train_output_at_x is not None:
        # If n_init caps the training samples, check variance on the actual training slice
        var_thresh = z_min_variance if z_min_variance is not None else 1e-30
        if n_init is not None and X_train is not None and n_init < X_train.shape[0]:
            flat_keys = [
                k for k, v in train_output_at_x.items()
                if np.asarray(v[:n_init]).var(axis=0).max() <= var_thresh
            ]
            if flat_keys:
                print(f"  z_interest: dropped {len(flat_keys)} depths with variance <= {var_thresh:g} "
                      f"in the first {n_init} training samples.")
                for k in flat_keys:
                    del train_output_at_x[k]

        _check_outputs_vary(train_output_at_x)

    # Output scaling, if a transform is set
    scaling_config = None
    if transform is not None and transform != 'none':
        scaling_config = fit_scaling(train_output_at_x, scale_type=transform)
        if train_output_at_x is not None:
            train_output_at_x = scale_data(train_output_at_x, scaling_config)
        
    X_val, valid_y = None, None
    if validation_path is not None:
        # Keep the same depths as training
        X_val, valid_y, _, t_valid = load_and_extract_data(
            validation_path, output_qoi, z_interest, t_interest,
            param_names=param_names, qoi=qoi,
            keep_keys=(list(train_output_at_x)
                       if train_output_at_x is not None else None),
            z_range=z_range, z_min_variance=z_min_variance, interfaces=interfaces,
        )
        # each file picks its own nearest time steps: they must be the training ones
        if valid_y is not None and t_values_array is not None and not (
                np.shape(t_valid) == np.shape(t_values_array) and np.allclose(t_valid, t_values_array, rtol=1e-6)):
            raise ValueError(f"The validation data has other time steps than the training data: "
                             f"{np.ravel(t_valid).tolist()} vs {np.ravel(t_values_array).tolist()} years.")
        if valid_y is not None and scaling_config is not None:
            valid_y = scale_data(valid_y, scaling_config)

    # 3. Forward model. Never called, but BVR's Engine needs one.
    model = PyLinkForwardModel()
    model.link_type = "Function"
    model.py_file = "runner"
    model.name = "OGSModel"

    # Output names
    if X_train is not None:
        output_names = list(train_output_at_x.keys())
    else:
        output_names = prepare_data.get_output_names(z_interest, t_interest, output_qoi)

    model.output.names = output_names
    model.func_args = {
        "uncertain_parameters": uncertain_parameters,
        "param_names": param_names,
        "z_interest": z_interest,
        "t_interest": t_interest,
        "default_qoi": output_qoi,
    }

    # 4. Input space (marginals), from the case's data folders
    inputs = prepare_data.create_input_space(uncertain_parameters, scenario_dir)

    # Give the inputs to the metamodel
    if callable(meta_model_opts):
        meta_model_opts = meta_model_opts(inputs)
    else:
        meta_model_opts.input_obj = inputs
    _check_supported(meta_model_opts)  # before training: settings BayesValidRox gets wrong
    check_savable(meta_model_opts)  # before training: engine.h5 can hold only some surrogates

    # 5. Experimental design
    if callable(exp_design_opts):
        exp_design = exp_design_opts(inputs)
    elif exp_design_opts is not None:
        exp_design = exp_design_opts
        exp_design.input_object = inputs
    else:
        if sampling_method is None:
            sampling_method = 'user' if X_train is not None else 'sobol'
            
        n_init_samples = n_init if n_init is not None else (X_train.shape[0] if X_train is not None else 1)
        exp_design = ExpDesigns(
            input_object=inputs,
            sampling_method=sampling_method,
            n_init_samples=n_init_samples
        )
        
    # Put the training and validation data into exp_design
    if X_train is not None:
        if hasattr(exp_design, 'n_init_samples') and exp_design.n_init_samples is not None:
            n_init = exp_design.n_init_samples
            
        num_tp = X_train.shape[0]
        if n_init is None:
            n_init = num_tp
        elif num_tp < n_init:
            # printed: BayesValidRox switches warnings off when it is imported
            print(f"Number of training points provided ({num_tp}) is smaller than n_init ({n_init}). "
                  f"{num_tp} points will be used.")
            n_init = num_tp

        exp_design.n_init_samples = n_init
        exp_design.n_max_samples = n_init
        exp_design.x = X_train[0:n_init, :]
        exp_design.y = {}
        for key in model.output.names:
            exp_design.y[key] = train_output_at_x[key][0:n_init, :]
        exp_design.y['x_values'] = t_values_array

    if X_val is not None:
        exp_design.x_valid = X_val
        exp_design.y_valid = valid_y

    print(f'Training surrogate with {exp_design.x.shape[0]} points.')

    # 6. Train
    engine = Engine(meta_model_opts, model, exp_design)
    engine.scaling_config = scaling_config
    t_start = time.time()
    engine.train_normal(parallel=parallel, verbose=verbose)
    t_elapsed = time.time() - t_start

    # 7. Save
    if engine_path is None:
        raise ValueError("engine_path is required: provide the destination path for engine.h5.")
    engine_file = Path(engine_path)
    output_path = engine_file.parent
    output_path.mkdir(parents=True, exist_ok=True)
    save_engine(engine, engine_file, scenario=scenario, engine_name=output_path.name,
                output_qoi=output_qoi, settings=engine_settings)

    # 8. Validation metrics
    val_metrics = None
    if X_val is not None:
        y_pred, y_std = engine.eval_metamodel(X_val)
        # Back to physical units
        clipped = {}
        pred_mean = pred_interval = None  # no scaling: the prediction is normal, the defaults are exact
        if scaling_config is not None:
            # the samples the engine was trained on (n_init may leave some out), as a loaded engine clips
            train_range = scaled_range({d: engine.exp_design.y[d] for d in engine.out_names})
            clipped = clipped_fraction(y_pred, scaling_config, train_range)  # log only, else empty
            y_pred = clip_scaled(y_pred, scaling_config, train_range)  # log: no overshoot
            y_pred_phys, y_std_phys = descale_prediction(y_pred, y_std, scaling_config)  # median, exact std
            # exact mean and 95% band of the prediction (log: lognormal), for norm_error, DS and P95
            pred_mean, pred_interval = predictive_mean_and_interval(y_pred, y_std, scaling_config)
            valid_y_phys = descale_data(valid_y, scaling_config)
        else:
            y_pred_phys = y_pred
            y_std_phys = y_std
            valid_y_phys = valid_y
        val_settings = validation or {}
        # OLS, LARS, OMP, ... give no predictive std (BayesValidRox returns 0): no norm_error, P95 and DS then,
        # rather than a P95 of 0 from a band of width 0
        has_std = has_predictive_std(engine.meta_model)
        val_metrics = validation_error(true_y=valid_y_phys, sim_y=y_pred_phys,
                                       sim_std=y_std_phys if has_std else None, std_metrics=has_std,
                                       quantiles=val_settings.get("quantiles") or QUANTILES,
                                       bootstrap=val_settings.get("bootstrap"),
                                       pred_mean=pred_mean, pred_interval=pred_interval)
        for side, fractions in clipped.items():  # {output: [time]}, the fraction of the validation runs
            val_metrics[f'clipped_{side}'] = fractions
    # engine.h5 was just replaced: the metrics and the summary describe this engine only
    metrics_path = output_path / "validation_metrics.json"
    if val_metrics is None:
        metrics_path.unlink(missing_ok=True)
    else:
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(val_metrics, f, indent=2, default=lambda o: np.asarray(o).tolist())

    # 9. training_summary.txt (GPs have no pce_reg_method, so show the kernel)
    _reg_str     = (getattr(engine.meta_model, 'pce_reg_method', '')
                    or str(getattr(engine.meta_model, '_kernel_type', '') or ''))
    method_str   = f"{getattr(engine.meta_model, 'meta_model_type', 'PCE')} / {_reg_str}"
    n_tp         = engine.exp_design.x.shape[0]
    lines        = _build_summary_lines(method_str, n_tp, t_elapsed, val_metrics, engine.out_names,
                                        times=t_values_array)
    if verbose:
        print("\n".join(lines))
    (output_path / "training_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verbose:
        print(f"Metamodel engine trained and saved to {engine_file}")
        
    return engine
