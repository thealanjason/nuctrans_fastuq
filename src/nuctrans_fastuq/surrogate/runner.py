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
from .validation import (QUANTILES, Q_KEY_PATTERN, q_from_key, q_key,
                         validation_error)
from .engine_io import save_engine

from .data_io import load_and_extract_data

from ..bayesvalidrox import (PyLinkForwardModel, ExpDesigns, Engine)


def _get_unique_path(base_path):
    """base_path, or base_path with _v2, _v3, ... if it already exists."""
    base_path = Path(base_path)
    if not base_path.exists():
        return base_path
    stem = base_path.stem
    suffix = base_path.suffix
    parent = base_path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}_v{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _build_summary_lines(method, n_tp, t_elapsed, val_metrics, output_names, times=None):
    """Lines for training_summary.txt. times: the time steps, to label the columns of the clip report."""
    lines = [
        f"Method          : {method}",
        f"Training points : {n_tp}",
        f"Training time   : {t_elapsed:.1f} s",
    ]
    if val_metrics is None:
        lines.append("\nNo validation data provided.")
        return lines

    lines.append("\nValidation metrics (mean over observation locations):")
    header = (f"{'Output':<20} {'R2':>8} {'RMSE':>12} {'nRMSE':>9} {'Pearson-R':>12} "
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
            f"{out:<20} {r2:>8.4f} {rmse:>12.4e} {nrmse_str:>9} {pearson_r:>12.4f} "
            f"{nse:>8.4f} {mean_err:>12.4e} {std_err:>10.4e}"
        )

    lines += _quantile_summary_lines(val_metrics, output_names)
    lines += _bounds_summary_lines(val_metrics, output_names)
    lines += _std_summary_lines(val_metrics, output_names)
    lines += _clip_summary_lines(val_metrics, output_names, times)
    return lines


def _clip_summary_lines(val_metrics, output_names, times=None):
    """Last tables (log scaling only): the fraction of validation predictions clipped to the training range.

    Per output (rows) and time step (columns), not averaged. Empty for the linear scalings, which are not clipped.
    """
    if 'clipped_below' not in val_metrics:  # linear scalings: nothing is clipped
        return []
    lines = ["", "Validation predictions clipped to the training range: fraction of the validation runs, "
                 "per output (rows) and time step (columns), not averaged."]
    titles = {"below": "Below the training minimum (raised to it)",
              "above": f"Above the training maximum + {LOG_CLIP_MARGIN:g} log units (lowered to it)"}
    for side in ("below", "above"):
        table = val_metrics[f"clipped_{side}"]
        n_t = max((np.size(v) for v in table.values()), default=0)
        times_ok = times is not None and np.size(times) == n_t
        labels = [f"t={t:g}" for t in np.ravel(times)] if times_ok else [f"t[{i}]" for i in range(n_t)]
        w = max([8] + [len(label) for label in labels])
        header = f"{'Output':<20}" + "".join(f" {label:>{w}}" for label in labels)
        lines += ["", f"{titles[side]}:", header, "-" * len(header)]
        for out in output_names:
            if out in table:
                lines.append(f"{out:<20}" + "".join(f" {v:>{w}.2%}" for v in np.atleast_1d(table[out])))
    return lines


def _quantile_summary_lines(val_metrics, output_names):
    """Second table: the percentile errors, with the bootstrap interval when present.

    Kept apart from the table above rather than widening it: the percentile criteria
    describe the output distribution (the bounds the forward UQ plots), not the
    accuracy of individual predictions, and they do not substitute for R².
    """
    # sorted by the number, not the string: 'q02.5' before 'q50' before 'q97.5'
    q_keys = sorted((k for k in val_metrics
                     if re.fullmatch(rf"{Q_KEY_PATTERN}_error", k)),
                    key=q_from_key)
    if not q_keys:
        return []
    has_ci = any(f"{k}_ci_low" in val_metrics for k in q_keys)
    width = 26 if has_ci else 13

    lines = ["", "Percentile errors, relative displacement of each bound "
                 "(mean over observation locations):"]
    if has_ci:
        lines.append("  [low, high] = bootstrap interval over the validation samples")
    header = f"{'Output':<20}" + "".join(f"{k:>{width}}" for k in q_keys)
    lines.append(header)
    lines.append("-" * len(header))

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
                cells.append(cell)
            lines.append(f"{out:<20}" + "".join(f"{c:>{width}}" for c in cells))

    return lines


def _quantiles_in(val_metrics, prefix):
    """The quantiles present in val_metrics under keys like 'hf_q95', sorted.

    Floats, since a quantile may be fractional ('hf_q02.5' -> 2.5).
    """
    found = []
    for key in val_metrics:
        if re.fullmatch(rf"{prefix}_{Q_KEY_PATTERN}", key):
            found.append(q_from_key(key))
    return sorted(found)


def _bounds_summary_lines(val_metrics, output_names):
    """Third table: each bound in physical units, and which way the surrogate moved it.

    `signed` is averaged the same way as the corresponding qXX_error, so the two are
    directly comparable: |signed| close to qXX_error means the displacement is
    systematic across output locations, while |signed| much smaller means the bound is
    displaced in different directions at different locations.
    """
    qs = _quantiles_in(val_metrics, "hf")
    if not qs:
        return []

    lines = ["", "Distribution bounds in physical units (mean over observation locations):",
             "  signed = (surrogate - simulator) / |simulator|, negative = surrogate bound too low"]
    header = f"{'Output':<20} {'q':>6} {'simulator':>13} {'surrogate':>13} {'signed':>9}"
    lines.append(header)
    lines.append("-" * len(header))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan output locations
        for out in output_names:
            if out not in val_metrics[f"hf_{q_key(qs[0])}"]:
                continue
            for q in qs:
                hf = np.asarray(val_metrics[f"hf_{q_key(q)}"][out], dtype=float)
                sg = np.asarray(val_metrics[f"sg_{q_key(q)}"][out], dtype=float)
                with np.errstate(divide='ignore', invalid='ignore'):
                    rel = np.where(np.abs(hf) > 0, (sg - hf) / np.abs(hf), np.nan)
                signed = np.nanmean(rel)
                signed_str = "-" if not np.isfinite(signed) else f"{signed * 100:+.1f}%"
                # 'g' so a whole quantile still prints as 5, not 5.0, and a
                # fractional one as 2.5
                lines.append(f"{out:<20} {q:>6g} {np.nanmean(hf):>13.4e} "
                             f"{np.nanmean(sg):>13.4e} {signed_str:>9}")
    return lines


# name, format, and what it means; only written when the criterion was computed.
# DS (the Dawid-Sebastiani score) is deliberately left out: it is still computed and
# still written to validation_metrics.json, but it is an unbounded score with no
# reference value, so a column of it in a glance-level table invites misreading.
_STD_CRITERIA = (
    ("P95", "{:>10.3f}",
     "fraction of simulator values inside the surrogate's central 95% predictive interval, ideal 0.95"),
    ("norm_error", "{:>12.4g}",
     "mean squared distance from the predictive mean in units of the surrogate's own sigma, ideal around 1"),
)


def _std_summary_lines(val_metrics, output_names):
    """Fourth table: the criteria that use the surrogate's own predicted sigma.

    These are the only criteria here that test the surrogate's predictive uncertainty
    rather than just its mean prediction, so they are what says whether that sigma is
    calibrated. They exist only when the surrogate returns a predictive standard
    deviation: a regression method that returns none (for example plain OLS) gives a
    sigma of zero, which shows up as P95 near 0 and a non-finite norm_error.
    """
    present = [(name, fmt, doc) for name, fmt, doc in _STD_CRITERIA
               if val_metrics.get(name)]
    if not present:
        return []

    lines = ["", "Predictive-uncertainty criteria (mean over observation locations):"]
    lines += [f"  {name:<11}= {doc}" for name, _, doc in present]
    header = f"{'Output':<20}" + "".join(
        f"{name:>12}" if name != "P95" else f"{name:>10}" for name, _, _ in present)
    lines.append(header)
    lines.append("-" * len(header))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan output locations
        for out in output_names:
            # an output whose std array was missing is absent from these, but keeps
            # every other criterion, so it is skipped here rather than in the caller
            if not any(out in val_metrics[name] for name, _, _ in present):
                continue
            cells = []
            for name, fmt, _ in present:
                if out not in val_metrics[name]:
                    cells.append(f"{'-':>12}" if name != "P95" else f"{'-':>10}")
                    continue
                cells.append(fmt.format(np.nanmean(val_metrics[name][out])))
            lines.append(f"{out:<20}" + "".join(cells))

    return lines


def _check_outputs_vary(outputs, min_varying_fraction=0.05):
    """Raise if an output varies in too few time steps to be fitted.

    outputs: {label: array(n_samples, n_timesteps)}
    """
    dead = []
    for label, arr in outputs.items():
        a = np.asarray(arr)
        if a.ndim == 1:
            a = a[:, None]
        varying = (a.var(axis=0) > 0).mean() if a.size else 0.0
        if varying <= min_varying_fraction:
            dead.append((label, varying))

    if not dead:
        return

    lines = [
        "These outputs barely vary across the training samples, so a surrogate "
        "cannot be fitted to them:",
    ]
    for label, frac in dead:
        lines.append(f"    {label}: only {frac:.1%} of time steps vary")
    lines += [
        "",
        "The usual cause is a depth pinned by a boundary condition - the source "
        "location is fixed by construction, so changing the parameters does not "
        "move it. Pick depths away from the source, where the response actually "
        "responds to the inputs.",
    ]
    raise ValueError("\n".join(lines))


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

    # 2. Load training and validation data
    if training_path is None or not Path(training_path).exists():
        raise FileNotFoundError(
            f"Training data path is required and must exist. Received: {training_path}"
        )

    X_train, train_output_at_x, _, t_values_array = load_and_extract_data(
        training_path, output_qoi, z_interest, t_interest,
        param_names=param_names, qoi=qoi,
        z_range=z_range, z_min_variance=z_min_variance,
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
        if Path(validation_path).exists():
            # Keep the same depths as training
            X_val, valid_y, _, _ = load_and_extract_data(
                validation_path, output_qoi, z_interest, t_interest,
                param_names=param_names, qoi=qoi,
                keep_keys=(list(train_output_at_x)
                           if train_output_at_x is not None else None),
                z_range=z_range, z_min_variance=z_min_variance,
            )
            if valid_y is not None and scaling_config is not None:
                valid_y = scale_data(valid_y, scaling_config)
        else:
            warnings.warn(
                f"Validation data path {validation_path} does not exist. Running with no validation.",
                UserWarning
            )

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
            warnings.warn(
                f"Number of training points provided ({num_tp}) is smaller than n_init ({n_init}). "
                f"{num_tp} points will be used.",
                UserWarning
            )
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
            train_range = scaled_range(train_output_at_x)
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
        val_metrics = validation_error(true_y=valid_y_phys, sim_y=y_pred_phys, sim_std=y_std_phys, std_metrics=True,
                                       quantiles=val_settings.get("quantiles") or QUANTILES,
                                       bootstrap=val_settings.get("bootstrap"),
                                       pred_mean=pred_mean, pred_interval=pred_interval)
        for side, fractions in clipped.items():  # {output: [time]}, the fraction of the validation runs
            val_metrics[f'clipped_{side}'] = fractions
        with open(output_path / "validation_metrics.json", "w", encoding="utf-8") as f:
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
    summary_path = _get_unique_path(output_path / "training_summary.txt")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if verbose:
        print(f"Metamodel engine trained and saved to {engine_file}")
        
    return engine
