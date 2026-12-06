import numpy as np
import pytest

from nuctrans_fastuq.surrogate.scaling import (descale_data, descale_prediction,
                                               predictive_mean_and_interval)
from nuctrans_fastuq.surrogate.validation import (check_bootstrap, point_metric_names,
                                                  q_from_key, q_key, validation_error)


def test_metrics_for_small_qoi():
    rng = np.random.default_rng(0)
    t = rng.random((20, 3)) * 1e-9
    out = validation_error({"A": t}, {"A": t + 1e-12 * rng.random((20, 3))})
    assert np.all(np.isfinite(out["r2"]["A"]))


def _skewed(n=100, seed=0):
    """A right-skewed single-column output, like a release rate."""
    return np.exp(np.random.default_rng(seed).normal(0, 1, (n, 1)))


def test_existing_criteria_unchanged_without_new_kwargs():
    """The refactor must not move any pre-existing number, nor drop a key."""
    rng = np.random.default_rng(1)
    t = rng.random((40, 5))
    p = t + 0.05 * rng.standard_normal((40, 5))
    out = validation_error({"A": t}, {"A": p})

    for key in ("rmse", "mse", "nse", "r2", "pearson_r", "mean_error", "std_error"):
        assert key in out

    res = t - p
    assert np.allclose(out["rmse"]["A"], np.sqrt(np.mean(res ** 2, axis=0)))
    assert np.allclose(out["mse"]["A"], np.mean(res ** 2, axis=0))
    assert np.allclose(out["nse"]["A"], out["r2"]["A"], equal_nan=True)
    expected_r2 = 1 - np.sum(res ** 2, axis=0) / np.sum((t - t.mean(axis=0)) ** 2, axis=0)
    assert np.allclose(out["r2"]["A"], expected_r2)
    assert np.allclose(out["mean_error"]["A"],
                       np.abs(t.mean(axis=0) - p.mean(axis=0)) / np.abs(t.mean(axis=0)))


def test_nrmse_is_rmse_over_the_mean_of_the_validation_data():
    """Pins the denominator: the mean of the simulator values, not the range or the std."""
    rng = np.random.default_rng(2)
    t = rng.random((40, 5)) + 1.0
    p = t + 0.05 * rng.standard_normal((40, 5))
    out = validation_error({"A": t}, {"A": p})

    expected = np.sqrt(np.mean((t - p) ** 2, axis=0)) / np.abs(t.mean(axis=0))
    assert np.allclose(out["nrmse"]["A"], expected)

    # not the other two conventions, which would give different numbers here
    by_range = np.sqrt(np.mean((t - p) ** 2, axis=0)) / np.ptp(t, axis=0)
    by_std = np.sqrt(np.mean((t - p) ** 2, axis=0)) / t.std(axis=0)
    assert not np.allclose(out["nrmse"]["A"], by_range)
    assert not np.allclose(out["nrmse"]["A"], by_std)


def test_nrmse_is_invariant_to_a_rescaling_of_the_output():
    """Why it is reported at all: comparable across output times of different magnitude.
    The same relative error gives the same nRMSE whether the release rate is 1e-7 or 1."""
    rng = np.random.default_rng(3)
    t = rng.random((30, 4)) + 1.0
    p = t * 1.1
    small = validation_error({"A": t * 1e-9}, {"A": p * 1e-9})
    large = validation_error({"A": t * 1e3}, {"A": p * 1e3})

    assert np.allclose(small["nrmse"]["A"], large["nrmse"]["A"])
    # the unnormalised RMSE does not have this property
    assert not np.allclose(small["rmse"]["A"], large["rmse"]["A"])


def test_nrmse_is_nan_where_the_simulator_mean_is_zero():
    """Before the nuclide arrives the output is zero at every sample, so a relative
    error has no denominator. That must be nan, never a large finite number."""
    t = np.zeros((20, 3))
    t[:, 2] = np.exp(np.random.default_rng(4).normal(0, 1, 20))  # only the last varies
    out = validation_error({"A": t}, {"A": t + 1e-9})

    assert np.all(np.isnan(out["nrmse"]["A"][:2]))
    assert np.isfinite(out["nrmse"]["A"][2])


def test_nrmse_is_a_known_criterion_and_bootstrapped_by_default():
    assert "nrmse" in point_metric_names()
    assert "nrmse" in check_bootstrap(True)["criteria"]

    t = _skewed()
    p = t + np.random.default_rng(6).normal(0, 0.2 * t.std(), t.shape)
    out = validation_error({"A": t}, {"A": p}, bootstrap={"n_boot": 200, "seed": 1})
    low, high = out["nrmse_ci_low"]["A"][0], out["nrmse_ci_high"]["A"][0]
    assert low <= out["nrmse"]["A"][0] <= high


def test_quantile_keys_present_and_bounds_recorded():
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.1})
    for q in (5, 50, 95):
        assert f"q{q:02d}_error" in out
        assert f"hf_q{q:02d}" in out
        assert f"sg_q{q:02d}" in out
    # the bounds are the simulator's and the surrogate's own percentiles
    assert np.allclose(out["hf_q95"]["A"], np.percentile(t, 95, axis=0))
    assert np.allclose(out["sg_q95"]["A"], np.percentile(t * 1.1, 95, axis=0))


def test_uniform_bias_displaces_every_quantile_equally():
    """A +5% bias everywhere moves all three bounds by exactly 5%. Pins the definition."""
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.05})
    for q in (5, 50, 95):
        assert np.allclose(out[f"q{q:02d}_error"]["A"], 0.05)
    assert np.allclose(out["mean_error"]["A"], 0.05)


def test_quantile_errors_are_distributional_not_per_sample():
    """Scrambling destroys every pairing but not the set of values: the percentile
    errors must not notice, while R2 collapses. This is why they do not replace R2."""
    t = _skewed()
    scrambled = np.random.default_rng(5).permutation(t)
    out = validation_error({"A": t}, {"A": scrambled})
    for q in (5, 50, 95):
        assert out[f"q{q:02d}_error"]["A"][0] < 1e-12
    assert out["r2"]["A"][0] < 0.5


def test_q95_catches_a_tail_only_bias_that_q50_cannot():
    """20% low in the top 20% of samples: the bound moves, the median does not."""
    t = _skewed()
    p = np.where(t >= np.percentile(t, 80), t * 0.80, t)
    out = validation_error({"A": t}, {"A": p})
    assert out["q95_error"]["A"][0] > 0.15
    assert out["q50_error"]["A"][0] < 1e-12


def test_body_only_bias_leaves_q95_perfect():
    """The converse: 50% low below the 80th percentile scores a perfect q95_error
    while mean_error is large. Neither group of criteria replaces the other."""
    t = _skewed()
    p = np.where(t < np.percentile(t, 80), t * 0.5, t)
    out = validation_error({"A": t}, {"A": p})
    assert out["q95_error"]["A"][0] < 1e-12
    assert out["mean_error"]["A"][0] > 0.2


def test_no_bootstrap_keys_by_default():
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.05})
    assert not [k for k in out if k.endswith("_ci_low") or k.endswith("_ci_high")]


def test_bootstrap_interval_brackets_the_point_estimate():
    t = _skewed()
    p = t + np.random.default_rng(7).normal(0, 0.2 * t.std(), t.shape)
    out = validation_error({"A": t}, {"A": p}, bootstrap={"n_boot": 300, "seed": 1})
    for name in ("r2", "q05_error", "q50_error", "q95_error"):
        low = out[f"{name}_ci_low"]["A"][0]
        high = out[f"{name}_ci_high"]["A"][0]
        point = out[name]["A"][0]
        assert low <= high
        assert low <= point <= high, (name, low, point, high)


def test_bootstrap_is_reproducible_and_seed_dependent():
    t = _skewed()
    p = t + np.random.default_rng(8).normal(0, 0.2 * t.std(), t.shape)
    kw = {"n_boot": 200, "criteria": ["q95_error"]}
    a = validation_error({"A": t}, {"A": p}, bootstrap={**kw, "seed": 1})
    b = validation_error({"A": t}, {"A": p}, bootstrap={**kw, "seed": 1})
    c = validation_error({"A": t}, {"A": p}, bootstrap={**kw, "seed": 2})
    assert np.allclose(a["q95_error_ci_low"]["A"], b["q95_error_ci_low"]["A"])
    assert not np.allclose(a["q95_error_ci_low"]["A"], c["q95_error_ci_low"]["A"])


def test_bootstrap_criteria_selection():
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.1},
                           bootstrap={"n_boot": 50, "criteria": ["q95_error"]})
    assert "q95_error_ci_low" in out
    assert "r2_ci_low" not in out


def test_bootstrap_true_uses_defaults():
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.05}, bootstrap=True)
    assert "q95_error_ci_low" in out and "r2_ci_low" in out
    assert "pearson_r_ci_low" not in out  # excluded by default: python loop per node


def test_every_criterion_the_bootstrap_accepts_can_actually_be_bootstrapped():
    """The default list is not a recommended subset: a caller reporting any criterion
    must be able to report its interval. So every accepted name has to come back."""
    rng = np.random.default_rng(12)
    t = np.exp(rng.normal(0, 1, (60, 3)))
    p = t + 0.1 * rng.standard_normal(t.shape)
    std = np.full_like(t, 0.1)

    names = point_metric_names()
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True,
                           bootstrap={"n_boot": 40, "criteria": names})
    for name in names:
        assert f"{name}_ci_low" in out, f"{name} is accepted but produced no interval"
        assert "A" in out[f"{name}_ci_low"], f"{name} interval missing for output A"
        low = out[f"{name}_ci_low"]["A"]
        high = out[f"{name}_ci_high"]["A"]
        assert np.all(low <= high), name


def test_sigma_based_criteria_are_bootstrappable():
    """P95, norm_error and DS are means over the validation rows, so the paired
    resampling applies to them too. They used to be rejected outright. They are
    requestable but not in the default list, since a sigma is often absent."""
    for name in ("P95", "norm_error", "DS"):
        assert name in point_metric_names()
        assert name not in check_bootstrap(True)["criteria"]

    rng = np.random.default_rng(13)
    t = np.exp(rng.normal(0, 1, (80, 2)))
    p = t + 0.15 * rng.standard_normal(t.shape)
    std = np.full_like(t, 0.15)
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True,
                           bootstrap={"n_boot": 300, "seed": 1,
                                      "criteria": ["P95", "norm_error", "DS"]})
    for name in ("P95", "norm_error", "DS"):
        low, high = out[f"{name}_ci_low"]["A"], out[f"{name}_ci_high"]["A"]
        assert np.all(low <= out[name]["A"]) and np.all(out[name]["A"] <= high), name
    # P95 is a coverage fraction, so its interval must stay inside [0, 1]
    assert np.all(out["P95_ci_low"]["A"] >= 0) and np.all(out["P95_ci_high"]["A"] <= 1)


def test_sigma_criteria_asked_for_by_name_without_a_sigma_warn_not_raise():
    t = _skewed()
    with pytest.warns(UserWarning, match="predictive standard deviation"):
        out = validation_error({"A": t}, {"A": t * 1.05},
                               bootstrap={"n_boot": 20, "criteria": ["r2", "P95"]})
    assert "r2_ci_low" in out and "A" in out["r2_ci_low"]
    assert out["P95_ci_low"] == {}          # the key exists, the output has no entry


def test_the_default_list_needs_no_sigma_and_so_never_warns():
    """Pins the composition of the default list: nothing in it depends on a sigma, so
    the common case - no validation sigma - resamples the whole default silently."""
    import warnings as _w
    t = _skewed()
    with _w.catch_warnings():
        _w.simplefilter("error")
        out = validation_error({"A": t}, {"A": t * 1.05}, bootstrap={"n_boot": 20})
    for name in check_bootstrap(True)["criteria"]:
        assert "A" in out[f"{name}_ci_low"], f"{name} is in the default but was skipped"


def test_default_criteria_are_a_small_set_not_everything_available():
    """The default is deliberately narrow: resampling costs time and two arrays per
    criterion, so the rest are opt-in rather than shipped on."""
    default = check_bootstrap(True)["criteria"]
    assert set(default) < set(point_metric_names())
    assert len(default) == 9
    for name in ("pearson_r", "mse", "hf_q95", "sg_q95", "P95", "norm_error", "DS"):
        assert name not in default
    for name in ("r2", "nse", "rmse", "nrmse", "mean_error", "std_error",
                 "q05_error", "q50_error", "q95_error"):
        assert name in default


def test_narrowing_the_criteria_skips_the_costly_computations():
    """Trimming the list has to actually save work, or `criteria` is cosmetic.
    pearson_r and the percentile pairs are the two costly parts."""
    from nuctrans_fastuq.surrogate.validation import point_metrics

    rng = np.random.default_rng(14)
    t = np.exp(rng.normal(0, 1, (50, 2)))
    p = t + 0.1 * rng.standard_normal(t.shape)

    lean = point_metrics(t, p, wanted=["r2"])
    assert "pearson_r" not in lean
    assert not [k for k in lean if k.startswith(("hf_q", "sg_q"))]
    assert "r2" in lean

    full = point_metrics(t, p)
    assert "pearson_r" in full and "hf_q95" in full
    # the cheap vectorised criteria are computed either way, and must agree
    assert np.allclose(lean["r2"], full["r2"], equal_nan=True)


def test_whole_number_quantile_keys_are_unchanged():
    """Pinned: these exact strings are in every validation_metrics.json written so far,
    and in the figures and text of work already done. The fractional support must not
    rename them."""
    assert q_key(5) == "q05"
    assert q_key(5.0) == "q05"
    assert q_key(50) == "q50"
    assert q_key(95) == "q95"
    assert q_key(0) == "q00"
    assert q_key(100) == "q100"


def test_fractional_quantile_keys():
    assert q_key(2.5) == "q02.5"
    assert q_key(97.5) == "q97.5"
    assert q_key(0.5) == "q00.5"
    assert q_key(12.25) == "q12.25"


def test_q_from_key_reads_back_every_form():
    for q in (0, 0.5, 2.5, 5, 50, 95, 97.5, 100):
        for name in (f"hf_{q_key(q)}", f"sg_{q_key(q)}", f"{q_key(q)}_error"):
            assert q_from_key(name) == float(q), name
    assert q_from_key("r2") is None
    assert q_from_key("nrmse") is None


def test_fractional_quantiles_do_not_crash_and_give_the_right_values():
    """A 95% interval needs 2.5 and 97.5. The config reader has always accepted them
    while the key format rejected them, so this combination used to raise
    'Unknown format code d for object of type float' after a full training run."""
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.05}, quantiles=(2.5, 50, 97.5))

    for key in ("q02.5_error", "q50_error", "q97.5_error",
                "hf_q02.5", "sg_q97.5"):
        assert key in out, key
    assert np.allclose(out["hf_q02.5"]["A"], np.percentile(t, 2.5, axis=0))
    assert np.allclose(out["sg_q97.5"]["A"], np.percentile(t * 1.05, 97.5, axis=0))
    # a uniform +5% bias displaces a fractional bound by exactly 5% too
    assert np.allclose(out["q02.5_error"]["A"], 0.05)
    assert np.allclose(out["q97.5_error"]["A"], 0.05)


def test_fractional_quantiles_bootstrap():
    """The crash also fired at config-parse time, via default_bootstrap_criteria."""
    assert "q02.5_error" in check_bootstrap(True, (2.5, 50, 97.5))["criteria"]

    t = _skewed()
    p = t + np.random.default_rng(15).normal(0, 0.2 * t.std(), t.shape)
    out = validation_error({"A": t}, {"A": p}, quantiles=(2.5, 97.5),
                           bootstrap={"n_boot": 200, "seed": 1})
    for name in ("q02.5_error", "q97.5_error"):
        low, high = out[f"{name}_ci_low"]["A"][0], out[f"{name}_ci_high"]["A"][0]
        assert low <= out[name]["A"][0] <= high, name


def test_custom_quantiles():
    t = _skewed()
    out = validation_error({"A": t}, {"A": t * 1.05}, quantiles=(1, 99))
    assert "q01_error" in out and "q99_error" in out
    assert "q95_error" not in out


def test_bad_settings_raise():
    t = _skewed()
    with pytest.raises(ValueError, match="quantiles"):
        validation_error({"A": t}, {"A": t}, quantiles=(5, 150))
    with pytest.raises(ValueError, match="unknown bootstrap settings"):
        validation_error({"A": t}, {"A": t}, bootstrap={"nboot": 10})
    with pytest.raises(ValueError, match="unknown bootstrap criteria"):
        validation_error({"A": t}, {"A": t}, bootstrap={"criteria": ["mape"]})
    with pytest.raises(ValueError, match="n_boot"):
        validation_error({"A": t}, {"A": t}, bootstrap={"n_boot": 1})
    with pytest.raises(ValueError, match="level"):
        validation_error({"A": t}, {"A": t}, bootstrap={"level": 100})


def test_check_bootstrap_normalises():
    assert check_bootstrap(None) is None
    assert check_bootstrap(False) is None
    res = check_bootstrap(True)
    assert res["n_boot"] == 2000 and res["seed"] == 0 and res["level"] == 95
    assert "q95_error" in res["criteria"] and "pearson_r" not in res["criteria"]
    # the default criteria follow the requested quantiles
    assert "q10_error" in check_bootstrap(True, (10, 90))["criteria"]


def test_no_bootstrap_interval_where_the_criterion_itself_is_undefined():
    """3 of 40 runs are 0 at the first time step, so the simulator's 5% bound is 0 and q05_error is undefined there.
    The replicates that happen to draw fewer zeros are defined; their interval was reported, around no estimate."""
    rng = np.random.default_rng(3)
    t = np.exp(rng.normal(0, 1, (40, 2))) * 1e-7
    t[:3, 0] = 0.0
    p = t * np.exp(rng.normal(0, 0.1, t.shape))
    p[:3, 0] = 1e-14
    out = validation_error({"A": t}, {"A": p}, bootstrap={"n_boot": 200, "criteria": ["q05_error", "rmse"]})

    assert np.isnan(out["q05_error"]["A"][0])
    assert np.isnan(out["q05_error_ci_low"]["A"][0]) and np.isnan(out["q05_error_ci_high"]["A"][0])
    assert np.isfinite(out["q05_error_ci_low"]["A"][1]) and np.isfinite(out["q05_error_ci_high"]["A"][1])
    assert np.all(np.isfinite(out["rmse_ci_low"]["A"])) and np.all(np.isfinite(out["rmse_ci_high"]["A"]))
    assert np.isnan(out["q05_error_ci_undefined"]["A"][0])  # no interval, so no share either


def _two_runs_not_arrived():
    """24 runs, 2 of them still 0 at the first time step: the simulator's 5% bound is just above 0 there."""
    rng = np.random.default_rng(3)
    t = rng.lognormal(0, 1, (24, 2))
    t[:2, 0] = 0.0
    p = t * rng.normal(1, 0.15, t.shape)
    p[:2, 0] = 0.02
    return t, p


def test_bootstrap_reports_the_share_of_undefined_replicates():
    """A replicate that draws 3 or more of the 2 zero runs (about a third of them) has a simulator bound of 0, so its
    q05_error is undefined and left out of the interval. The share says how many were left out."""
    t, p = _two_runs_not_arrived()
    out = validation_error({"A": t}, {"A": p}, bootstrap={"n_boot": 500, "seed": 0, "criteria": ["q05_error", "r2"]})
    assert np.all(np.isfinite(out["q05_error"]["A"]))
    share = out["q05_error_ci_undefined"]["A"]
    assert 0.2 < share[0] < 0.45 and share[1] == 0
    assert np.all(out["r2_ci_undefined"]["A"] == 0)


def test_bootstrap_settings_set_to_null_take_the_defaults():
    """`seed:` with no value in the YAML is None; int(None) used to stop the run with a TypeError."""
    assert check_bootstrap({"seed": None, "n_boot": None, "level": None, "criteria": None}) == check_bootstrap(True)


def test_std_metrics_still_work_alongside_the_new_criteria():
    rng = np.random.default_rng(9)
    t = rng.random((30, 4))
    p = t + 0.02 * rng.standard_normal((30, 4))
    std = np.full_like(p, 0.05)
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True,
                           bootstrap={"n_boot": 50})
    assert np.all(np.isfinite(out["P95"]["A"]))
    assert np.all(np.isfinite(out["norm_error"]["A"]))
    assert "q95_error" in out and "q95_error_ci_low" in out


def _three_outputs(n_time=4):
    rng = np.random.default_rng(11)
    true_y, sim_y, sim_std = {}, {}, {}
    for key in "ABC":
        t = np.exp(rng.normal(0, 1, (50, n_time)))
        true_y[key] = t
        sim_y[key] = t + 0.1 * rng.standard_normal(t.shape)
        sim_std[key] = np.full_like(t, 0.1)
    return true_y, sim_y, sim_std


def test_missing_std_key_only_skips_that_output():
    """A std array missing for one output must not disable the std criteria for the
    others. Before the fix, 'C' lost them too because the lookup rebound the
    sim_std and std_metrics parameters from inside the per-key loop."""
    true_y, sim_y, sim_std = _three_outputs()
    partial = {"A": sim_std["A"], "C": sim_std["C"]}      # B absent
    out = validation_error(true_y, sim_y, sim_std=partial, std_metrics=True)

    for name in ("norm_error", "P95", "DS"):
        assert "A" in out[name]
        assert "B" not in out[name]
        assert "C" in out[name], f"{name} lost for C although its std array was given"

    # the std-independent criteria are unaffected for every output
    for key in "ABC":
        assert key in out["r2"] and key in out["q95_error"]


def test_missing_std_key_result_is_order_independent():
    true_y, sim_y, sim_std = _three_outputs()
    partial = {"A": sim_std["A"], "C": sim_std["C"]}
    forward = validation_error(true_y, sim_y, sim_std=partial, std_metrics=True)
    reversed_y = {k: sim_y[k] for k in reversed(list(sim_y))}
    backward = validation_error(true_y, reversed_y, sim_std=partial, std_metrics=True)
    assert set(forward["P95"]) == set(backward["P95"]) == {"A", "C"}


def test_none_std_value_is_skipped_not_raised():
    """An explicit None for one output used to get past the lookup and then fail on
    the arithmetic; it is now treated the same as a missing key."""
    true_y, sim_y, sim_std = _three_outputs()
    partial = {"A": None, "B": sim_std["B"], "C": sim_std["C"]}
    out = validation_error(true_y, sim_y, sim_std=partial, std_metrics=True)
    assert "A" not in out["P95"]
    assert "B" in out["P95"] and "C" in out["P95"]


def test_std_metrics_without_any_std_data_does_not_raise():
    true_y, sim_y, _ = _three_outputs()
    out = validation_error(true_y, sim_y, sim_std=None, std_metrics=True)
    assert out["P95"] == {}
    assert set(out["r2"]) == {"A", "B", "C"}


def test_experiment_validation_property():
    """Experiment.__new__ bypasses the dataclass init: only `raw` has to exist."""
    from nuctrans_fastuq.surrogate.experiment import Experiment

    exp = Experiment.__new__(Experiment)
    exp.name = "x"
    exp.raw = {"surrogate": {"output_qoi": "I-129"}}
    assert exp.validation == {"quantiles": [5, 50, 95], "bootstrap": None}

    exp.raw = {"surrogate": {"validation": {"quantiles": [10, 90],
                                            "bootstrap": {"n_boot": 500}}}}
    res = exp.validation
    assert res["quantiles"] == [10, 90]
    assert res["bootstrap"] == {"n_boot": 500}

    exp.raw = {"surrogate": {"validation": {"quantils": [5, 95]}}}
    with pytest.raises(ValueError, match="unknown surrogate.validation settings"):
        exp.validation

    # a typo inside the bootstrap block is caught here, not silently ignored
    exp.raw = {"surrogate": {"validation": {"bootstrap": {"nboot": 10}}}}
    with pytest.raises(ValueError, match="unknown bootstrap settings"):
        exp.validation


_LOG = {"type": "log", "scale": 1e-9}


def _calibrated_log_surrogate(s, n=20_000, n_obs=10, seed=12):
    """A perfectly calibrated log-scaled surrogate: in log space it predicts N(mu, s^2) and the simulator value is
    a draw from exactly that. Returns (true_y, median prediction, std, pred_mean, pred_interval) in physical units."""
    rng = np.random.default_rng(seed)
    mu = np.broadcast_to(rng.uniform(2.0, 8.0, n_obs), (n, n_obs))
    s_mat = np.full((n, n_obs), s)
    true = descale_data(mu + s_mat * rng.standard_normal((n, n_obs)), _LOG)
    median, std = descale_prediction(mu, s_mat, _LOG)
    mean, band = predictive_mean_and_interval(mu, s_mat, _LOG)
    return {"A": true}, {"A": median}, {"A": std}, {"A": mean}, {"A": band}


@pytest.mark.parametrize("s", [0.3, 1.0, 2.0])
def test_p95_of_a_calibrated_log_surrogate_is_095(s):
    true_y, sim_y, sim_std, pred_mean, pred_interval = _calibrated_log_surrogate(s)
    out = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True,
                           pred_mean=pred_mean, pred_interval=pred_interval)
    assert np.mean(out["P95"]["A"]) == pytest.approx(0.95, abs=0.005)


def test_symmetric_band_misreads_a_calibrated_log_surrogate():
    """Without the interval, P95 puts median -/+ 1.96 std around a lognormal: at s = 2 the band reaches far below
    zero and far above the true upper end, so a calibrated surrogate scores 0.99 instead of 0.95."""
    true_y, sim_y, sim_std, _, _ = _calibrated_log_surrogate(2.0)
    out = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    assert np.mean(out["P95"]["A"]) == pytest.approx(0.99, abs=0.005)


def test_norm_error_of_a_calibrated_log_surrogate_is_1():
    """Measured from the median, the squared error of a lognormal is var + (mean - median)^2: 5% too large at
    s = 0.5. Measured from the predictive mean it is the variance, so norm_error is 1."""
    true_y, sim_y, sim_std, pred_mean, pred_interval = _calibrated_log_surrogate(0.5)
    exact = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True,
                             pred_mean=pred_mean, pred_interval=pred_interval)
    from_median = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    assert np.mean(exact["norm_error"]["A"]) == pytest.approx(1.0, abs=0.02)
    assert np.mean(from_median["norm_error"]["A"]) == pytest.approx(1.049, abs=0.02)
    assert np.all(np.isfinite(exact["DS"]["A"]))
    # the point criteria still use the median prediction
    np.testing.assert_array_equal(exact["r2"]["A"], from_median["r2"]["A"])


def test_normal_defaults_given_explicitly_change_nothing():
    true_y, sim_y, sim_std = _three_outputs()
    default = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    band = {k: (sim_y[k] - 1.96 * sim_std[k], sim_y[k] + 1.96 * sim_std[k]) for k in sim_y}
    given = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True,
                             pred_mean=dict(sim_y), pred_interval=band)
    for name in ("P95", "norm_error", "DS"):
        for k in sim_y:
            np.testing.assert_array_equal(given[name][k], default[name][k])


def test_bootstrapped_p95_uses_the_exact_band_of_a_log_surrogate():
    """P95 can be bootstrapped by name. The resampled rows must carry their own band along, or a calibrated
    log-scaled surrogate gets an interval around the symmetric band's 0.99 instead of around 0.95."""
    true_y, sim_y, sim_std, pred_mean, pred_interval = _calibrated_log_surrogate(2.0, n=2000, n_obs=5)
    boot = {"n_boot": 200, "criteria": ["P95", "norm_error", "DS"]}
    exact = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True, bootstrap=boot,
                             pred_mean=pred_mean, pred_interval=pred_interval)
    symmetric = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True, bootstrap=boot)

    assert np.all(exact["P95_ci_low"]["A"] <= 0.95) and np.all(0.95 <= exact["P95_ci_high"]["A"])
    assert np.all(symmetric["P95_ci_low"]["A"] > 0.95)
    # the interval brackets the value computed on all rows, with the same band
    assert np.all(exact["P95_ci_low"]["A"] <= exact["P95"]["A"])
    assert np.all(exact["P95"]["A"] <= exact["P95_ci_high"]["A"])
    for name in ("norm_error", "DS"):
        assert np.all(np.isfinite(exact[f"{name}_ci_low"]["A"]))


def _before_arrival(seed=7):
    """Three time steps: all zero at the first (before arrival), then a calibrated-ish surrogate."""
    rng = np.random.default_rng(seed)
    t = np.exp(rng.normal(0, 1, (200, 3))) * 1e-7
    t[:, 0] = 0.0
    p = t * np.exp(rng.normal(0, 0.1, t.shape))
    std = 0.1 * p + 1e-20  # the surrogate's sigma stays positive where its prediction is 0
    return t, p, std


def test_std_criteria_are_nan_where_the_simulator_values_are_all_zero():
    """Before arrival P95 comes out 1 and norm_error 0 for any surrogate that also predicts 0, which
    would flatter the time averages; they are nan there, like R2 and nRMSE."""
    t, p, std = _before_arrival()
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True)

    for name in ("P95", "norm_error", "DS", "r2", "nrmse"):
        assert np.isnan(out[name]["A"][0]), name
        assert np.all(np.isfinite(out[name]["A"][1:])), name


def test_std_criteria_kept_where_the_simulator_is_constant_but_not_zero():
    """A constant non-zero output has no R2, but whether the band holds it is still a fair question."""
    t = np.full((50, 2), 5.0)
    t[:, 1] = np.exp(np.random.default_rng(8).normal(0, 1, 50))
    p = np.full_like(t, 3.0)
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": np.full_like(t, 0.1)}, std_metrics=True)

    assert np.isnan(out["r2"]["A"][0])
    assert out["P95"]["A"][0] == 0.0  # 5 is far outside 3 -/+ 0.2: informative, so kept
    assert np.isfinite(out["norm_error"]["A"][0])


def test_bootstrapped_std_criteria_are_nan_where_the_simulator_values_are_all_zero():
    t, p, std = _before_arrival()
    boot = {"n_boot": 50, "seed": 0, "criteria": ["P95", "norm_error"]}
    out = validation_error({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True, bootstrap=boot)

    for name in ("P95", "norm_error"):
        assert np.isnan(out[f"{name}_ci_low"]["A"][0]) and np.isnan(out[f"{name}_ci_high"]["A"][0])
        assert np.all(np.isfinite(out[f"{name}_ci_low"]["A"][1:]))
