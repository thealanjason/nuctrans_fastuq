import numpy as np
import pytest

from nuctrans_fastuq.surrogate.scaling import (descale_data, descale_prediction,
                                               predictive_mean_and_interval)
from nuctrans_fastuq.surrogate.validation import (check_bootstrap, point_metric_names,
                                                  validation_error)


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
