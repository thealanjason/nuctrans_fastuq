"""The tables in training_summary.txt.

These are formatting functions over the dict validation_error returns, so they are
tested on constructed metrics rather than on a trained surrogate.
"""
import numpy as np
import pytest

from nuctrans_fastuq.surrogate.runner import _build_summary_lines
from nuctrans_fastuq.surrogate.validation import validation_error


def _skewed(n=100, n_t=3, seed=0, scale=1e-7):
    """A right-skewed output at release-rate magnitudes."""
    return np.exp(np.random.default_rng(seed).normal(0, 1, (n, n_t))) * scale


PER_TIME = "\nPer time step:"


def _full(true_y, sim_y, times=None, **kwargs):
    metrics = validation_error(true_y, sim_y, **kwargs)
    return "\n".join(_build_summary_lines("aPCE / FastARD", 500, 1.0,
                                          metrics, list(sim_y), times=times))


def _summary(true_y, sim_y, **kwargs):
    """The tables of means: the summary up to the per-time-step tables."""
    return _full(true_y, sim_y, **kwargs).split(PER_TIME)[0]


def _table(text, title):
    """(header, {output: line}) of the per-time table whose title line starts with title."""
    block = text.split(PER_TIME)[1].split(f"\n{title}")[1].split("\n\n")[0].splitlines()
    header, rows = block[1].split(), block[3:]  # block[0]: rest of the title line, block[2]: the dashes
    return header, {ln.split()[0]: ln for ln in rows}


def test_no_validation_data_says_so_and_writes_no_tables():
    lines = _build_summary_lines("aPCE", 500, 1.0, None, ["A"])
    text = "\n".join(lines)
    assert "No validation data provided." in text
    assert "nRMSE" not in text


def test_first_table_reports_nrmse():
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.1})
    assert "nRMSE" in text


def test_the_bounds_are_in_the_metrics_but_not_in_the_summary():
    """The table of mean bounds was removed: its signed mean let errors of opposite sign cancel (+0.4% for a bound
    2-8% off at every time step), and the mean of the bounds over time is dominated by the last time steps.
    The bound values stay in validation_metrics.json."""
    t = _skewed()
    metrics = validation_error({"A": t}, {"A": t * 1.05})
    text = _full({"A": t}, {"A": t * 1.05})

    assert "Distribution bounds" not in text and "Bound q=" not in text
    assert np.allclose(metrics["sg_q95"]["A"], 1.05 * metrics["hf_q95"]["A"])


def test_std_table_appears_only_when_the_surrogate_returns_a_sigma():
    t = _skewed()
    p = t * 1.05
    std = np.full_like(p, 0.1 * t.std())

    without = _summary({"A": t}, {"A": p})
    assert "Predictive-uncertainty criteria" not in without

    with_std = _summary({"A": t}, {"A": p}, sim_std={"A": std}, std_metrics=True)
    assert "Predictive-uncertainty criteria" in with_std
    for name in ("P95", "norm_error"):
        assert name in with_std
    # DS is still computed and still in validation_metrics.json, but is not tabled
    assert "DS" not in with_std.split("Predictive-uncertainty criteria")[1]


def test_std_table_keeps_an_output_whose_std_array_is_missing():
    """A missing std array must not drop that output from the table, nor the table
    from the summary: the output still has every criterion that needs no sigma."""
    true_y, sim_y, sim_std = {}, {}, {}
    for i, key in enumerate("AB"):
        t = _skewed(seed=i)
        true_y[key], sim_y[key] = t, t * 1.05
        sim_std[key] = np.full_like(t, 0.1 * t.std())
    del sim_std["B"]

    text = _summary(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    std_block = text.split("Predictive-uncertainty criteria")[1]
    assert "A" in std_block
    # B is absent from the std criteria, so it is not given a row of blanks
    assert not [ln for ln in std_block.splitlines() if ln.startswith("B ")]
    # but it keeps its row in the tables that do not need a sigma
    assert [ln for ln in text.splitlines() if ln.startswith("B ")]


def test_percentile_error_table_still_present_with_its_bootstrap_interval():
    t = _skewed()
    p = t + np.random.default_rng(3).normal(0, 0.2 * t.std(), t.shape)
    text = _summary({"A": t}, {"A": p}, bootstrap={"n_boot": 100, "seed": 1})

    assert "Percentile errors" in text
    assert "bootstrap interval" in text
    # the [low, high] of a time average is the mean of the per-time intervals, and says so
    assert "mean of the per-time bootstrap intervals" in text
    assert "q95_error" in text


def test_tables_handle_fractional_quantiles():
    t = _skewed()
    text = _full({"A": t}, {"A": t * 1.05}, quantiles=(2.5, 50, 97.5))

    assert "q02.5_error" in text.split(PER_TIME)[0] and "q97.5_error" in text.split(PER_TIME)[0]
    assert _table(text, "q02.5_error")[1]["A"].split()[1:] == ["5.0%"] * 3


def test_quantile_columns_are_ordered_by_number_not_by_string():
    """Sorting the keys as strings puts q02.5_error before q50_error by luck, but a
    one-digit quantile ahead of a two-digit one by mistake."""
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.05}, quantiles=(97.5, 2.5, 50, 5))

    header = [ln for ln in text.splitlines() if "q50_error" in ln][0]
    order = [header.index(f"q{s}_error") for s in ("02.5", "05", "50", "97.5")]
    assert order == sorted(order), header


def _growing_error():
    """Three time steps, the surrogate 0%, 5% and 20% too high; with a sigma, so every table is written."""
    t = _skewed(n_t=3)
    p = t * np.array([1.0, 1.05, 1.2])
    return {"A": t}, {"A": p}, {"A": np.full_like(p, 0.1 * t.std())}


def test_per_time_tables_follow_the_tables_of_means_one_per_criterion():
    true_y, sim_y, sim_std = _growing_error()
    text = _full(true_y, sim_y, sim_std=sim_std, std_metrics=True, times=np.array([5e4, 2e5, 1e6]))

    assert PER_TIME in text
    for title in ("R2:", "RMSE:", "nRMSE:", "Pearson-R:", "NSE:", "Mean Err:", "Std Err:",
                  "q05_error", "q50_error", "q95_error", "P95:", "norm_error:"):
        header, rows = _table(text, title)
        assert header == ["Output", "t=50000", "t=200000", "t=1e+06"], title  # one column per time step
        assert list(rows) == ["A"], title
    # the simulator and surrogate bounds are not repeated per time step (they are in validation_metrics.json)
    assert "Bound q=" not in text


def test_per_time_values_are_the_values_behind_each_mean():
    true_y, sim_y, sim_std = _growing_error()
    metrics = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    text = _full(true_y, sim_y, sim_std=sim_std, std_metrics=True)

    r2 = _table(text, "R2:")[1]["A"].split()[1:]
    assert r2 == [f"{v:.4f}" for v in metrics["r2"]["A"]]
    mean_row = [ln for ln in _summary(true_y, sim_y).splitlines() if ln.startswith("A ")][0]
    assert float(mean_row.split()[1]) == pytest.approx(np.mean([float(v) for v in r2]), abs=1e-4)

    p95 = _table(text, "P95:")[1]["A"].split()[1:]
    assert p95 == [f"{v:.3f}" for v in metrics["P95"]["A"]]


def test_per_time_percentile_errors_show_where_the_error_grows():
    """The mean over time (8.3%) hides that the bound is right at first and 20% off at the end."""
    true_y, sim_y, _ = _growing_error()
    text = _full(true_y, sim_y)

    assert _table(text, "q95_error")[1]["A"].split()[1:] == ["0.0%", "5.0%", "20.0%"]


def test_per_time_tables_write_a_dash_where_a_criterion_is_undefined():
    """At an early time step with zero concentration everywhere, R2 and nRMSE have no value."""
    true_y, sim_y, _ = _growing_error()
    true_y["A"][:, 0] = 0.0
    sim_y["A"][:, 0] = 0.0
    text = _full(true_y, sim_y)

    for title in ("R2:", "nRMSE:"):
        assert _table(text, title)[1]["A"].split()[1] == "-", title


def _noisy():
    t = _skewed()
    p = t + np.random.default_rng(3).normal(0, 0.2 * t.std(), t.shape)
    return {"A": t}, {"A": p}, {"A": np.full_like(p, 0.2 * t.std())}


def test_per_time_tables_show_the_bootstrap_interval_of_each_bootstrapped_criterion():
    true_y, sim_y, _ = _noisy()
    n_t = true_y["A"].shape[1]
    metrics = validation_error(true_y, sim_y, bootstrap={"n_boot": 100, "seed": 1})
    text = _full(true_y, sim_y, bootstrap={"n_boot": 100, "seed": 1})

    # the default criteria: one interval per time step
    for title in ("R2 (", "RMSE (", "nRMSE (", "NSE (", "Mean Err (", "Std Err (", "q05_error", "q95_error"):
        assert _table(text, title)[1]["A"].count("[") == n_t, title
    # the interval is the one in validation_metrics.json, formatted like the value
    first = _table(text, "R2 (")[1]["A"].split("[")[1].split("]")[0]
    assert first == f"{metrics['r2_ci_low']['A'][0]:.4f},{metrics['r2_ci_high']['A'][0]:.4f}"
    # pearson_r is not bootstrapped by default, so its table has no interval
    assert "[" not in _table(text, "Pearson-R:")[1]["A"]


def test_per_time_tables_show_the_interval_of_criteria_asked_for_by_name():
    true_y, sim_y, sim_std = _noisy()
    boot = {"n_boot": 100, "seed": 1, "criteria": ["pearson_r", "P95"]}
    text = _full(true_y, sim_y, sim_std=sim_std, std_metrics=True, bootstrap=boot)

    n_t = true_y["A"].shape[1]
    assert _table(text, "Pearson-R (")[1]["A"].count("[") == n_t
    assert _table(text, "P95 (")[1]["A"].count("[") == n_t
    assert "[" not in _table(text, "R2:")[1]["A"]  # not asked for this time


def test_per_time_std_tables_list_only_outputs_with_a_sigma():
    true_y, sim_y, sim_std = {}, {}, {}
    for i, key in enumerate("AB"):
        t = _skewed(seed=i)
        true_y[key], sim_y[key] = t, t * 1.05
        sim_std[key] = np.full_like(t, 0.1 * t.std())
    del sim_std["B"]
    text = _full(true_y, sim_y, sim_std=sim_std, std_metrics=True)

    assert list(_table(text, "P95:")[1]) == ["A"]
    assert list(_table(text, "R2:")[1]) == ["A", "B"]


def test_mean_p95_leaves_out_the_time_steps_before_arrival():
    """At a time step where every simulator value is 0, P95 is undefined: '-' per time step, and the
    mean over the time steps is taken over the other steps only."""
    true_y, sim_y, sim_std = _growing_error()
    true_y["A"][:, 0] = sim_y["A"][:, 0] = 0.0
    metrics = validation_error(true_y, sim_y, sim_std=sim_std, std_metrics=True)
    text = _full(true_y, sim_y, sim_std=sim_std, std_metrics=True)

    assert _table(text, "P95:")[1]["A"].split()[1] == "-"
    std_block = text.split("Predictive-uncertainty criteria")[1].split(PER_TIME)[0]
    row = [ln for ln in std_block.splitlines() if ln.startswith("A ")][0]
    assert float(row.split()[1]) == pytest.approx(np.mean(metrics["P95"]["A"][1:]), abs=1e-3)


def test_tables_stay_aligned_for_long_aggregated_labels():
    """Aggregated QoIs are keyed by zone labels, which can be longer than the 20 characters a depth needs."""
    long = "Buntsandstein_Muschelkalk"
    t = {"Host_rock": _skewed(seed=1), long: _skewed(seed=2)}
    for y in t.values():
        y[:, 0] = 0.0  # before arrival
    p = {k: v * 1.05 for k, v in t.items()}
    std = {k: 0.1 * v + 1e-12 for k, v in t.items()}
    text = _full(t, p, times=[0.0, 10.0, 100.0], sim_std=std, std_metrics=True)

    n_tables = 0
    for block in text.split("\n\n"):
        lines = block.splitlines()
        dashes = [i for i, ln in enumerate(lines) if ln and set(ln) == {"-"}]
        if not dashes:
            continue
        header, rows = lines[dashes[0] - 1], lines[dashes[0] + 1:]
        assert header.startswith("Output")
        assert any(r.startswith(long + " ") for r in rows)
        assert all(len(r) == len(header) for r in rows), block
        n_tables += 1
    assert n_tables >= 10

    _, rows = _table(text, "P95")
    assert rows[long].split()[1] == "-"  # undefined before arrival, as for depths


def test_an_interval_that_leaves_out_undefined_replicates_says_how_many():
    """2 of 24 runs are 0 at the first time step: about a third of the replicates have a simulator 5% bound of 0."""
    rng = np.random.default_rng(3)
    t = rng.lognormal(0, 1, (24, 2))
    t[:2, 0] = 0.0
    p = t * rng.normal(1, 0.15, t.shape)
    p[:2, 0] = 0.02
    boot = {"n_boot": 500, "seed": 0}
    metrics = validation_error({"A": t}, {"A": p}, bootstrap=boot)
    text = _full({"A": t}, {"A": p}, bootstrap=boot)

    row = _table(text, "q05_error")[1]["A"]
    assert row.count("undef.") == 1 and f" {100 * metrics['q05_error_ci_undefined']['A'][0]:.0f}% undef." in row
    assert "n% undef. after an interval" in text
    assert "undef." not in _table(text, "R2 (")[1]["A"]
    # the table of means marks the averaged interval, and says why
    means = _summary({"A": t}, {"A": p}, bootstrap=boot)
    assert "]*" in means and "* at some time steps the interval leaves out" in means


def test_no_undefined_replicates_no_note():
    true_y, sim_y, _ = _noisy()
    text = _full(true_y, sim_y, bootstrap={"n_boot": 100, "seed": 1})
    assert "undef." not in text and "]*" not in text
