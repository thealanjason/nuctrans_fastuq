"""Sobol indices by Monte Carlo through the surrogate (sobol_mc, with SALib) and the sensitivity task's monte_carlo
method."""
from types import SimpleNamespace

import chaospy
import h5py
import numpy as np
import pytest
import yaml
from SALib.sample import sobol as sobol_sample

from nuctrans_fastuq.surrogate.scaling import fit_scaling, scale_data
from nuctrans_fastuq.uq.propagation import evaluate
from nuctrans_fastuq.uq.sensitivity import check_settings, choose_method, peak, sobol_indices, write_sensitivity
from nuctrans_fastuq.uq.sobol_mc import analyze, problem, sample

HEADER = {"scenario": "s", "engine_name": "e", "surrogate_type": "pce", "output_qoi": "q", "qoi_unit": "mol/yr"}


def _ishigami(x, a=7.0, b=0.1):
    return np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])


def _engine(f=None, dist=None, config=None, times=(1.0, 2.0), pce=False, curves=None, out_names=("out",)):
    """Engine stub: inputs from dist (default: two uniform(0, 1)), one output whose physical value at time t is
    t * f(x), or curves(x) [sample, time] for one output, [sample, time, output] for several (out_names). Without
    pce it has no PCE coefficients, like a GP; with pce, calculate_sobol gives the indices of x0 + 2 x1 (S1 = ST =
    0.2 and 0.8) and counts its calls."""
    dist = dist or chaospy.J(chaospy.Uniform(0, 1), chaospy.Uniform(0, 1))
    f = f or (lambda x: x[:, 0])

    def physical(x):  # per output: [sample, time]
        y = curves(np.asarray(x)) if curves else np.outer(f(np.asarray(x)), times)
        y = y.reshape(*y.shape[:2], -1)
        return {name: y[:, :, k] for k, name in enumerate(out_names)}

    def scaled(y):
        return {name: scale_data(v, config) if config else v for name, v in y.items()}

    def eval_metamodel(x):
        y = physical(x)
        return scaled(y), {name: np.zeros_like(v) for name, v in y.items()}

    train = physical(np.asarray(dist.sample(500, seed=0)).reshape(len(dist), -1).T)
    design = SimpleNamespace(j_dist=dist, x_values=np.array(times), y=scaled(train))
    meta = SimpleNamespace(eval_metamodel=eval_metamodel, par_names=[f"p{i}" for i in range(len(dist))], calls=0)
    if pce:
        def calculate_sobol():
            meta.calls += 1
            share = {"p0": np.full((1, len(times)), 0.2), "p1": np.full((1, len(times)), 0.8)}  # [bootstrap, time]
            return {name: {"S1": share, "ST": share} for name in out_names}
        meta.calculate_sobol = calculate_sobol
    return SimpleNamespace(meta_model=meta, exp_design=design, out_names=list(out_names), scaling_config=config)


ISHIGAMI = _engine(dist=chaospy.J(*[chaospy.Uniform(-np.pi, np.pi) for _ in range(3)]))


def test_the_ishigami_function_gives_its_known_indices():
    si = analyze(ISHIGAMI, _ishigami(sample(ISHIGAMI, 2 ** 12, seed=1)), seed=0)
    np.testing.assert_allclose(si["S1"], [0.3139, 0.4424, 0.0], atol=0.03)
    np.testing.assert_allclose(si["ST"], [0.5576, 0.4424, 0.2437], atol=0.03)
    assert np.all(si["S1_conf"] > 0) and np.all(si["S1_conf"] < 0.05)  # half-widths of 95% intervals


def test_an_engine_is_sampled_from_its_own_input_distributions():
    """An additive model of normals: S1 = ST = a_i^2 sigma_i^2 / sum, which only holds if the marginals are right."""
    engine = _engine(dist=chaospy.J(chaospy.Normal(0, 1), chaospy.Normal(5, 3), chaospy.Uniform(0, 1)))
    x = sample(engine, 2 ** 12, seed=2)
    assert x.shape == (5 * 2 ** 12, 3)
    np.testing.assert_allclose(x.mean(axis=0), [0, 5, 0.5], atol=0.02)
    np.testing.assert_allclose(x.std(axis=0), [1, 3, 1 / 12 ** 0.5], rtol=0.02)
    si = analyze(engine, 2 * x[:, 0] + x[:, 1])  # variances 4 and 9
    np.testing.assert_allclose(si["S1"], [4 / 13, 9 / 13, 0], atol=0.02)
    np.testing.assert_allclose(si["ST"], [4 / 13, 9 / 13, 0], atol=0.02)


def test_the_design_is_salibs():
    engine = _engine()  # uniform(0, 1) inputs: the inverse CDF leaves SALib's points as they are
    x = sample(engine, 8, seed=0)
    np.testing.assert_allclose(x, sobol_sample.sample(problem(engine), 8, calc_second_order=False, seed=0))
    rows = x.reshape(8, 4, 2)  # per base sample: A, AB_1, AB_2, B
    a, ab, b = rows[:, 0], rows[:, 1:3], rows[:, 3]
    for i in range(2):
        np.testing.assert_array_equal(ab[:, i, i], b[:, i])  # AB_i: column i from B, the other from A
        np.testing.assert_array_equal(ab[:, i, 1 - i], a[:, 1 - i])


def test_seed_0_gives_the_same_intervals_every_run():
    """SALib's sobol.analyze ignores seed=0 ("if seed:"); analyze passes it a seeded Generator instead."""
    y = _ishigami(sample(ISHIGAMI, 256, seed=0))
    first, again = analyze(ISHIGAMI, y, seed=0), analyze(ISHIGAMI, y, seed=0)
    np.testing.assert_array_equal(first["S1_conf"], again["S1_conf"])
    np.testing.assert_array_equal(first["ST_conf"], again["ST_conf"])


def test_trailing_axes_and_outputs_that_do_not_vary():
    x = sample(ISHIGAMI, 256, seed=3)
    y = np.stack([_ishigami(x), np.zeros(len(x)), x[:, 0]], axis=-1)  # [row, 3]
    si = analyze(ISHIGAMI, y.reshape(-1, 3, 1), seed=0)
    assert all(v.shape == (3, 3, 1) for v in si.values())  # [param, output, 1]
    np.testing.assert_array_equal(si["S1"][:, 0, 0], analyze(ISHIGAMI, y[:, 0], seed=0)["S1"])  # each on its own
    assert all(np.all(np.isnan(v[:, 1])) for v in si.values())  # no variance: NaN, not SALib's 0
    np.testing.assert_allclose(si["ST"][:, 2, 0], [1, 0, 0], atol=1e-12)


def test_rows_that_do_not_come_from_sample_are_an_error():
    with pytest.raises(ValueError, match=r"\(d \+ 2\) \* n"):
        analyze(ISHIGAMI, np.zeros(11))


# ---------------------------------------------------------------- the sensitivity task


def _read(path):
    with h5py.File(path, "r") as f:
        return {k: f[k][()] for k in ("S1", "ST", "S1_conf", "ST_conf") if k in f}, dict(f.attrs), "bootstrap" in f


def test_the_monte_carlo_method_writes_the_indices(tmp_path):
    engine = _engine(lambda x: x[:, 0] + 2 * x[:, 1], pce=True)  # variances 1/12 and 4/12
    used = write_sensitivity(engine, tmp_path / "s.h5", HEADER, {"method": "monte_carlo", "n_samples": 1024})
    data, attrs, has_bootstrap = _read(tmp_path / "s.h5")
    assert used == {"method": "monte_carlo", "n_samples": 1024, "seed": 0} and engine.meta_model.calls == 0
    assert all(v.shape == (2, 2, 1) for v in data.values())  # [param, time, depth]
    for k in range(2):
        np.testing.assert_allclose(data["ST"][:, k, 0], [0.2, 0.8], atol=0.02)
    assert attrs["method"] == "monte_carlo" and attrs["n_evaluations"] == 4 * 1024
    assert not has_bootstrap  # the PCE's bootstrap replicates; Monte Carlo gives S1_conf and ST_conf instead


def test_without_a_method_a_pce_engine_uses_its_coefficients(tmp_path):
    engine = _engine(lambda x: x[:, 0] + 2 * x[:, 1], pce=True)
    used = write_sensitivity(engine, tmp_path / "s.h5", HEADER, {"n_samples": 4096})  # n_samples: for monte_carlo
    data, attrs, has_bootstrap = _read(tmp_path / "s.h5")
    assert used == {"method": "pce"} and attrs["method"] == "pce" and engine.meta_model.calls == 1
    np.testing.assert_array_equal(data["ST"][:, :, 0], [[0.2, 0.2], [0.8, 0.8]])
    assert has_bootstrap and "ST_conf" not in data


@pytest.mark.parametrize("case", ["gp", "log", "quantity"])
def test_without_a_method_the_rest_uses_monte_carlo(case):
    """A surrogate without PCE coefficients (a GP), a log engine, and a quantity computed from the predictions."""
    log = fit_scaling({"out": np.array([[1e-3, 10.0]])}, "log")
    engine = _engine(lambda x: x[:, 0] + 2 * x[:, 1], pce=case != "gp", config=log if case == "log" else None)
    quantity = (lambda y: y.max(axis=1)) if case == "quantity" else None  # the peak over the time steps
    si = sobol_indices(engine, quantity=quantity)
    assert si["method"] == "monte_carlo" and engine.meta_model.calls == 0
    assert si["ST"].shape == ((2, 1) if quantity else (2, 2, 1))  # [param, depth] for the peak
    np.testing.assert_allclose(si["ST"].reshape(2, -1), np.repeat([[0.2], [0.8]], si["ST"][0].size, 1), atol=0.02)
    with pytest.raises(ValueError, match="method pce: .*(no PCE coefficients|log\\(output\\)|quantity)"):
        sobol_indices(engine, method="pce", quantity=quantity)


def test_a_log_engine_gets_the_indices_of_the_output_not_of_its_log():
    """y = exp(4 x0) + 50 x1: the variances of the two terms are 192.9 and 208.3, so S1 = (0.481, 0.519) in
    physical units; the indices of log(y) are about (0.32, 0.59)."""
    f = lambda x: np.exp(4 * x[:, 0]) + 50 * x[:, 1]  # noqa: E731
    config = fit_scaling({"out": np.array([[1.0, 2 * (np.exp(4) + 50)]])}, "log")
    engine = _engine(f, config=config, pce=True)
    si = sobol_indices(engine)
    va, vb = (np.exp(8) - 1) / 8 - ((np.exp(4) - 1) / 4) ** 2, 50 ** 2 / 12
    np.testing.assert_allclose(si["S1"][:, :, 0], [[va / (va + vb)] * 2, [vb / (va + vb)] * 2], atol=0.03)
    y = evaluate(engine, sample(engine, 1024, seed=0))[0]
    assert analyze(engine, np.log(y[:, 0]))["S1"][0, 0] < 0.4


@pytest.mark.parametrize("log, settings, match", [
    (True, {"method": "pce"}, "log engine"),
    (False, {"method": "pce", "quantity": "peak"}, "quantity"),
])
def test_pce_where_it_cannot_work_writes_no_file(tmp_path, log, settings, match):
    engine = _engine(pce=True, config=fit_scaling({"out": np.array([[1e-3, 2.0]])}, "log") if log else None)
    with pytest.raises(ValueError, match=match):
        write_sensitivity(engine, tmp_path / "s.h5", HEADER, settings)
    assert not (tmp_path / "s.h5").exists()


def test_an_explicit_method_is_used():
    engine = _engine(pce=True)
    assert choose_method(engine) == "pce"
    assert choose_method(engine, "monte_carlo") == "monte_carlo"
    with pytest.raises(ValueError, match="must be one of"):
        choose_method(engine, "mc")


@pytest.mark.parametrize("settings, match", [
    ({"method": "mc"}, "must be one of"),
    ({"n_boot": 10}, r"unknown .*'n_boot'"),
    ({"n_samples": True}, "n_samples"),
    ({"n_samples": 1}, "n_samples"),
    ({"seed": -1}, "seed"),
    ({"quantity": "max"}, "quantity must be one of"),
    ({"depth": -462.5}, "depth, time and aggregated are settings of quantity: peak"),
    ({"time": 1e6}, "depth, time and aggregated are settings of quantity: peak"),
    ({"aggregated": True}, "depth, time and aggregated are settings of quantity: peak"),
    ({"quantity": "peak"}, "needs depth .* or time .* or aggregated: true"),
    ({"quantity": "peak", "aggregated": "yes"}, "aggregated must be true or false"),
    ({"quantity": "peak", "aggregated": True, "time": 1e6}, "aggregated: .* no depth or time to give"),
    ({"quantity": "peak", "depth": -462.5, "time": 1e6}, "not both"),
    ({"quantity": "peak", "time": "end"}, "time must be one time in years"),
    ({"quantity": "peak", "time": [5e5, 1e6]}, "time must be one time in years"),
    ({"quantity": "peak", "depth": [-462.5, -463.5]}, "depth must be one depth in m or the name of an output"),
    ({"quantity": "peak", "depth": True}, "depth must be one depth"),
    ({"quantity": "peak", "depth": ""}, "depth must be one depth"),
    ({"quantity": "peak", "over": "time"}, r"unknown .*'over'"),
    ({"quantity": "peak", "period": [0, 1e6]}, r"unknown .*'period'"),
])
def test_settings_that_cannot_work_are_errors(settings, match):
    with pytest.raises(ValueError, match=match):
        check_settings(settings)


def test_settings_left_out_take_the_defaults():
    none = {"method": None, "quantity": None, "depth": None, "time": None, "aggregated": False, "n_samples": 1024,
            "seed": 0}
    assert check_settings({}) == check_settings(None) == none
    assert check_settings({"method": "pce", "seed": 3}) == {**none, "method": "pce", "seed": 3}
    assert check_settings(yaml.safe_load("{quantity: peak, aggregated: true}")) == {**none, "quantity": "peak",
                                                                                    "aggregated": True}
    assert check_settings(yaml.safe_load("{quantity: peak, time: 1.0e6}"))["time"] == 1e6  # '1.0e6'
    assert check_settings(yaml.safe_load("{quantity: peak, depth: -462.5}"))["depth"] == -462.5
    assert check_settings({"quantity": "peak", "depth": "Host_rock_bottom"})["depth"] == "Host_rock_bottom"


# ---------------------------------------------------------------- quantity: peak

# release rates at t = 0, 7e5, 8e5, 9e5 and 1e6 yr
RATES = np.array([[0, 1.5e-7, 1.4e-7, 1.3e-7, 1.2e-7],   # peaks at 7e5, then declines
                  [0, 1.6e-7, 1.9e-7, 2.2e-7, 2.4e-7],   # still rising, max at 1e6
                  [0, 0.3e-7, 0.4e-7, 0.5e-7, 0.6e-7]])[:, :, None]  # [sample, time, output]


def test_the_peak_of_each_sample():
    np.testing.assert_array_equal(peak(RATES)[:, 0], [1.5e-7, 2.4e-7, 0.6e-7])  # over time, the default
    np.testing.assert_array_equal(peak(np.array([[[-3.0], [1.0]]]))[:, 0], [-3.0])  # largest magnitude, signed


def test_the_peak_over_depth_of_each_time_step():
    profiles = np.array([[[0.1, 0.5, 0.2], [0.3, 0.4, 0.6]]])  # one sample, [time, depth]
    np.testing.assert_array_equal(peak(profiles, axis=2), [[0.5, 0.6]])  # [sample, time]
    np.testing.assert_array_equal(peak(profiles, axis=1), [[0.3, 0.5, 0.6]])  # [sample, depth]


def _profile():
    """Two depths, two time steps; the upper depth is the highest at both times, and depends on x0 only:
    t = 1: [2 + x0, x1], t = 2: [3 + x0, 2 + x1]. The peak over depth depends on x0 at both times; the peak
    over time on x0 at the upper depth and on x1 at the lower one."""
    return _engine(pce=True, out_names=("-1.0", "-2.0"), curves=lambda x: np.stack(
        [np.column_stack([2 + x[:, 0], x[:, 1]]), np.column_stack([3 + x[:, 0], 2 + x[:, 1]])], axis=1))


@pytest.mark.parametrize("at, where, st", [
    ({"depth": -1.0}, {"depth": "-1.0"}, [[1], [0]]),   # peak over time at -1 m
    ({"depth": -2.2}, {"depth": "-2.0"}, [[0], [1]]),   # the nearest depth
    ({"time": 1}, {"time": 1.0}, [[1], [0]]),           # peak over depth at t = 1
    ({"time": 1.8}, {"time": 2.0}, [[1], [0]]),         # the nearest time step
])
def test_the_peak_takes_monte_carlo_at_the_depth_or_time_given(at, where, st):
    engine = _profile()
    si = sobol_indices(engine, quantity="peak", **at)
    assert si["method"] == "monte_carlo" and engine.meta_model.calls == 0
    assert {key: si[key] for key in where} == where
    np.testing.assert_allclose(si["ST"], st, atol=0.02)


def test_a_profile_needs_the_depth_or_the_time_of_the_peak():
    with pytest.raises(ValueError, match="needs depth .* or time"):
        sobol_indices(_profile(), quantity="peak")
    with pytest.raises(ValueError, match="depth must be one depth in m"):
        sobol_indices(_profile(), quantity="peak", depth=[-1.0, -2.0])
    with pytest.raises(ValueError, match="'top' is none of the outputs"):
        sobol_indices(_profile(), quantity="peak", depth="top")


@pytest.mark.parametrize("at, dims, depths, times, st", [
    ({"depth": -1.0}, ["param", "depth"], ["-1.0"], [1.0, 2.0], [[1], [0]]),
    ({"time": 2.0}, ["param", "time"], ["-1.0", "-2.0"], [2.0], [[1], [0]]),
])
def test_the_task_writes_the_indices_of_the_peak(tmp_path, at, dims, depths, times, st):
    used = write_sensitivity(_profile(), tmp_path / "s.h5", HEADER, {"quantity": "peak", **at})
    assert used == {"method": "monte_carlo", "quantity": "peak", **at, "n_samples": 1024, "seed": 0}
    with h5py.File(tmp_path / "s.h5", "r") as f:
        assert f.attrs["quantity"] == "peak" and f.attrs["over"] == ("time" if "depth" in at else "depth")
        assert list(f["axes/depth"].asstr()[()]) == depths and list(f["axes/time"][()]) == times
        assert f["ST"].shape == f["ST_conf"].shape == (2, 1) and list(f["ST"].attrs["dims"]) == dims
        np.testing.assert_allclose(f["ST"][()], st, atol=0.02)


def _zones():
    return _engine(out_names=("Host_rock", "Clay"), curves=lambda x: np.stack([x, x], axis=1))


def test_a_spatially_aggregated_quantity_has_its_peak_over_time(tmp_path):
    """aggregated: true, e.g. the release rates of two zones: the peak over time of every output."""
    used = write_sensitivity(_zones(), tmp_path / "s.h5", HEADER, {"quantity": "peak", "aggregated": True})
    assert used == {"method": "monte_carlo", "quantity": "peak", "aggregated": True, "n_samples": 1024, "seed": 0}
    with h5py.File(tmp_path / "s.h5", "r") as f:
        assert list(f["axes/depth"].asstr()[()]) == ["Host_rock", "Clay"] and list(f["ST"].attrs["dims"]) == ["param", "depth"]
        np.testing.assert_allclose(f["ST"][()], [[1, 0], [0, 1]], atol=0.02)
    np.testing.assert_allclose(sobol_indices(_profile(), quantity="peak", aggregated=True)["ST"], [[1, 0], [0, 1]],
                               atol=0.02)  # the user says so: every output, whatever its name


def test_without_aggregated_the_peak_needs_the_depth_or_the_time(tmp_path):
    with pytest.raises(ValueError, match="needs depth .* or time .* or aggregated: true"):
        write_sensitivity(_zones(), tmp_path / "s.h5", HEADER, {"quantity": "peak"})
    assert not (tmp_path / "s.h5").exists()
    np.testing.assert_allclose(sobol_indices(_zones(), quantity="peak", depth="Clay")["ST"], [[0], [1]], atol=0.02)


def _interfaces():
    """Sampled geometry: outputs at interfaces, named as in z_interest; values at depths, not aggregates. Their
    curves are those of _profile."""
    return _engine(out_names=("A_bottom", "B_bottom"), curves=lambda x: np.stack(
        [np.column_stack([2 + x[:, 0], x[:, 1]]), np.column_stack([3 + x[:, 0], 2 + x[:, 1]])], axis=1))


def test_outputs_at_interfaces_take_their_names_as_depth(tmp_path):
    with pytest.raises(ValueError, match="needs depth .* or time"):
        sobol_indices(_interfaces(), quantity="peak")
    b = sobol_indices(_interfaces(), quantity="peak", depth="B_bottom")
    assert b["depth"] == "B_bottom"
    np.testing.assert_allclose(b["ST"], [[0], [1]], atol=0.02)
    np.testing.assert_allclose(sobol_indices(_interfaces(), quantity="peak", time=2.0)["ST"], [[1], [0]], atol=0.02)
    with pytest.raises(ValueError, match=r"-100.0 is none of the outputs \['A_bottom', 'B_bottom'\]"):
        sobol_indices(_interfaces(), quantity="peak", depth=-100)
    used = write_sensitivity(_interfaces(), tmp_path / "s.h5", HEADER, {"quantity": "peak", "depth": "A_bottom"})
    assert used["depth"] == "A_bottom"


def test_depth_and_time_need_the_peak():
    with pytest.raises(ValueError, match="depth, time and aggregated are settings of quantity: peak"):
        sobol_indices(_profile(), depth=-1.0)
