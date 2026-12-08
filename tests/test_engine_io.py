"""engine.h5 for every surrogate it can hold (PCE with each savable regression, classical PCE for each input
distribution it takes, scikit-learn GP): train -> save -> load gives the same surrogate, and validation, propagation
and sensitivity work on the loaded engine."""
import json

import h5py
import numpy as np
import pytest
import yaml

from nuctrans_fastuq.bayesvalidrox import GPESkl, PCE, PCEGPR
from nuctrans_fastuq.surrogate.data_io import SECONDS_PER_YEAR
from nuctrans_fastuq.surrogate.engine_io import _SAVABLE_REG_METHODS, _equal, has_predictive_std, load_engine
from nuctrans_fastuq.surrogate.prepare_data import parse_distribution_spec
from nuctrans_fastuq.surrogate.runner import train_surrogate
from nuctrans_fastuq.uq.propagation import write_propagation
from nuctrans_fastuq.uq.sensitivity import read_header, sobol_indices, write_sensitivity

QOI = "q"
DEPTHS = (-20.0, -10.0)
TIMES = (10.0, 100.0, 1000.0)
FAST_ARD = ("FastARD", "FastARDExtended")
NO_STD = ("OLS", "PINV", "LARS", "LassoLars", "LassoLarsCV", "OMP")  # eval_metamodel gives std 0


def _exp_response(z, t, porosity, permeability):
    return 1e-9 * (1 - z / 10) * permeability * np.exp(35 * porosity * t / TIMES[-1])


def _write(path, porosity, permeability, value=_exp_response):
    """A depth profile with (z, t) keys; value(z, t, porosity, permeability) is the output over the runs."""
    rows = [(z, t) for t in TIMES for z in DEPTHS]
    with h5py.File(path, "w") as f:
        design = f.create_group("sampled_data/uncertain_parameters/rock_data/Host_rock")
        design["porosity"], design["permeability"] = porosity, permeability
        keys = f.create_group(f"simulation_results/{QOI}/keys")
        keys["0"] = np.array([z for z, _ in rows])
        keys["1"] = np.array([t for _, t in rows]) * SECONDS_PER_YEAR
        f[f"simulation_results/{QOI}/values"] = np.array([value(z, t, porosity, permeability) for z, t in rows])


def _uniform_inputs(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.1, 0.2, n), rng.uniform(1.0, 2.0, n)


def _scenario(root, porosity_spec="uniform(loc=0.1, scale=0.1)"):
    """The input distributions (scipy specs, as in the data hub): porosity as given, permeability uniform in [1, 2]."""
    (root / "rock_data").mkdir()
    entry = lambda spec: [{"probability_distribution": {"sampled_data": spec}}]  # noqa: E731
    (root / "rock_data" / "Host_rock.yaml").write_text(yaml.safe_dump({
        "porosity": entry(porosity_spec), "permeability": entry("uniform(loc=1.0, scale=1.0)")}))
    (root / "sampling_config.yaml").write_text(yaml.safe_dump(
        {"uncertain_parameters": {"rock_data": {"Host_rock": ["porosity", "permeability"]}}}))


@pytest.fixture
def case(tmp_path):
    _scenario(tmp_path)
    _write(tmp_path / "train.h5", *_uniform_inputs(40, seed=0))
    _write(tmp_path / "valid.h5", *_uniform_inputs(30, seed=1))
    return tmp_path


def _train(case, meta_model_opts, transform=None, validation="valid.h5"):
    return train_surrogate(
        meta_model_opts, parameters_path=case / "sampling_config.yaml", scenario_dir=case,
        training_path=case / "train.h5", validation_path=None if validation is None else case / validation,
        output_qoi=QOI, n_init=None, transform=transform, engine_path=case / "engine" / "engine.h5", scenario="test",
        seed=0, verbose=False)


def _x_new(n=25):
    rng = np.random.default_rng(7)
    return np.column_stack([rng.uniform(0.1, 0.2, n), rng.uniform(1.0, 2.0, n)])


def _same_predictions(trained, loaded):
    mean_t, std_t = trained.eval_metamodel(_x_new())
    mean_l, std_l = loaded.eval_metamodel(_x_new())
    for d in trained.out_names:
        np.testing.assert_array_equal(mean_l[d], mean_t[d])
        np.testing.assert_array_equal(std_l[d], std_t[d])


def _propagate(case, engine):
    out = case / "propagation.h5"
    write_propagation(engine, out, read_header(case / "engine" / "engine.h5"), {"n_samples": 50, "seed": 3})
    with h5py.File(out, "r") as f:
        mean, std = f["output/mean"][()], f["output/std"][()]
    assert mean.shape == std.shape == (50, len(TIMES), len(DEPTHS))
    assert np.all(np.isfinite(mean))
    return std


def _version(case):
    with h5py.File(case / "engine" / "engine.h5", "r") as f:
        return int(f.attrs["format_version"]), str(f.attrs["surrogate_type"])


@pytest.mark.parametrize("method", _SAVABLE_REG_METHODS)
def test_a_pce_comes_back_from_the_file_unchanged(case, method):
    trained = _train(case, lambda inputs: PCE(input_obj=inputs, meta_model_type="aPCE", pce_reg_method=method,
                                              pce_deg=[3]))
    loaded = load_engine(case / "engine" / "engine.h5")

    meta_t, meta_l = trained.meta_model, loaded.meta_model
    assert _equal(meta_l._clf_poly, meta_t._clf_poly)  # every fitted regressor, attribute by attribute
    assert _equal(meta_l.first_out, meta_t.first_out)
    assert _equal(meta_l._coeffs_dict, meta_t._coeffs_dict) and _equal(meta_l._basis_dict, meta_t._basis_dict)
    _same_predictions(trained, loaded)
    # FastARD needs nothing new: still version 1, so that older readers keep reading it
    assert _version(case) == ((1 if method in FAST_ARD else 2), "pce")

    # validation: the sigma-based criteria only where the surrogate has a sigma (how good the fit is depends on the
    # method, and is not what this test is about)
    metrics = json.loads((case / "engine" / "validation_metrics.json").read_text())
    assert all(np.all(np.isfinite(metrics["r2"][str(z)])) for z in DEPTHS)
    has_std = method not in NO_STD
    assert has_predictive_std(meta_l) == has_predictive_std(meta_t) == has_std
    assert ("P95" in metrics) == has_std and ("norm_error" in metrics) == has_std

    # propagation: the std where there is one, NaN where there is none
    std = _propagate(case, loaded)
    assert np.all(std >= 0) if has_std else np.all(np.isnan(std))

    # sensitivity from the PCE coefficients: the same as from the trained engine
    si_t, si_l = sobol_indices(trained, method="pce"), sobol_indices(loaded, method="pce")
    for key in ("S1", "ST"):
        np.testing.assert_array_equal(si_l[key], si_t[key])


@pytest.mark.parametrize("bootstrap_method", ["fast", "normal"])
@pytest.mark.parametrize("method", ["FastARD", "OLS", "BRR"])
def test_a_bootstrapped_pce_comes_back_from_the_file_unchanged(case, method, bootstrap_method):
    trained = _train(case, lambda inputs: PCE(input_obj=inputs, meta_model_type="aPCE", pce_reg_method=method,
                                              pce_deg=[3], n_bootstrap_itrs=3, bootstrap_method=bootstrap_method))
    loaded = load_engine(case / "engine" / "engine.h5")

    meta_t, meta_l = trained.meta_model, loaded.meta_model
    assert sorted(meta_l._coeffs_dict) == ["b_1", "b_2", "b_3"]  # every replicate
    assert _equal(meta_l._clf_poly, meta_t._clf_poly) and _equal(meta_l.first_out, meta_t.first_out)
    assert _equal(meta_l._coeffs_dict, meta_t._coeffs_dict) and _equal(meta_l._basis_dict, meta_t._basis_dict)
    _same_predictions(trained, loaded)
    assert _version(case) == ((1 if method in FAST_ARD else 2), "pce")

    # the spread of the replicates is a predictive std, also for OLS, which has none without bootstrap
    assert has_predictive_std(meta_l) and has_predictive_std(meta_t)
    assert "P95" in json.loads((case / "engine" / "validation_metrics.json").read_text())
    std = _propagate(case, loaded)
    assert np.all(np.isfinite(std)) and np.all(std >= 0)


@pytest.mark.parametrize("bootstrap_method", ["fast", "normal"])
@pytest.mark.parametrize("transform", [None, "log"])
def test_a_bootstrapped_pce_validates_as_well_as_a_single_fit(case, transform, bootstrap_method):
    # every replicate is fitted to resampled (input, output) pairs; a replicate fitted to the outputs of other inputs
    # has no skill, and the mean over the replicates then fails the validation (R2 about 0 instead of 0.99)
    _train(case, lambda inputs: PCE(input_obj=inputs, meta_model_type="aPCE", pce_reg_method="FastARD", pce_deg=[3],
                                    n_bootstrap_itrs=10, bootstrap_method=bootstrap_method), transform=transform)
    r2 = json.loads((case / "engine" / "validation_metrics.json").read_text())["r2"]
    assert np.all(np.array(list(r2.values()), dtype=float) > 0.98)


@pytest.mark.parametrize("noisy", [False, True])
@pytest.mark.parametrize("transform", [None, "log"])
def test_a_gp_comes_back_from_the_file_unchanged(case, transform, noisy):
    trained = _train(case, lambda inputs: GPESkl(input_obj=inputs, kernel_type="RBF", isotropy=False, noisy=noisy,
                                                 n_restarts=2), transform=transform)
    loaded = load_engine(case / "engine" / "engine.h5")

    # every GP, attribute by attribute: kernels, training data, and L_, which is computed again when loading
    assert _equal(loaded.meta_model._gp_poly, trained.meta_model._gp_poly)
    assert _equal(loaded.meta_model._x_scaler, trained.meta_model._x_scaler)
    _same_predictions(trained, loaded)
    assert _version(case) == (2, "gpe")
    with h5py.File(case / "engine" / "engine.h5", "r") as f:
        assert sorted(f["gpe/b_1"]) == ["X_train", "alpha", "y_train"]  # no L_: [sample, sample] per GP
        assert f["gpe/b_1/X_train"].shape == (40, 2)  # once, not once per GP
        assert f["gpe/b_1/y_train"].shape == f["gpe/b_1/alpha"].shape == (len(DEPTHS) * len(TIMES), 40)

    metrics = json.loads((case / "engine" / "validation_metrics.json").read_text())
    assert np.nanmean([np.nanmean(metrics["r2"][str(z)]) for z in DEPTHS]) > 0.9
    assert "P95" in metrics and "norm_error" in metrics
    std = _propagate(case, loaded)
    assert np.all(np.isfinite(std)) and np.all(std >= 0)

    # sensitivity: a GP has no PCE coefficients, so Monte Carlo through the loaded engine
    pytest.importorskip("SALib")
    header = read_header(case / "engine" / "engine.h5")
    used = write_sensitivity(loaded, case / "sobol.h5", header, {"n_samples": 64, "seed": 0})
    assert used["method"] == "monte_carlo"
    with h5py.File(case / "sobol.h5", "r") as f:
        st = f["ST"][()]
    assert st.shape == (2, len(TIMES), len(DEPTHS)) and np.all(np.isfinite(st))
    with pytest.raises(ValueError, match="no PCE coefficients"):
        write_sensitivity(loaded, case / "pce.h5", header, {"method": "pce"})


@pytest.mark.parametrize("gp", [
    {"kernel_type": "Matern", "isotropy": False},
    {"kernel_type": "Matern", "isotropy": True},
    {"kernel_type": "RBF", "isotropy": True},
], ids=["Matern-anisotropic", "Matern-isotropic", "RBF-isotropic"])
def test_each_gp_kernel_comes_back_from_the_file_unchanged(case, gp):
    """The other kernel settings offered (RQ and auto_select are refused, runner._check_supported)."""
    trained = _train(case, lambda inputs: GPESkl(input_obj=inputs, n_restarts=2, **gp), validation=None)
    loaded = load_engine(case / "engine" / "engine.h5")
    assert _equal(loaded.meta_model._gp_poly, trained.meta_model._gp_poly)
    _same_predictions(trained, loaded)


@pytest.mark.parametrize("gp", [
    {"normalize_x_method": "none"},
    {"normalize_x_method": "standard"},
    {"transform_y_method": "none"},
    {"n_bootstrap_itrs": 2},
], ids=["x-unscaled", "x-standardized", "y-unnormalized", "bootstrapped"])
def test_each_gp_scaling_and_bootstrap_setting_comes_back_from_the_file_unchanged(case, gp):
    """The input scaler of each replicate (None, StandardScaler or the default MinMaxScaler), and one set of GPs per
    replicate."""
    trained = _train(case, lambda inputs: GPESkl(input_obj=inputs, kernel_type="RBF", isotropy=False, n_restarts=2,
                                                 **gp), validation=None)
    loaded = load_engine(case / "engine" / "engine.h5")
    assert len(loaded.meta_model._gp_poly) == gp.get("n_bootstrap_itrs", 1)
    assert _equal(loaded.meta_model._gp_poly, trained.meta_model._gp_poly)
    assert _equal(loaded.meta_model._x_scaler, trained.meta_model._x_scaler)
    _same_predictions(trained, loaded)


def test_a_surrogate_the_file_cannot_hold_fails_before_the_training(case):
    with pytest.raises(NotImplementedError, match="PCEGPR"):
        _train(case, lambda inputs: PCEGPR(input_obj=inputs, pce_model_type="aPCE"))
    assert not (case / "engine").exists()


# Classical PCE (type "PCE"): porosity spec, and the polynomials of its classical PCE (permeability: uniform, Legendre)
CLASSICAL = {
    "uniform": ("uniform(loc=0.1, scale=0.1)", "legendre"),
    "norm": ("norm(loc=0.15, scale=0.02)", "hermite"),
    "lognorm": ("lognorm(s=0.3, scale=0.15)", "hermite"),
    "truncnorm": ("truncnorm(a=-2, b=2, loc=0.15, scale=0.02)", "hermite"),
}
# Inputs BayesValidRox cannot transform for a classical PCE (InputSpace.transform raises when the training starts)
UNTRANSFORMABLE = {
    "gamma": "gamma(a=5, scale=0.03)",
    "beta": "beta(a=2, b=3, loc=0.1, scale=0.1)",
    "weibull": "weibull_min(c=2, scale=0.15)",
    "expon": "expon(loc=0.1, scale=0.03)",
}


def _classical_pce(inputs):
    return PCE(input_obj=inputs, meta_model_type="PCE", pce_reg_method="FastARD", pce_deg=[3])


def _smooth_response(z, t, porosity, permeability):
    """Smooth in both inputs, so that a degree-3 PCE fits it whatever the input distribution."""
    s = t / TIMES[-1]
    return (1 - z / 10) * (permeability + 3 * porosity * s + 10 * porosity * permeability * s)


def _classical_case(root, porosity_spec, n=80):
    """Training data with porosity drawn from its distribution, as the sampling box draws it."""
    _scenario(root, porosity_spec)
    rng = np.random.default_rng(0)
    porosity = parse_distribution_spec(porosity_spec).rvs(size=n, random_state=rng)
    _write(root / "train.h5", porosity, rng.uniform(1.0, 2.0, n), value=_smooth_response)


@pytest.mark.parametrize("dist", CLASSICAL)
def test_a_classical_pce_comes_back_from_the_file_unchanged(tmp_path, dist):
    spec, poly = CLASSICAL[dist]
    _classical_case(tmp_path, spec)
    trained = _train(tmp_path, _classical_pce, validation=None)
    assert trained.meta_model.input_space.poly_types == [poly, "legendre"]  # not the arbitrary ones of an aPCE
    loaded = load_engine(tmp_path / "engine" / "engine.h5")

    assert _equal(loaded.meta_model._clf_poly, trained.meta_model._clf_poly)
    assert loaded.meta_model.input_space.poly_types == [poly, "legendre"]
    x = np.asarray(trained.exp_design.generate_samples(50, "random"), dtype=float)  # from the input distributions
    (mean_t, std_t), (mean_l, std_l) = trained.eval_metamodel(x), loaded.eval_metamodel(x)
    for d in trained.out_names:
        np.testing.assert_array_equal(mean_l[d], mean_t[d])
        np.testing.assert_array_equal(std_l[d], std_t[d])
    std = _propagate(tmp_path, loaded)
    assert np.all(np.isfinite(std)) and np.all(std >= 0)

    # Sobol indices from the coefficients: the same after loading, and those of the surrogate itself (Monte Carlo
    # through it), which holds only if the basis is orthonormal under the input distribution
    si_t, si_l = sobol_indices(trained, method="pce"), sobol_indices(loaded, method="pce")
    for key in ("S1", "ST"):
        np.testing.assert_array_equal(si_l[key], si_t[key])
    pytest.importorskip("SALib")
    mc = sobol_indices(loaded, method="monte_carlo", n_samples=1024, seed=0)
    np.testing.assert_allclose(si_l["ST"], mc["ST"], atol=0.03)


@pytest.mark.parametrize("dist", UNTRANSFORMABLE)
def test_a_classical_pce_of_inputs_bayesvalidrox_cannot_transform_fails_before_the_training(tmp_path, dist):
    _classical_case(tmp_path, UNTRANSFORMABLE[dist])
    with pytest.raises(NotImplementedError, match=f"not '{dist}'"):  # rather than BayesValidRox's own error
        _train(tmp_path, _classical_pce, validation=None)
    assert not (tmp_path / "engine").exists()
