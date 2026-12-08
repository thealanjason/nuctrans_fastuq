"""train_surrogate: settings that cannot work fail before the training, and the files of a run never mix with those
of an earlier run in the same folder."""
import json

import h5py
import numpy as np
import pytest
import yaml

from nuctrans_fastuq.bayesvalidrox import GPESkl, PCE
from nuctrans_fastuq.surrogate.data_io import SECONDS_PER_YEAR, load_and_extract_data
from nuctrans_fastuq.surrogate.runner import train_surrogate
from nuctrans_fastuq.surrogate.scaling import clipped_fraction, scale_data, scaled_range

QOI = "q"
DEPTHS = (-20.0, -10.0)
PARAMS = ["rock_data_Host_rock_porosity", "rock_data_Host_rock_permeability"]


def _inputs(n, seed, low=(0.1, 1.0)):
    """porosity in [low[0], 0.2], permeability in [low[1], 2]."""
    rng = np.random.default_rng(seed)
    return rng.uniform(low[0], 0.2, n), rng.uniform(low[1], 2.0, n)


def _positive(z, t, porosity, permeability, times):
    return 1e-9 * (1 - z / 10) * permeability * np.exp(35 * porosity * t / times[-1])


def _write(path, porosity, permeability, times=(10.0, 100.0, 1000.0), value=_positive):
    """A depth profile with (z, t) keys; value(z, t, porosity, permeability, times) is the output over the runs."""
    rows = [(z, t) for t in times for z in DEPTHS]
    with h5py.File(path, "w") as f:
        design = f.create_group("sampled_data/uncertain_parameters/rock_data/Host_rock")
        design["porosity"], design["permeability"] = porosity, permeability
        keys = f.create_group(f"simulation_results/{QOI}/keys")
        keys["0"] = np.array([z for z, _ in rows])
        keys["1"] = np.array([t for _, t in rows]) * SECONDS_PER_YEAR
        f[f"simulation_results/{QOI}/values"] = np.array([value(z, t, porosity, permeability, times) for z, t in rows])


@pytest.fixture
def case(tmp_path):
    (tmp_path / "rock_data").mkdir()
    entry = lambda spec: [{"probability_distribution": {"sampled_data": spec}}]  # noqa: E731
    (tmp_path / "rock_data" / "Host_rock.yaml").write_text(yaml.safe_dump({
        "porosity": entry("uniform(loc=0.1, scale=0.1)"), "permeability": entry("uniform(loc=1.0, scale=1.0)")}))
    (tmp_path / "sampling_config.yaml").write_text(yaml.safe_dump(
        {"uncertain_parameters": {"rock_data": {"Host_rock": ["porosity", "permeability"]}}}))
    _write(tmp_path / "train.h5", *_inputs(40, seed=0))
    _write(tmp_path / "valid.h5", *_inputs(30, seed=1))
    return tmp_path


def _train(case, reg="FastARD", validation="valid.h5", n_init=None, meta_model_opts=None):
    """meta_model_opts: the surrogate to train; None for an aPCE with regression reg."""
    return train_surrogate(
        meta_model_opts or (lambda inputs: PCE(input_obj=inputs, meta_model_type="aPCE", pce_reg_method=reg,
                                                pce_deg=[3])),
        parameters_path=case / "sampling_config.yaml", scenario_dir=case, training_path=case / "train.h5",
        validation_path=None if validation is None else case / validation, output_qoi=QOI, n_init=n_init,
        transform="log", engine_path=case / "engine" / "engine.h5", scenario="test", seed=0, verbose=False)


@pytest.mark.parametrize("reg", ["EBL", "SGDR", "sgdr"])
def test_a_regression_bayesvalidrox_gets_wrong_fails_before_the_training(case, reg):
    """EBL: the PCE cannot be evaluated. SGDR: BayesValidRox says it gives a predictive std, but the std is 0."""
    with pytest.raises(ValueError, match=f"reg_method '{reg}' is not offered"):
        _train(case, reg=reg)
    assert not (case / "engine").exists()


@pytest.mark.parametrize("isotropy", [False, True])
@pytest.mark.parametrize("gp, match", [
    ({"kernel_type": "RQ"}, "kernel_type 'RQ' is not offered"),
    ({"kernel_type": "RBF", "auto_select": True}, "auto_select is not offered"),
])
def test_a_gp_kernel_bayesvalidrox_gets_wrong_fails_before_the_training(case, gp, match, isotropy):
    """RQ has one length scale for all inputs: with one per input (isotropy False) BayesValidRox fails at the first
    fit. So RQ is not offered at all, nor auto_select, which tries RQ too."""
    with pytest.raises(ValueError, match=match):
        _train(case, meta_model_opts=lambda inputs: GPESkl(input_obj=inputs, isotropy=isotropy, **gp))
    assert not (case / "engine").exists()


def test_a_missing_validation_file_is_an_error(case):
    """It was a warning, which BayesValidRox switches off: the run then had no validation without telling."""
    with pytest.raises(FileNotFoundError, match="missing.h5"):
        _train(case, validation="missing.h5")


def test_validation_data_at_other_time_steps_is_an_error(case):
    """Each file picks its own nearest time steps; the metrics would compare different times."""
    _write(case / "valid.h5", *_inputs(30, seed=1), times=(20.0, 200.0, 2000.0))
    with pytest.raises(ValueError, match="other time steps"):
        _train(case)


def test_a_new_run_replaces_the_summary_and_the_metrics_of_the_one_before(case):
    out = case / "engine"
    _train(case)
    assert (out / "validation_metrics.json").exists()
    _train(case, validation=None)
    assert "No validation data provided." in (out / "training_summary.txt").read_text()
    assert not (out / "validation_metrics.json").exists()  # it described the engine that was replaced
    assert sorted(p.name for p in out.iterdir()) == ["engine.h5", "training_summary.txt"]


def test_the_clip_report_counts_against_the_samples_trained_on(case):
    """n_init = 20 trains on the first 20 samples; the predictions are clipped to their range (as a loaded engine
    does), so the clipped fractions must count against that range, not against the range of the whole file."""
    por, perm = _inputs(40, seed=0)
    por[:20], perm[:20] = _inputs(20, seed=2, low=(0.15, 1.5))  # the first 20 cover a corner of the input space
    _write(case / "train.h5", por, perm)
    engine = _train(case, n_init=20)

    y_pred, _ = engine.eval_metamodel(np.column_stack(_inputs(30, seed=1)))
    config = engine.scaling_config
    trained = clipped_fraction(y_pred, config, scaled_range({d: engine.exp_design.y[d] for d in engine.out_names}))
    _, y_file, _, _ = load_and_extract_data(case / "train.h5", QOI, param_names=PARAMS)
    whole_file = clipped_fraction(y_pred, config, scaled_range(scale_data(y_file, config)))
    assert any(not np.allclose(trained[side][d], whole_file[side][d]) for side in trained for d in engine.out_names)

    metrics = json.loads((case / "engine" / "validation_metrics.json").read_text())
    for side in ("below", "above"):
        for d in engine.out_names:
            np.testing.assert_allclose(metrics[f"clipped_{side}"][d], trained[side][d])


def _reached_at_the_last_step(z, t, porosity, permeability, times):
    """-20 m: 0 in every run until the last time step; -10 m: positive throughout."""
    if z == -20.0 and t < times[-1]:
        return np.zeros_like(porosity)
    return _positive(z, t, porosity, permeability, times)


def test_an_output_that_varies_at_the_last_of_20_time_steps_only_is_trained(case):
    """It varies at 1 of 20 steps (5%); the old rule (more than 5% of the steps must vary) stopped the run, while the
    same data with fewer time steps trained. Each (output, time step) gets its own fit, so it trains either way."""
    times = tuple(np.linspace(1e4, 1e6, 20))
    _write(case / "train.h5", *_inputs(40, seed=0), times=times, value=_reached_at_the_last_step)
    _write(case / "valid.h5", *_inputs(30, seed=1), times=times, value=_reached_at_the_last_step)
    engine = _train(case)

    assert set(engine.out_names) == {"-10.0", "-20.0"}
    r2 = json.loads((case / "engine" / "validation_metrics.json").read_text())["r2"]["-20.0"]
    assert np.isnan(r2[:-1]).all() and r2[-1] > 0.9  # undefined while all runs are 0, a working fit at the last step


def test_an_output_with_the_same_value_in_every_run_stops_the_run(case):
    """E.g. a node pinned by a boundary condition: nothing to fit at any time step."""
    def pinned(z, t, porosity, permeability, times):
        return np.ones_like(porosity) if z == -20.0 else _positive(z, t, porosity, permeability, times)

    _write(case / "train.h5", *_inputs(40, seed=0), value=pinned)
    with pytest.raises(ValueError, match="same value in every training run at every time step") as err:
        _train(case, validation=None)
    assert "\n    -20.0\n" in str(err.value) and "-10.0" not in str(err.value)  # the pinned output only
