"""Experiment: the surrogate settings of a config.yaml, read without training anything."""
import pytest
import yaml

from nuctrans_fastuq.bayesvalidrox import Input
from nuctrans_fastuq.surrogate.data_io import QOI_DEFAULT
from nuctrans_fastuq.surrogate.engine_io import _SAVABLE_REG_METHODS
from nuctrans_fastuq.surrogate.experiment import Experiment


def _exp(tmp_path, **surrogate):
    """A scenario with layers A (0 to -50 m) and B (-50 to -120 m), the geometry not sampled."""
    (tmp_path / "geometry").mkdir(exist_ok=True)
    (tmp_path / "geometry" / "rock_interface.yaml").write_text(yaml.safe_dump(
        {"A_top": [{"value": 0.0}], "A_bottom": [{"value": -50.0}], "B_bottom": [{"value": -120.0}]}))
    return Experiment(name="test", path=tmp_path / "config.yaml", raw={"scenario": "test", "surrogate": {"seed": 0, **surrogate}},
                      parameters_file=tmp_path / "sampling_config.yaml", scenario_folder=tmp_path)


@pytest.mark.parametrize("z_interest", [[["A_bottom", "B_bottom"]], [["B_top", "B_bottom"]], [{"range": ["B_bottom", "B_top"]}],
                                        {"range": ["A_bottom", "B_bottom"]}, [[-50, "B_bottom"]]])
def test_range_bounds_can_be_interface_names(tmp_path, z_interest):
    exp = _exp(tmp_path, z_interest=z_interest)
    assert exp.z_range == [(-50.0, -120.0)]
    assert exp.z_interest is None


def test_a_misspelled_range_bound_is_an_error(tmp_path):
    """It used to stay a string in the range and fail later, when reading the data, with an unrelated TypeError."""
    with pytest.raises(KeyError, match="B_bottm"):
        _exp(tmp_path, z_interest=[["A_bottom", "B_bottm"]]).z_range


def test_a_range_entry_without_range_is_an_error(tmp_path):
    with pytest.raises(KeyError, match="range"):
        _exp(tmp_path, z_interest=[-10, {"rnage": [-20, -30]}]).z_range


def test_a_range_has_two_bounds(tmp_path):
    with pytest.raises(ValueError, match=r"\[top, bottom\]"):
        _exp(tmp_path, z_interest=[[-100, -200, -300]]).z_range


def test_single_depths_and_ranges_together(tmp_path):
    exp = _exp(tmp_path, z_interest=["A_bottom", -60, [-70, -80]])
    assert exp.z_interest == [-50.0, -60.0]
    assert exp.z_range == [(-70.0, -80.0)]


@pytest.mark.parametrize("value", ["transform:", "transform: no", "transform: false", "transform: none", "transform: None", "transform: ''"])
def test_no_transform_in_any_spelling(tmp_path, value):
    """YAML reads `no` as False; the runner must get None, not the string "False"."""
    assert _exp(tmp_path, **yaml.safe_load(value)).transform is None


def test_a_transform_is_passed_on(tmp_path):
    assert _exp(tmp_path, transform="log").transform == "log"


def test_qoi_settings_left_empty_take_the_defaults(tmp_path):
    """`unit:` with no value is None in the YAML; the engine file needs a string."""
    assert _exp(tmp_path, qoi={"unit": None, "floor": 1e-20}).qoi == {**QOI_DEFAULT, "floor": 1e-20}


def test_the_default_regression_can_be_saved(tmp_path):
    assert _exp(tmp_path).pce_options["reg_method"] in _SAVABLE_REG_METHODS


@pytest.mark.parametrize("gp_opts, n", [({}, 1), ({"n_bootstrap_itrs": 4}, 4)])
def test_the_gp_bootstrap_setting_reaches_the_gp(tmp_path, gp_opts, n):
    """gp_opts.n_bootstrap_itrs used to be left out of the GP, which was then never bootstrapped."""
    inputs = Input()
    inputs.add_marginals(name="x", dist_type="unif", parameters=[0, 1])
    exp = _exp(tmp_path, type="gpe", gp_opts=gp_opts)
    assert exp.gp_options["n_bootstrap_itrs"] == n  # recorded in the engine file and the manifest
    assert exp.build_meta_model_opts()(inputs).n_bootstrap_itrs == n
