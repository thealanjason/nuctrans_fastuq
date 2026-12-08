"""Reading model results: the time steps, NaN, the variance filter and sampled geometry."""
import h5py
import numpy as np
import pytest

from nuctrans_fastuq.surrogate.data_io import SECONDS_PER_YEAR, load_and_extract_data

T_YEARS = (0.0, 10.0, 100.0)


def _write(path, depths, value, n=4, t_years=T_YEARS, design=None):
    """A field QoI 'conc' with (z, t) keys; value(z, t) gives the array over the n samples."""
    rows = [(z, t) for t in t_years for z in depths]
    with h5py.File(path, "w") as f:
        for name, x in (design or {"rock_data/Host_rock/porosity": np.linspace(0.1, 0.2, n)}).items():
            f[f"sampled_data/uncertain_parameters/{name}"] = x
        f["simulation_results/conc/keys/0"] = np.array([z for z, _ in rows])
        f["simulation_results/conc/keys/1"] = np.array([t for _, t in rows]) * SECONDS_PER_YEAR
        f["simulation_results/conc/values"] = np.array([value(z, t) for z, t in rows], dtype=float)
    return path


def _ramp(z, t):
    return np.linspace(1.0, 2.0, 4) * (t + 1)


def test_t_interest_outside_the_file_is_rejected(tmp_path):
    """E.g. times given in seconds: they would all fall on the last time step."""
    p = _write(tmp_path / "f.h5", [-10.0], _ramp)
    with pytest.raises(ValueError, match="years"):
        load_and_extract_data(p, "conc", t_interest=[10.0 * SECONDS_PER_YEAR])


def test_two_t_interest_on_one_time_step_are_rejected(tmp_path):
    p = _write(tmp_path / "f.h5", [-10.0], _ramp)
    with pytest.raises(ValueError, match="same time step"):
        load_and_extract_data(p, "conc", t_interest=[100.0, 90.0])


def test_t_interest_picks_the_nearest_time_steps(tmp_path):
    p = _write(tmp_path / "f.h5", [-10.0], _ramp)
    _, y, _, t = load_and_extract_data(p, "conc", t_interest=[9.0, 100.0])
    assert np.allclose(t, [10.0, 100.0])
    assert np.allclose(y["-10.0"][:, 0], np.linspace(1.0, 2.0, 4) * 11)


def test_nan_values_are_rejected_with_the_samples_named(tmp_path):
    def failed_run(z, t):
        v = _ramp(z, t)
        v[2] = np.nan
        return v
    p = _write(tmp_path / "f.h5", [-10.0], failed_run)
    with pytest.raises(ValueError, match=r"samples \[2\]"):
        load_and_extract_data(p, "conc")


def _nan_at_minus_10(z, t):
    v = _ramp(z, t)
    if z == -10.0:
        v[1] = np.nan
    return v


def test_nan_at_a_depth_outside_the_selection_does_not_matter(tmp_path):
    p = _write(tmp_path / "f.h5", [-30.0, -20.0, -10.0], _nan_at_minus_10)
    _, y, _, _ = load_and_extract_data(p, "conc", z_range=[(-15.0, -35.0)], z_min_variance=1e-30)
    assert list(y) == ["-20.0", "-30.0"]


def test_nan_in_the_selection_is_reported_not_dropped_as_flat(tmp_path):
    """The variance of a NaN column is NaN; the variance filter must not read that as 'does not vary'."""
    p = _write(tmp_path / "f.h5", [-30.0, -20.0, -10.0], _nan_at_minus_10)
    with pytest.raises(ValueError, match=r"samples \[1\]"):
        load_and_extract_data(p, "conc", z_range=[(0.0, -35.0)], z_min_variance=1e-30)


def test_min_variance_drops_flat_depths_without_z_interest(tmp_path):
    p = _write(tmp_path / "f.h5", [-20.0, -10.0], lambda z, t: _ramp(z, t) if z == -10.0 else np.ones(4))
    _, y, _, _ = load_and_extract_data(p, "conc", z_min_variance=1e-30)
    assert list(y) == ["-10.0"]


GEOMETRY = {"geometry/rock_interface/A_bottom": np.full(4, -20.0), "geometry/rock_interface/C_bottom": np.full(4, -80.0)}
GEOMETRY_PARAMS = ["geometry_rock_interface_A_bottom", "geometry_rock_interface_C_bottom"]


def test_depth_ranges_are_rejected_with_sampled_geometry(tmp_path):
    """The sampled-geometry reader reads named boundaries only; a range would be ignored."""
    p = _write(tmp_path / "f.h5", [-100.0, -50.0, 0.0], lambda z, t: np.full(4, -z), design=GEOMETRY)
    with pytest.raises(ValueError, match="ranges"):
        load_and_extract_data(p, "conc", z_interest=["A_bottom"], param_names=GEOMETRY_PARAMS,
                              z_range=[(-10.0, -60.0)])


def test_layer_top_is_the_interface_above_even_when_that_one_is_not_sampled(tmp_path):
    """A_bottom and C_bottom are sampled, B_bottom stays at its nominal -50 m: the top of C is B_bottom."""
    depths = [float(z) for z in range(-100, 1, 10)]
    p = _write(tmp_path / "f.h5", depths, lambda z, t: np.full(4, -z), design=GEOMETRY)  # value = depth below 0
    nominal = {"A_top": 0.0, "A_bottom": -20.0, "B_bottom": -50.0, "C_bottom": -80.0}
    _, y, _, _ = load_and_extract_data(p, "conc", z_interest=["C_top"], param_names=GEOMETRY_PARAMS,
                                       interfaces=nominal)
    assert np.allclose(y["C_top"], 50.0)
