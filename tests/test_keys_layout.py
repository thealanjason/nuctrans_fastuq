import h5py
import numpy as np
import pytest

from nuctrans_fastuq.surrogate.data_io import SECONDS_PER_YEAR, describe, load_and_extract_data


@pytest.mark.parametrize("group", [True, False])
def test_field_keys_both_layouts(tmp_path, group):
    cols = [np.zeros(2), np.zeros(2), np.array([0.0, -10.0]), np.full(2, SECONDS_PER_YEAR)]
    p = tmp_path / "field.h5"
    with h5py.File(p, "w") as h:
        h["sampled_data/uncertain_parameters/rock_data/Host_rock/porosity"] = np.array([0.1, 0.2])
        if group:
            for i, c in enumerate(cols):
                h[f"simulation_results/conc/keys/{i}"] = c
        else:
            h["simulation_results/conc/keys"] = np.column_stack(cols)
        h["simulation_results/conc/values"] = np.array([[1.0, 2.0], [3.0, 4.0]])
    _, y, _, _ = load_and_extract_data(p, "conc", z_interest=[-10.0])
    assert np.allclose(y["-10.0"], [[3.0], [4.0]])


def _field_file(path, cols, values):
    with h5py.File(path, "w") as h:
        h["sampled_data/uncertain_parameters/rock_data/Host_rock/porosity"] = np.array([0.1, 0.2])
        for i, c in enumerate(cols):
            h[f"simulation_results/conc/keys/{i}"] = c
        h["simulation_results/conc/values"] = values
    return path


def test_field_keys_with_depth_and_time_only(tmp_path):
    """get_field_component_index [2]: the model box writes (z, t) instead of (x, y, z, t)."""
    p = _field_file(tmp_path / "zt.h5", [np.array([0.0, -10.0]), np.full(2, SECONDS_PER_YEAR)],
                    np.array([[1.0, 2.0], [3.0, 4.0]]))
    _, y, _, t = load_and_extract_data(p, "conc", z_interest=[-10.0])
    assert np.allclose(y["-10.0"], [[3.0], [4.0]])
    assert np.allclose(t, [1.0])


@pytest.mark.parametrize("layout", ["xyzt", "zt"])
def test_vector_qoi_keeps_the_z_component(tmp_path, layout):
    """The components follow get_field_component_index: (x, y, z) for [0, 1, 2], (z,) for [2]."""
    z, t = np.array([0.0, -10.0]), np.full(2, SECONDS_PER_YEAR)
    cols = [np.zeros(2), np.zeros(2), z, t] if layout == "xyzt" else [z, t]
    flux_z = np.array([[1.0, 2.0], [3.0, 4.0]])  # (n_points, n_samples)
    other = np.full_like(flux_z, 99.0)
    comps = [other, other, flux_z] if layout == "xyzt" else [flux_z]
    p = _field_file(tmp_path / "flux.h5", cols, np.stack(comps, axis=-1))
    _, y, _, _ = load_and_extract_data(p, "conc", z_interest=[-10.0])
    assert np.allclose(y["-10.0"], [[3.0], [4.0]])


def test_describe_lists_field_and_aggregated_qois(tmp_path, capsys):
    p = _field_file(tmp_path / "both.h5", [np.array([0.0, -10.0]), np.full(2, SECONDS_PER_YEAR)],
                    np.array([[1.0, 2.0], [3.0, 4.0]]))
    with h5py.File(p, "a") as h:
        h.create_dataset("simulation_results/rate/keys/0", data=["Clay", "Clay"], dtype=h5py.string_dtype())
        h["simulation_results/rate/keys/1"] = np.array([0.0, SECONDS_PER_YEAR])
        h["simulation_results/rate/values"] = np.array([[0.0, 0.0], [1.0, 2.0]])
    describe(p)
    out = capsys.readouterr().out
    assert "conc: 2 depths x 1 time steps" in out
    assert "rate: 1 labels x 2 time steps" in out
