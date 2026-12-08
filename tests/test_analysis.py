"""The analysis plots on depth profiles and on spatially aggregated outputs (labels instead of depths)."""
import matplotlib
import numpy as np
import pytest
from matplotlib.axes import Axes

from nuctrans_fastuq.analysis.io import depth_index, time_label
from nuctrans_fastuq.analysis.plots import setup
from nuctrans_fastuq.analysis.plots.inputs import inputs
from nuctrans_fastuq.analysis.plots.propagation import distribution, profile, timeseries
from nuctrans_fastuq.analysis.plots.sensitivity import sobol_heatmap, sobol_ranking
from nuctrans_fastuq.analysis.stats import HEADER, key_numbers

LAYERS = [("Host_rock", 0.0, -50.0), ("Clay", -50.0, -120.0)]


def _propagation(depth_z, names, values, time=(0.0, 10.0, 100.0)):
    return {"output_qoi": "I-129", "qoi_unit": "mol/m³", "axes/depth": np.array(names), "axes/depth_z": np.asarray(depth_z, float),
            "axes/time": np.asarray(time, float), "output/mean": values}


def _values(n_depths, n=200):
    values = np.random.default_rng(0).lognormal(-20, 1, (n, 3, n_depths))
    values[:, 0] = 0.0  # nothing has arrived at t = 0
    return values


def _labels():
    return _propagation([np.nan, np.nan], ["Host_rock", "Clay"], _values(2))


def test_a_label_is_found_by_name():
    assert depth_index(_labels(), "Clay") == (1, "Clay")


def test_a_depth_in_m_on_labels_is_an_error():
    """It used to return the first label."""
    with pytest.raises(ValueError, match="labels"):
        depth_index(_labels(), -100)


def test_depth_titles_keep_the_decimals():
    data = _propagation([-463.5, -10.0], ["-463.5", "-10.0"], _values(2))
    assert depth_index(data, -460)[1] == "-463.5 m"
    assert depth_index(data, -10)[1] == "-10 m"


@pytest.mark.parametrize("t, label", [(0, "t = 0 yr"), (150, "t = 150 yr"), (25000, "t = 2.5e4 yr"), (5e4, "t = 5e4 yr"), (1e6, "t = 1e6 yr")])
def test_time_labels(t, label):
    assert time_label(t) == label


def test_distribution_of_equal_samples(tmp_path):
    """At t = 0 every sample is 0: there is no histogram or density, but the plot is drawn."""
    distribution(_labels(), tmp_path / "d.png", "Host_rock", 0)
    assert (tmp_path / "d.png").exists()


@pytest.mark.parametrize("layers, stratigraphy", [(None, False), (LAYERS, True)])
def test_timeseries_of_a_label(tmp_path, layers, stratigraphy):
    timeseries(_labels(), layers, tmp_path / "t.png", "Clay", stratigraphy=stratigraphy)
    assert (tmp_path / "t.png").exists()


def test_profile_of_labels_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="labels"):
        profile(_labels(), LAYERS, tmp_path / "p.png")


def test_profile_draws_the_depths_in_order(tmp_path, monkeypatch):
    """The band is one polygon along z: depths stored out of order would draw it zig-zagging."""
    drawn, original = [], Axes.fill_betweenx

    def record(self, y, *args, **kwargs):
        drawn.append(np.asarray(y))
        return original(self, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "fill_betweenx", record)
    profile(_propagation([-10.0, -30.0, -20.0], ["-10.0", "-30.0", "-20.0"], _values(3)), LAYERS, tmp_path / "p.png", times=[100])
    assert len(drawn) == 1 and np.all(np.diff(drawn[0]) > 0)


def test_the_plots_ignore_the_bayesvalidrox_style():
    """Importing the surrogate code applies the BayesValidRox style (LaTeX text, serif font) to the whole process;
    the plots must look the same with and without it, and must not need LaTeX."""
    import nuctrans_fastuq.surrogate.runner  # noqa: F401

    _, _, _, rc = setup(_labels(), None, None, 1)
    for key in ("text.usetex", "font.family", "axes.grid"):
        assert rc[key] == matplotlib.rcParamsDefault[key]


def _with_inputs(propagation, names, n=200):
    rng = np.random.default_rng(1)
    propagation = {**propagation, "axes/parameter_names": np.array(names), "input/X": rng.uniform(0.1, 0.2, (n, len(names)))}
    return {**{k: "" for k in HEADER}, **propagation}


def _sensitivity(propagation):
    shape = (len(propagation["axes/parameter_names"]),) + propagation["output/mean"].shape[1:]
    return {"axes/parameter_names": propagation["axes/parameter_names"], "ST": np.ones(shape)}


ROWS = [("Host rock porosity", 0)]


@pytest.mark.parametrize("labels", [{"Repo top": -462.5, "Repo bottom": -463.5}, {-462.5: "Repo top", -463.5: "Repo bottom"}])
def test_key_numbers_take_the_labels_as_scenario_yaml_writes_them(labels):
    """scenario.yaml has analysis.labels as {name: depth}; key_numbers expected {depth: name} and stopped with
    "'Repo top' is not in list". Both work now."""
    data = _with_inputs(_propagation([-10.0, -462.5, -463.5], ["-10.0", "-462.5", "-463.5"], _values(3)), ["rock_data_Host_rock_porosity"])
    depths = key_numbers(data, _sensitivity(data), ROWS, labels=labels)["depths"]
    assert list(depths) == ["Repo top", "Repo bottom"]
    assert depths["Repo bottom"]["peak"]["median"] == pytest.approx(np.median(data["output/mean"][:, :, 2].max(axis=1)))


@pytest.mark.parametrize("labels", [{"Host rock zone": "Clay"}, {"Clay": "Host rock zone"}])
def test_key_numbers_take_labels_of_label_outputs_either_way(labels):
    data = _with_inputs(_labels(), ["rock_data_Host_rock_porosity"])
    depths = key_numbers(data, _sensitivity(data), ROWS, labels=labels)["depths"]
    assert list(depths) == ["Host rock zone"]
    assert depths["Host rock zone"]["peak"]["median"] == pytest.approx(np.median(data["output/mean"][:, :, 1].max(axis=1)))


def test_key_numbers_name_a_label_they_cannot_find():
    data = _with_inputs(_labels(), ["rock_data_Host_rock_porosity"])
    with pytest.raises(ValueError, match="Hostrock"):
        key_numbers(data, _sensitivity(data), ROWS, labels={"Repo": "Hostrock"})


@pytest.mark.parametrize("units", [{"rock_data_Host_rock_porosity": "-", "rock_data_Clay_density": "kg/m³"},  # io.parameter_units
                                   {"Host rock porosity": "-", "Clay density": "kg/m³"}])
def test_inputs_titles_show_the_units(tmp_path, monkeypatch, units):
    """io.parameter_units keys the units by parameter name; inputs looked them up by label only and drew no unit."""
    titles, original = [], Axes.set_title

    def record(self, label, *args, **kwargs):
        titles.append(label)
        return original(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", record)
    data = _with_inputs(_labels(), ["rock_data_Host_rock_porosity", "rock_data_Clay_porosity", "rock_data_Clay_density"])
    inputs(data, LAYERS, tmp_path / "i.png", units=units)
    assert sorted(titles) == ["Density [kg/m³]", "Porosity [-]"]


# ---------------------------------------------------------------- a sensitivity file of the peak (quantity: peak)

def _peak_file(data, st, over="time", time=(0.0, 10.0, 100.0)):
    """As read_uq gives a file written with quantity: peak: ST [param, depth] over time, [param, time] over depth."""
    return {"output_qoi": "I-129", "qoi_unit": "mol/yr", "axes/parameter_names": data["axes/parameter_names"],
            "axes/depth": data["axes/depth"], "axes/depth_z": data["axes/depth_z"], "axes/time": np.asarray(time, float),
            "quantity": "peak", "over": over, "ST": np.asarray(st, float)}


def _titles(monkeypatch):
    titles, original = [], Axes.set_title
    monkeypatch.setattr(Axes, "set_title", lambda self, label, *a, **k: titles.append(label) or original(self, label, *a, **k))
    return titles


def test_the_ranking_of_the_peak_over_time(tmp_path, monkeypatch):
    titles = _titles(monkeypatch)
    data = _with_inputs(_labels(), ["rock_data_Host_rock_porosity", "rock_data_Clay_porosity"])
    peak = _peak_file(data, [[0.7, 0.1], [0.3, 0.9]])
    sobol_ranking(peak, tmp_path / "r.png", "Clay")
    assert (tmp_path / "r.png").exists() and titles[-1] == "Clay [peak over 0–100 yr]"
    with pytest.raises(ValueError, match="no time to choose"):
        sobol_ranking(peak, tmp_path / "r.png", "Clay", time=100.0)
    with pytest.raises(ValueError, match="plot them with sobol_ranking"):
        sobol_heatmap(peak, tmp_path / "h.png", "Clay")


def test_the_plots_of_the_peak_over_depth(tmp_path, monkeypatch):
    titles = _titles(monkeypatch)
    data = _with_inputs(_propagation([-10.0, -60.0], ["-10.0", "-60.0"], _values(2)), ["rock_data_Host_rock_porosity", "rock_data_Clay_porosity"])
    peak = _peak_file(data, [[0.2, 0.7, 0.9], [0.8, 0.3, 0.1]], over="depth")  # [param, time]
    sobol_heatmap(peak, tmp_path / "h.png")
    sobol_ranking(peak, tmp_path / "r.png", time=10.0)
    assert (tmp_path / "h.png").exists() and (tmp_path / "r.png").exists()
    assert titles[-2:] == ["Peak over depth", "Peak over depth [t = 10 yr]"]
    for plot in (sobol_heatmap, sobol_ranking):
        with pytest.raises(ValueError, match="no depth to choose"):
            plot(peak, tmp_path / "x.png", -10.0)
    with pytest.raises(ValueError, match="give the depth"):
        sobol_ranking({**peak, "quantity": None, "ST": np.zeros((2, 3, 2))}, tmp_path / "x.png")


def _profile_data():
    return _with_inputs(_propagation([-10.0, -60.0], ["-10.0", "-60.0"], _values(2)), ["rock_data_Host_rock_porosity", "rock_data_Clay_porosity"])


def _at_60_m(data, st):
    """A file of the peak over time at -60 m (quantity: peak, depth: -60): that depth only."""
    return {**_peak_file(data, st), "axes/depth": data["axes/depth"][1:], "axes/depth_z": data["axes/depth_z"][1:]}


def test_a_file_of_the_peak_at_one_depth_needs_no_depth(tmp_path, monkeypatch):
    titles = _titles(monkeypatch)
    sobol_ranking(_at_60_m(_profile_data(), [[0.1], [0.9]]), tmp_path / "r.png")
    assert titles[-1] == "-60 m [peak over 0–100 yr]"


def test_key_numbers_take_the_drivers_of_the_peak_over_time():
    data = _with_inputs(_labels(), ["rock_data_Host_rock_porosity", "rock_data_Clay_porosity"])
    rows = [("Host rock porosity", 0), ("Clay porosity", 1)]
    clay = key_numbers(data, _peak_file(data, [[0.7, 0.1], [0.3, 0.9]]), rows, labels={"Clay": "Clay"})["depths"]["Clay"]
    assert [(d["label"], d["st"]) for d in clay["drivers"]] == [("Clay porosity", 0.9), ("Host rock porosity", 0.1)]
    assert clay["peak"]["median"] == pytest.approx(np.median(data["output/mean"][:, :, 1].max(axis=1)))
    with pytest.raises(ValueError, match="peak over depth"):
        key_numbers(data, _peak_file(data, np.zeros((2, 3)), over="depth"), rows)


def test_key_numbers_take_the_depth_of_the_peak_by_name():
    """A file of the peak at one depth has that depth only: its column is found by the depth's name."""
    data = _profile_data()
    rows = [("Host rock porosity", 0), ("Clay porosity", 1)]
    at_60_m = _at_60_m(data, [[0.2], [0.8]])
    result = key_numbers(data, at_60_m, rows)  # default: the depth of the file
    assert result["headline"] == "-60 m" and [(d["label"], d["st"]) for d in result["depths"]["-60 m"]["drivers"]] == [
        ("Clay porosity", 0.8), ("Host rock porosity", 0.2)]
    with pytest.raises(ValueError, match="no Sobol indices at Top: it has the peak at -60.00 m only"):
        key_numbers(data, at_60_m, rows, labels={"Top": -10.0})
