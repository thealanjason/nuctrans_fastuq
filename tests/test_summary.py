"""The tables in training_summary.txt.

These are formatting functions over the dict validation_error returns, so they are
tested on constructed metrics rather than on a trained surrogate.
"""
import numpy as np

from nuctrans_fastuq.surrogate.runner import _build_summary_lines
from nuctrans_fastuq.surrogate.validation import validation_error


def _skewed(n=100, n_t=3, seed=0, scale=1e-7):
    """A right-skewed output at release-rate magnitudes."""
    return np.exp(np.random.default_rng(seed).normal(0, 1, (n, n_t))) * scale


def _summary(true_y, sim_y, **kwargs):
    metrics = validation_error(true_y, sim_y, **kwargs)
    return "\n".join(_build_summary_lines("aPCE / FastARD", 500, 1.0,
                                          metrics, list(sim_y)))


def test_no_validation_data_says_so_and_writes_no_tables():
    lines = _build_summary_lines("aPCE", 500, 1.0, None, ["A"])
    text = "\n".join(lines)
    assert "No validation data provided." in text
    assert "nRMSE" not in text


def test_first_table_reports_nrmse():
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.1})
    assert "nRMSE" in text


def test_bounds_table_gives_each_bound_in_physical_units():
    """The threshold comparison needs the bound's value, which a ratio cannot give."""
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.05})

    assert "Distribution bounds in physical units" in text
    body = text.split("Distribution bounds in physical units")[1]
    # one row per quantile, each carrying two values in scientific notation
    for q in (5, 50, 95):
        row = [ln for ln in body.splitlines() if ln.split()[1:2] == [str(q)]]
        assert len(row) == 1, f"expected exactly one row for q{q}"
        assert row[0].count("e-") == 2


def test_bounds_table_signed_column_shows_the_direction():
    """A uniform +5% bias displaces every bound by +5%; the sign must survive, since
    the absolute qXX_error in the table above cannot show which way a bound moved."""
    t = _skewed()
    high = _summary({"A": t}, {"A": t * 1.05})
    low = _summary({"A": t}, {"A": t * 0.95})

    assert "+5.0%" in high.split("Distribution bounds")[1]
    assert "-5.0%" in low.split("Distribution bounds")[1]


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
    assert "q95_error" in text


def test_tables_handle_fractional_quantiles():
    """The bounds table formatted its q column with 'd', so a fractional quantile
    crashed the summary even once the metrics themselves were computed."""
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.05}, quantiles=(2.5, 50, 97.5))

    assert "q02.5_error" in text and "q97.5_error" in text
    body = text.split("Distribution bounds in physical units")[1]
    # the q column reads 2.5 / 50 / 97.5, not 2 or 5.0
    cols = [ln.split()[1] for ln in body.splitlines() if ln.startswith("A ")]
    assert cols == ["2.5", "50", "97.5"], cols


def test_quantile_columns_are_ordered_by_number_not_by_string():
    """Sorting the keys as strings puts q02.5_error before q50_error by luck, but a
    one-digit quantile ahead of a two-digit one by mistake."""
    t = _skewed()
    text = _summary({"A": t}, {"A": t * 1.05}, quantiles=(97.5, 2.5, 50, 5))

    header = [ln for ln in text.splitlines() if "q50_error" in ln][0]
    order = [header.index(f"q{s}_error") for s in ("02.5", "05", "50", "97.5")]
    assert order == sorted(order), header
