"""The bootstrap of BayesValidRox's _bootstrap_fit: every replicate is fitted to resampled (input, output) pairs."""
import numpy as np
import pytest

from nuctrans_fastuq.bayesvalidrox.surrogate_models.meta_model import _bootstrap_fit


class _Recorder:
    """The attributes _bootstrap_fit reads, and a fit that records the data of each replicate."""

    def __init__(self, n_samples, n_bootstrap_itrs, bootstrap_method):
        self.n_samples, self.n_bootstrap_itrs, self.bootstrap_method = n_samples, n_bootstrap_itrs, bootstrap_method
        self.dim_red_method, self.verbose, self.seen = "no", False, []

    @_bootstrap_fit
    def fit(self, X, y, b_i=0):
        self.seen.append((X, y))


def _outputs(x):
    """Two outputs that are functions of the inputs, so each output row names the input row it belongs to."""
    return {"a": np.column_stack([x[:, 0], 2 * x[:, 1]]), "b": x[:, :1] + x[:, 1:]}


@pytest.mark.parametrize("bootstrap_method", ["fast", "normal"])
def test_each_bootstrap_replicate_is_fitted_to_the_outputs_of_its_own_inputs(bootstrap_method):
    np.random.seed(0)  # _bootstrap_fit draws the resampling from the global numpy generator
    X = np.random.uniform(size=(50, 2))
    rec = _Recorder(len(X), 4, bootstrap_method)
    rec.fit(X, _outputs(X))

    assert len(rec.seen) == 4
    np.testing.assert_array_equal(rec.seen[0][0], X)  # the first replicate is the full training set
    for x_b, y_b in rec.seen:
        expected = _outputs(x_b)
        for key in expected:
            np.testing.assert_array_equal(y_b[key], expected[key])
    assert not any(np.array_equal(x_b, X) for x_b, _ in rec.seen[1:])  # the others are resampled
