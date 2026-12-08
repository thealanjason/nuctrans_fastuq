"""Input distributions from the data-hub specs."""
import numpy as np
import pytest
import scipy.stats as st

from nuctrans_fastuq.surrogate.prepare_data import get_params_chaospy


@pytest.mark.parametrize("spec", ["lognorm(s=0.54, scale=4.27e-14, loc=4.93e-14)",  # a real shifted spec
                                  "lognorm(s=0.12, scale=1.98e-09, loc=0.0)",
                                  "lognorm(0.5, 1.0, 2.0)"])  # positional: s, loc, scale
def test_lognorm_marginal_has_the_mean_and_std_of_the_spec(spec):
    params, kind = get_params_chaospy(spec)
    dist = eval("st." + spec)
    assert kind == "lognorm"
    np.testing.assert_allclose(params, [dist.mean(), dist.std()], rtol=1e-12)
