import math

import numpy as np
import pytest

from option_pricing import monte_carlo_price
from option_pricing.experiments import BASE


@pytest.mark.parametrize("paired,budget", [(False, 1), (False, 0), (False, True), (False, 5.5),
                                         (True, 2), (True, 5), (True, -4)])
def test_bad_count(paired, budget):
    with pytest.raises(ValueError):
        monte_carlo_price(**BASE, n_evaluations=budget, antithetic=paired)


@pytest.mark.parametrize("paired,budget", [(True, 4), (False, 2), (True, 512), (False, 512)])
@pytest.mark.parametrize("option,sign", [("call", 1), ("put", -1)])
def test_seeded_terminal_estimator(paired, budget, option, sign):
    params = BASE | dict(r=-.02, T=.75, option=option)
    settings = dict(n_evaluations=budget, antithetic=paired, seed=37)
    result = monte_carlo_price(**params, **settings)
    assert result == monte_carlo_price(**params, **settings)
    count = budget // 2 if paired else budget
    z = np.random.default_rng(37).standard_normal(count)

    def payoff(shock):
        terminal = 100 * np.exp((-.02 - .2**2/2)*.75 + .2*math.sqrt(.75)*shock)
        return math.exp(.02*.75) * np.maximum(sign*(terminal - 100), 0)

    samples = (payoff(z) + payoff(-z))/2 if paired else payoff(z)
    se = samples.std(ddof=1)/math.sqrt(count)
    assert result.n_evaluations == budget
    assert result.n_independent == count
    assert result.price == pytest.approx(samples.mean())
    assert result.standard_error == pytest.approx(se)
    assert result.confidence_interval == pytest.approx(samples.mean() + np.array([-1, 1])*1.95996398454*se)
