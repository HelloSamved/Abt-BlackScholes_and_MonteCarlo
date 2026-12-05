import math

import pytest

from option_pricing import black_scholes_greeks, black_scholes_price, implied_volatility, monte_carlo_price
from option_pricing.experiments import BASE, finite_differences


@pytest.mark.parametrize("option, expected", [("call", 10.450583572185565), ("put", 5.573526022256971)])
def test_known_prices(option, expected):
    assert black_scholes_price(**BASE, option=option) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("r", [-0.04, 0, 0.07])
@pytest.mark.parametrize("spot", [75, 100, 130])
def test_parity(spot, r):
    params = BASE | dict(S0=spot, r=r)
    difference = black_scholes_price(**params) - black_scholes_price(**params, option="put")
    assert difference == pytest.approx(spot-100*math.exp(-r), abs=1e-12)


@pytest.mark.parametrize("option,sign", [("call", 1), ("put", -1)])
@pytest.mark.parametrize("spot", [80, 120])
@pytest.mark.parametrize("T,sigma", [(0, .2), (1, 0), (0, 0)])
def test_exact_limits(option, sign, spot, T, sigma):
    params = BASE | dict(S0=spot, T=T, sigma=sigma, r=-0.02, option=option)
    expected = max(sign*(spot-100*math.exp(0.02*T)), 0)
    assert black_scholes_price(**params) == pytest.approx(expected)
    mc = monte_carlo_price(**params, n_evaluations=4, seed=5)
    assert mc.confidence_interval == pytest.approx((expected, expected))
    assert mc.price == pytest.approx(expected)
    assert mc.standard_error == 0
    with pytest.raises(ValueError, match="positive"):
        black_scholes_greeks(**params)


@pytest.mark.parametrize("field,value", [
    ("S0", 0), ("K", -1), ("T", -1), ("sigma", -0.2), ("r", float("inf")),
    ("S0", float("nan")), ("K", float("inf")), ("sigma", float("nan")),
    ("T", float("inf")), ("option", "straddle"),
])
def test_invalid_inputs(field, value):
    params = BASE | {field: value}
    for fn, extra in ((black_scholes_price, {}), (black_scholes_greeks, {}),
                      (monte_carlo_price, {"n_evaluations": 16})):
        with pytest.raises(ValueError):
            fn(**params, **extra)
    if field != "sigma":
        with pytest.raises(ValueError):
            implied_volatility(10, **{k: v for k, v in params.items() if k != "sigma"})


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("params", [BASE, BASE | dict(S0=115, T=.3, r=-.02), BASE | dict(sigma=2.5)])
def test_interior_greeks_and_iv(params, option):
    analytic = black_scholes_greeks(**params, option=option)
    for name, estimate in finite_differences(params, option).items():
        assert getattr(analytic, name) == pytest.approx(estimate, rel=4e-6, abs=2e-7)
    price = black_scholes_price(**params, option=option)
    iv = implied_volatility(price, **{k: v for k, v in params.items() if k != "sigma"}, option=option)
    assert iv == pytest.approx(params["sigma"], abs=1e-11)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("rate", [-.03, .05])
def test_iv_boundaries(option, rate):
    args = dict(S0=100, K=100, T=1, r=rate, option=option)
    lower = black_scholes_price(**args, sigma=0)
    upper = 100 if option == "call" else 100*math.exp(-rate)
    assert implied_volatility(lower, **args) == 0
    for price in (lower-0.01, upper+0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            implied_volatility(price, **args)
    with pytest.raises(ValueError, match="no finite"):
        implied_volatility(upper, **args)
    for price, message in ((0, "unidentifiable"), (1, "payoff")):
        with pytest.raises(ValueError, match=message):
            implied_volatility(price, **(args | {"T": 0}))
