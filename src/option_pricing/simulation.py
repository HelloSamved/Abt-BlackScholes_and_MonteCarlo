"""Risk-neutral Monte Carlo using exact terminal sampling."""

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from .models import OptionType, _discounted_strike, _validate, _validate_sigma, black_scholes_price

_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class MonteCarloResult:
    """Point estimate, sampling SE, normal 95% interval, and simulation sizes."""

    price: float
    standard_error: float
    confidence_interval: tuple[float, float]
    n_evaluations: int
    n_independent: int


def monte_carlo_price(
    S0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option: OptionType = "call",
    *,
    n_evaluations: int,
    seed: int | np.random.SeedSequence | np.random.Generator | None = None,
    antithetic: bool = False,
) -> MonteCarloResult:
    """Estimate a European option price (contract inputs match black_scholes_price).

    n_evaluations counts total payoffs. Use at least two for plain sampling
    and an even number of at least four for antithetics. Each antithetic
    pair contributes one independent observation to the standard error.
    For deterministic inputs, return the exact limit and zero sampling error
    without drawing shocks. Report the requested budget and design sizes.

    An integer or SeedSequence recreates a stream. A Generator advances the
    supplied stream. With seed=None NumPy chooses the seed. The approximate
    normal interval quantifies simulation error conditional on model inputs.
    It can have poor coverage for rare or highly skewed payoffs.
    """
    _validate(S0, K, T, r, option)
    _validate_sigma(sigma)
    if isinstance(n_evaluations, bool) or not isinstance(n_evaluations, Integral):
        raise ValueError("n_evaluations must be an integer")
    n_evaluations = int(n_evaluations)
    if antithetic and (n_evaluations < 4 or n_evaluations % 2):
        raise ValueError("antithetic sampling requires an even budget of at least 4")
    if n_evaluations < 2:
        raise ValueError("plain sampling requires at least 2 payoff evaluations")
    n_independent = n_evaluations // 2 if antithetic else n_evaluations
    rng = np.random.default_rng(seed)

    if T == 0 or sigma == 0:
        price = black_scholes_price(S0, K, T, r, sigma, option)
        return MonteCarloResult(price, 0.0, (price, price), n_evaluations, n_independent)

    width = float(sigma) * math.sqrt(T)
    strike_pv = _discounted_strike(K, float(r) * T)
    sign = 1 if option == "call" else -1

    def discounted_payoffs(z: np.ndarray) -> np.ndarray:
        # Apply the discount inside the payoff. In the exact terminal stock
        # formula the r*T term then cancels against log(exp(-r*T)).
        discounted_stock = S0 * np.exp(width * (z - 0.5 * width))
        return np.maximum(sign * (discounted_stock - strike_pv), 0.0)

    z = rng.standard_normal(n_independent)
    observations = discounted_payoffs(z)
    if antithetic:
        observations = 0.5 * observations + 0.5 * discounted_payoffs(-z)
    price = float(observations.mean())
    standard_error = float(observations.std(ddof=1) / math.sqrt(n_independent))
    half_width = _Z_95 * standard_error
    return MonteCarloResult(
        price, standard_error, (price - half_width, price + half_width), n_evaluations, n_independent
    )
