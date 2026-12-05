"""Analytical Black–Scholes prices, Greeks, and implied volatility."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

OptionType = Literal["call", "put"]


def _validate(S0: float, K: float, T: float, r: float, option: OptionType) -> None:
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    for name, value in (("S0", S0), ("K", K), ("T", T), ("r", r)):
        _require_finite(name, value)
    if S0 <= 0 or K <= 0:
        raise ValueError("S0 and K must be strictly positive")
    if T < 0:
        raise ValueError("T must be nonnegative")


def _require_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")


def _validate_sigma(sigma: float) -> None:
    _require_finite("sigma", sigma)
    if sigma < 0:
        raise ValueError("sigma must be nonnegative")


def _exp_or_inf(x: float) -> float:
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _discounted_strike(K: float, rT: float) -> float:
    discount = _exp_or_inf(-rT)
    if discount == 0.0 or not math.isfinite(discount):
        return _exp_or_inf(math.log(K) - rT)
    return float(K) * discount


def _bounds(S0: float, strike_pv: float, option: OptionType) -> tuple[float, float]:
    if option == "call":
        return max(0.0, S0 - strike_pv), S0
    return max(0.0, strike_pv - S0), strike_pv


def _log_moneyness(S0: float, K: float, rT: float) -> float:
    if K / 2 <= S0 <= K * 2:
        return math.log1p((S0 - K) / K) + rT
    return math.log(S0) - math.log(K) + rT


def _positive_difference(log_a: float, log_b: float) -> float:
    """Compute exp(log_a) - exp(log_b) when a >= b, with roundoff protection."""
    if not log_a > log_b:
        return 0.0
    return _exp_or_inf(log_a + math.log(-math.expm1(log_b - log_a)))


def _price_at_width(S0: float, K: float, rT: float, width: float, option: OptionType) -> float:
    """Evaluate the closed form with width = sigma * sqrt(T) and rT = r * T.

    Writing B = K exp(-rT) and Phi for the standard normal CDF, a call
    costs S0 Phi(d1) - B Phi(d2) and a put costs B Phi(-d2) - S0 Phi(-d1).
    log_ndtr(x) gives log(Phi(x)) for the tail calculations below.
    """
    strike_pv = _discounted_strike(K, rT)
    lower, upper = _bounds(S0, strike_pv, option)
    if width == 0:
        return lower
    if math.isinf(width):
        return upper
    m = _log_moneyness(S0, K, rT)
    if math.isinf(m):
        return lower
    if m == 0:
        return S0 * math.erf(width / math.sqrt(8))
    d1, d2 = m / width + width / 2, m / width - width / 2
    # The out-of-the-money option is the time value above the discounted lower bound.
    log_s, log_k = math.log(S0), math.log(K) - rT
    if d1 > 8 and d2 < -8 and math.isfinite(upper):
        # Both options have the same shortfall from their upper price bound.
        shortfall = _exp_or_inf(log_s + log_ndtr(-d1)) + _exp_or_inf(log_k + log_ndtr(d2))
        return upper - shortfall
    if m <= 0:
        time_value = _positive_difference(log_s + log_ndtr(d1), log_k + log_ndtr(d2))
    else:
        time_value = _positive_difference(log_k + log_ndtr(-d2), log_s + log_ndtr(-d1))
    return min(upper, lower + time_value)


def black_scholes_price(
    S0: float, K: float, T: float, r: float, sigma: float, option: OptionType = "call"
) -> float:
    """Price a European call or put in the currency of S0 and K.

    S0 is the positive spot price and K the positive strike. T is the
    remaining time in years. r is the continuously compounded annual rate
    and sigma is annualized volatility, both decimals (e.g. 0.05 and 0.20).
    Finite negative rates are allowed. T and sigma must be nonnegative.
    At expiry return the payoff. At zero volatility return the discounted
    deterministic payoff.
    """
    _validate(S0, K, T, r, option)
    _validate_sigma(sigma)
    if T == 0:
        return _bounds(S0, K, option)[0]
    return _price_at_width(S0, K, float(r) * T, float(sigma) * math.sqrt(T), option)


@dataclass(frozen=True)
class Greeks:
    """Sensitivities of the option price in currency units.

    Delta is per unit of spot, gamma per squared unit of spot, and theta
    per year of calendar time elapsed. Vega and rho are per unit change
    in decimal volatility and rate. Divide by 100 for a percentage point.
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def black_scholes_greeks(
    S0: float, K: float, T: float, r: float, sigma: float, option: OptionType = "call"
) -> Greeks:
    """Return analytical Greeks for T > 0 and sigma > 0 (price inputs as above).

    Raises ValueError at expiry or zero volatility. This API defines Greeks
    on the interior and does not select one-sided derivatives at the boundary.
    Theta is -dV/dT with all other inputs held fixed.
    """
    _validate(S0, K, T, r, option)
    _validate_sigma(sigma)
    if T == 0 or sigma == 0:
        raise ValueError("Greeks require positive T and sigma")
    root_t = math.sqrt(T)
    width = float(sigma) * root_t
    if width == 0:
        raise ValueError("total volatility is too small to evaluate Greeks")
    rT = float(r) * T
    m = _log_moneyness(S0, K, rT)
    d1, d2 = m / width + width / 2, m / width - width / 2
    density = math.exp(-0.5 * float(d1) * d1) / math.sqrt(2 * math.pi)
    sign = 1 if option == "call" else -1
    strike_prob = _exp_or_inf(math.log(K) - rT + log_ndtr(sign * d2))
    return Greeks(
        delta=sign * float(ndtr(sign * d1)),
        gamma=(density / width) / S0,
        vega=S0 * density * root_t,
        theta=-0.5 * S0 * density * (sigma / root_t) - sign * r * strike_prob,
        rho=sign * T * strike_prob,
    )


def implied_volatility(
    price: float, S0: float, K: float, T: float, r: float, option: OptionType = "call"
) -> float:
    """Recover annualized decimal volatility with a bracketed Brent solve.

    For T > 0 the lower no-arbitrage bound maps to zero. The upper bound
    is approached only at infinite volatility. Prices outside the bounds,
    prices on the upper bound, and expiry (volatility unidentifiable) raise
    ValueError. Deep tail prices rounded to a bound follow the same policy.
    """
    _validate(S0, K, T, r, option)
    _require_finite("price", price)
    rT = float(r) * T
    lower, upper = _bounds(S0, _discounted_strike(K, rT), option)
    if T == 0:
        if price != lower:
            raise ValueError("at expiry the price must equal the payoff")
        raise ValueError("implied volatility is unidentifiable at expiry")
    if not lower <= price <= upper:
        raise ValueError(f"price is outside the no-arbitrage bounds [{lower}, {upper}]")
    if price == upper:
        raise ValueError("no finite implied volatility at the upper price bound")
    if price == lower:
        return 0.0

    def residual(width: float) -> float:
        return _price_at_width(S0, K, rT, width, option) - price

    high = 1.0
    while residual(high) < 0:
        high *= 2
    width = brentq(residual, 0.0, high, xtol=1e-14, rtol=1e-12, maxiter=250)
    return width / math.sqrt(T)
