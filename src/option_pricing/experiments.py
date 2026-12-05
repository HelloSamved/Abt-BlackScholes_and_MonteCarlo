"""Run the reproducible study with python -m option_pricing.experiments."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from .models import black_scholes_greeks, black_scholes_price, implied_volatility
from .simulation import monte_carlo_price

BASE = dict(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.20)
OPTIONS = ("call", "put")
SEED = 20261206
BUDGETS = (128, 512, 2048, 8192, 32768)


def _runs(option, budget, repetitions, stream, antithetic=False):
    """Keep only scalar summaries from each independent replication."""
    seeds = stream.spawn(repetitions)
    return [
        monte_carlo_price(**BASE, option=option, n_evaluations=budget,
                          seed=seed, antithetic=antithetic)
        for seed in seeds
    ]


def _accuracy(runs, exact):
    prices = np.array([run.price for run in runs])
    return dict(rmse=float(np.sqrt(np.mean((prices - exact) ** 2))),
                mean_se=float(np.mean([run.standard_error for run in runs])),
                variance=float(prices.var(ddof=1)))


def finite_differences(params, option):
    """Centered derivative estimates. Steps scale with spot for delta/gamma."""
    def shifted(field, change):
        return black_scholes_price(**(params | {field: params[field] + change}), option=option)

    price = black_scholes_price(**params, option=option)
    h = params["S0"] * 1e-4
    up, down = shifted("S0", h), shifted("S0", -h)
    result = dict(delta=(up - down) / (2 * h), gamma=(up - 2 * price + down) / h**2)
    for name, field, step, sign in (
        ("vega", "sigma", params["sigma"] * 1e-4, 1),
        ("theta", "T", params["T"] * 1e-4, -1),
        ("rho", "r", 1e-5, 1),
    ):
        result[name] = sign * (shifted(field, step) - shifted(field, -step)) / (2 * step)
    return result


def run_study():
    """Return JSON-ready tables. Stream keys fix each design cell independently."""
    benchmark, convergence, coverage, comparison = [], [], [], []
    sensitivities, greeks, recovery = [], [], []
    second = BASE | dict(K=110.0, r=-0.015, T=0.75, sigma=0.31)
    for index, option in enumerate(OPTIONS):
        def stream(section, cell=0):
            return np.random.SeedSequence(SEED, spawn_key=(section, index, cell))

        exact = black_scholes_price(**BASE, option=option)
        run = monte_carlo_price(**BASE, option=option, n_evaluations=100_000, seed=stream(0))
        benchmark.append(dict(option=option, analytical=exact, **asdict(run),
                              absolute_error=abs(run.price - exact)))
        for cell, budget in enumerate(BUDGETS):
            runs = _runs(option, budget, 256, stream(1, cell))
            convergence.append(dict(option=option, budget=budget, repetitions=len(runs),
                                    **_accuracy(runs, exact)))

        runs = _runs(option, 1024, 1000, stream(2))
        hits = sum(low <= exact <= high for low, high in (x.confidence_interval for x in runs))
        p = hits / len(runs)
        coverage.append(dict(option=option, budget=1024, repetitions=len(runs), successes=hits,
                             misses=len(runs)-hits, coverage=p, coverage_se=math.sqrt(p*(1-p)/len(runs))))

        plain = _accuracy(_runs(option, 4096, 500, stream(3)), exact)
        paired = _accuracy(_runs(option, 4096, 500, stream(3, 1), antithetic=True), exact)
        comparison.append(dict(option=option, budget=4096, repetitions=500, plain=plain,
                               antithetic=paired, variance_ratio=plain["variance"]/paired["variance"]))

        for field, values in (("S0", np.linspace(60, 140, 81)), ("sigma", np.linspace(0, 0.6, 61))):
            prices = [black_scholes_price(**(BASE | {field: v}), option=option) for v in values]
            sensitivities.append(dict(option=option, field=field, inputs=values.tolist(), prices=prices))
        for params in (BASE, second):
            greeks.append(dict(option=option, inputs=params,
                               analytical=asdict(black_scholes_greeks(**params, option=option)),
                               numerical=finite_differences(params, option)))
        synthetic = black_scholes_price(**second, option=option)
        known = {key: val for key, val in second.items() if key != "sigma"}
        recovery.append(dict(option=option, inputs=known, price=synthetic, target=second["sigma"],
                             recovered=implied_volatility(synthetic, **known, option=option)))

    parity = benchmark[0]["analytical"] - benchmark[1]["analytical"]
    expected = BASE["S0"] - BASE["K"] * math.exp(-BASE["r"] * BASE["T"])
    if not math.isclose(parity, expected, abs_tol=1e-12, rel_tol=0):
        raise ArithmeticError("Analytical put-call parity check failed")
    return dict(inputs=BASE, root_seed=SEED, benchmark=benchmark,
                parity=dict(call_minus_put=parity, spot_minus_discounted_strike=expected,
                            residual=parity-expected), convergence=convergence, coverage=coverage,
                comparison=comparison, sensitivities=sensitivities, greeks=greeks, recovery=recovery)


COLORS = {"call": "#176875", "put": "#a34427"}


def plot_convergence(study):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.3), layout="constrained")
    for option in OPTIONS:
        rows = [row for row in study["convergence"] if row["option"] == option]
        ax.loglog([r["budget"] for r in rows], [r["rmse"] for r in rows], marker="o",
                  color=COLORS[option], label=option.capitalize())
    budgets = np.asarray(BUDGETS)
    ax.loglog(budgets, 22 / np.sqrt(budgets), "--", color="#5d6171",
              label=r"$N^{-1/2}$ reference")
    ax.set(title="Pricing error across 256 independent replications",
           xlabel="Payoff evaluations per replication (N)", ylabel="RMSE (currency units)")
    ax.grid(alpha=0.2)
    ax.legend()
    return fig


def plot_sensitivities(study):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, field, label in zip(axes, ("S0", "sigma"), ("Spot (currency units)", "Annual volatility")):
        for row in study["sensitivities"]:
            if row["field"] == field:
                option = row["option"]
                ax.plot(row["inputs"], row["prices"], color=COLORS[option], label=option.capitalize())
        ax.axvline(BASE[field], lw=1, ls=":", color="0.4", label="Benchmark input")
        ax.set_xlabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Option price (currency units)")
    axes[1].legend(loc="upper left")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("Changing one input at a time")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    out = parser.parse_args().output_dir
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    study = run_study()
    out.mkdir(parents=True, exist_ok=True)
    for name, plot in (("convergence", plot_convergence), ("sensitivities", plot_sensitivities)):
        fig = plot(study)
        fig.savefig(out / f"{name}.png", dpi=150)
        plt.close(fig)
    (out / "study.json").write_text(json.dumps(study, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote study.json, convergence.png and sensitivities.png to {out.resolve()}")


if __name__ == "__main__":
    main()
