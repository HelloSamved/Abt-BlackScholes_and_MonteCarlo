# European Option Pricing with Black–Scholes and Monte Carlo

How accurately can a finite simulation budget price a European option, and how much precision can antithetic sampling buy at the same cost in payoff evaluations? A call and a put with known analytical prices make it possible to measure error, test confidence interval coverage, and check sensitivity estimates directly. All inputs and prices in this study are synthetic.

## Start here

Open [the research notebook](notebooks/european_options.ipynb) for the mathematics and worked experiments. To follow the implementation, start with [analytical prices and Greeks](src/option_pricing/models.py), then read [the Monte Carlo estimator](src/option_pricing/simulation.py). The notebook and command-line runner share [the experiment definitions](src/option_pricing/experiments.py).

| Location | Contents |
|---|---|
| `src/option_pricing/` | Public pricing API, experiment functions, and plot builders |
| `notebooks/` | Executable research narrative with tables and figures |
| `tests/` | Benchmarks, boundaries, derivatives, inversion, and seeded simulation checks |
| `results/` | [Full numerical tables](results/study.json), [convergence plot](results/convergence.png), and [spot and volatility sensitivities](results/sensitivities.png) |
| `pyproject.toml` | Supported Python versions, dependencies, research extras, and test settings |

## Reproduce on Windows

The project requires Python 3.11 or later. From PowerShell in this folder, these commands use the project interpreter directly. The verified environment uses 64-bit Python 3.14.2.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m option_pricing.experiments --output-dir results
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=python3 notebooks/european_options.ipynb
```

If the environment already exists, start at the install command. The study command uses Matplotlib's Agg backend and writes two PNG files and a JSON summary. The final command starts a fresh kernel and saves its outputs in the notebook.

In VS Code, open the project folder with the Python and Jupyter extensions enabled. Open the notebook, choose **Select Kernel → Python Environments**, and select the interpreter ending in `.venv\Scripts\python.exe`. Use **Run All** to reproduce every table and figure. The editable install makes package imports work from the notebook directory.

## Experiment design

The verified run used NumPy 2.5.5, SciPy 1.18.1, and Matplotlib 3.11.2.

The benchmark has spot and strike 100, maturity one year, continuously compounded annual rate 5%, and annualized volatility 20%. A price is in currency units per share. Each terminal draw uses the exact lognormal law, so the error measured here comes from finite sampling.

| Experiment | Payoff evaluations per run | Independent runs per option and method |
|---|---:|---:|
| Plain price benchmark | 100,000 | 1 |
| Plain convergence | 128, 512, 2,048, 8,192, 32,768 | 256 per budget |
| Plain 95% interval coverage | 1,024 | 1,000 |
| Plain versus antithetic | 4,096 | 500 |

The root seed is **20261206**. NumPy's `SeedSequence` identifies each stream by section (benchmark 0, convergence 1, coverage 2, comparison 3), option (call 0, put 1), and budget or method index. Each replication receives a spawned child stream. Only one replication's payoff arrays are needed at a time.

## Findings

| Option | Black–Scholes | Plain Monte Carlo | Absolute error | Estimated SE | Approximate 95% interval |
|---|---:|---:|---:|---:|---:|
| Call | 10.45058 | 10.40254 | 0.04804 | 0.04639 | [10.31162, 10.49347] |
| Put | 5.57353 | 5.57141 | 0.00211 | 0.02734 | [5.51783, 5.62500] |

Analytical call minus put was 4.87706, matching spot minus discounted strike to within 9 × 10⁻¹⁶. Across the convergence budgets, call RMSE fell from 1.3726 to 0.0797 and put RMSE from 0.7770 to 0.0487. At the largest budget, the corresponding mean estimated SEs were 0.0813 and 0.0478. The scale of the improvement agrees with the inverse-square-root law.

The nominal 95% intervals covered the exact price in **947 of 1,000 call runs** (53 misses, 94.7%) and **962 of 1,000 put runs** (38 misses, 96.2%). The binomial SEs of those coverage rates were 0.71 and 0.60 percentage points, respectively.

| Option | Plain RMSE | Antithetic RMSE | Plain variance / antithetic variance |
|---|---:|---:|---:|
| Call | 0.2142 | 0.1684 | 1.62 |
| Put | 0.1388 | 0.1043 | 1.78 |

These ratios compare sample variances of the replicated **price estimates** at equal payoff counts. The measured gain was larger for the put in this experiment. Its size depends on the contract and sampling variability.

Across both interior input sets, all five Greeks agreed with centered finite differences to an absolute discrepancy below 3 × 10⁻⁸ in their respective units. The solver recovered the 31% volatility used to generate both synthetic quotes at a negative rate.

## Public API

```python
from option_pricing import black_scholes_price, black_scholes_greeks, implied_volatility, monte_carlo_price

args = dict(S0=100, K=100, T=1, r=0.05)
price = black_scholes_price(**args, sigma=0.20, option="put")
iv = implied_volatility(price, **args, option="put")
greeks = black_scholes_greeks(**args, sigma=0.20, option="put")
estimate = monte_carlo_price(**args, sigma=0.20, option="put",
                             n_evaluations=4096, antithetic=True, seed=7)
print(estimate.price, estimate.standard_error, estimate.confidence_interval)
```

Spot and strike must be positive. Maturity in years and annualized decimal volatility must be nonnegative. All inputs must be finite, and rates can be negative. Price functions return the exact expiry and zero-volatility limits. Plain Monte Carlo needs at least two payoff evaluations. Antithetic Monte Carlo needs an even number of at least four. A budget of 4,096 yields 2,048 independent pair averages.

Delta and gamma are the first and second derivatives with respect to spot. Theta measures the price change per year of calendar time elapsed. Vega and rho measure changes per unit of decimal volatility and rate, respectively. Divide by 100 for a one-percentage-point change. Greeks require positive maturity and volatility. Implied volatility is zero at the lower bound for positive maturity. The solver raises `ValueError` for an out-of-bounds quote, the infinite-volatility upper bound, or an expiry quote whose volatility is unidentifiable.

## Scope and limitations

The model assumes European exercise, a non-dividend-paying stock, constant volatility and interest rate, continuous trading, and frictionless hedging. Jumps, transaction costs, volatility smiles, and uncertainty in estimated model inputs fall outside the experiment. The confidence intervals measure sampling error conditional on the chosen inputs. Rare or highly skewed payoffs can lead to poor normal-interval coverage, including a zero estimated SE if every simulated payoff is zero.
