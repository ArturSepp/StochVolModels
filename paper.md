---
title: 'stochvolmodels: valuation, calibration and simulation of stochastic volatility models in Python'
tags:
  - Python
  - stochastic volatility
  - option pricing
  - model calibration
  - Monte Carlo simulation
  - finite differences
  - quantitative finance
authors:
  - name: Artur Sepp
    orcid: 0000-0002-7038-1748
    affiliation: 1
affiliations:
  - name: LGT Bank (Schweiz) AG, Zürich, Switzerland
    index: 1
date: 24 November 2026
bibliography: paper.bib
---

# Summary

Option prices are quoted as implied volatilities, which are inferred with the Black-Scholes
formula and vary with strike and maturity. The derivatives industry calibrates dynamic volatility
models to these volatilities and then values and hedges over-the-counter contracts, such as
structured products. Research in industry and academia has produced many such models: local,
stochastic, jump-diffusion and rough volatility, and their combinations. Each model requires the
same three routines: the valuation of vanilla options, the calibration to quoted options, and the
Monte Carlo simulation of the calibrated dynamics. The `stochvolmodels` package implements these
routines behind common interfaces, so that a user compares models on the same quotes.

The stable core covers the Karasinski-Sepp log-normal stochastic volatility model
[@karasinski2012beta] with quadratic drift [@sepp2023logsv] and the Heston model [@heston1993]
as a benchmark. The package is the reference implementation of the log-normal model, including
its application to interest rates [@sepp2023rates] in the factor Heath-Jarrow-Morton framework
[@sepp2025factorhjm]. Provisional modules add finite-difference solvers, a local volatility
model and a local stochastic volatility model built on the log-normal model. Research modules
hold the interest-rate application and the rough volatility extension [@sepp2026rough]. Another
pricer covers the Hawkes jump-diffusion of @liu2025jumps. The package values vanilla options and
user-supplied payoffs on simulated paths.

`stochvolmodels` depends on `vanilla-option-pricers`, NumPy [@numpy], SciPy [@scipy], pandas
[@pandas], Matplotlib [@matplotlib], seaborn [@seaborn] and Numba [@numba], runs on Python 3.11.5
to 3.14 and is released under the MIT licence. This paper describes release 2.20.0
[@sepp2026stochvolmodels].

The optional companion package `option-chain-analytics` [@oca] supplies point-in-time option
chains from CBOE, Deribit, ThetaData and Bloomberg data, and an adapter converts them to the
`OptionChain` container for calibration.

# Statement of need

A dynamic model of volatility, such as a stochastic volatility, jump-diffusion or local
volatility model, becomes usable only after its calibration to European vanilla options. The
calibration fits either a few model parameters or a local volatility function that reproduces
the supplied option data. The calibration values vanilla options under the model many times, so
the valuation must be fast and accurate. The established methods are Fourier transforms, by the
method of @carrmadan1999 or by the Lipton-Lewis formula [@lewis2000; @lipton2001; @lipton2002],
and finite-difference solutions of the pricing equation [@inthout2010]. Contracts with
path-dependent payoffs are then valued by Monte Carlo simulation of the calibrated model.

In research code these routines are often written separately for each model, each with its own
conventions for forwards, discount factors, pricing measures and volatility quotes. A transform
integration can run without error on a wrong convention or grid, so an analytic price needs a
check through a different numerical route under the same conventions.

`stochvolmodels` provides interfaces for (i) model dynamics and parameters, (ii) the valuation
of vanilla options by a numerical method, (iii) the calibration to market option data with
diagnostics, and (iv) simulation. The four interfaces share one representation of market quotes,
so a model implemented once is valued, calibrated, simulated and compared across methods on the
same option chain.

The target users are researchers who develop or compare volatility models, quantitative analysts
who prototype a model before a production implementation, and instructors who teach transform,
finite-difference and Monte Carlo methods. The log-normal model adds a specific need: its
dynamics are not affine, so its moment generating function has no closed form and is computed by
the affine expansion of @sepp2023logsv.

# State of the field

| Package | Volatility models | Valuation routes | Calibration |
|:--------|:--------------|:--------------|:------------|
| QuantLib [@quantlib] | Heston, Bates, local and stochastic local volatility | analytic, finite-difference and Monte Carlo engines; C++ with Python bindings | Heston-type models; stochastic local volatility leverage function |
| FinancePy [@financepy] | Heston, SABR; multi-asset product library | product valuation with NumPy and Numba | parametric volatility curves (SABR, SVI, SSVI) by expiry |
| PyFENG [@pyfeng] | Heston, SABR, OUSV, GARCH, rough Heston, 3/2 | analytic, FFT and Monte Carlo, by model | SABR to three quotes |
| fypy [@fypy] | Heston, Bates, Lévy models, SABR | Fourier methods | Lévy, Heston and SABR models |
| quantflow [@quantflow] | Heston, Heston with jumps, BNS | characteristic-function inversion | Heston to a volatility surface |
| tf-quant-finance [@tfqf] | Heston, local volatility, SABR | finite differences and path sampling on TensorFlow; archived | Heston, SABR, local volatility |

Table: Related open-source packages by their documentation and source code, consulted on 21-22
November 2026.
\label{tab:field}

QuantLib is the better choice for breadth of instruments, term structures and pricing engines,
PyFENG for breadth of model families, and fypy for exotic payoffs. Most of these packages also
calibrate to option quotes (\autoref{tab:field}).

To our knowledge, none of these packages implements the log-normal stochastic volatility model
with quadratic drift. Its calibration requires constraints that keep the price process a
martingale, and its application to cryptocurrency options requires the valuation under the
inverse measure [@lucic2024inverse]. The contribution of `stochvolmodels` is this model under one
option-chain contract, with transform, Monte Carlo and provisional finite-difference prices
computed for the same quotes and compared.

We built a separate package instead of contributing the model to one of these libraries. An
implementation in QuantLib would be a C++ process with its engines, separate from the Python
calibration workflow and the replication code of our papers, which call the package directly.
PyFENG gives each model and numerical method its own class and prices from strike and expiry
arrays, whereas our research calibrates and simulates each model on one option chain. The
trade-off is that `stochvolmodels` has no instrument, curve or calendar layer.

# Software design

The design separates models, pricers, payoffs and fitters from the data containers for quotes
and simulated paths. A model is a parameter dataclass derived from `ModelParams` together with
the kernels of its stochastic law: a moment generating function where one exists, the
coefficients of the pricing equation, and a simulator. A pricer derives from `ModelPricer` and
adapts a model to an option chain through one abstract method, `price_chain`. Monte Carlo
pricing and calibration are optional methods of the pricer, and single-option pricing, implied
volatilities, their plots against market quotes and Monte Carlo confidence bounds are inherited.
A payoff is a callable on simulated paths that returns one value per path. Fitters hold the
calibration that needs densities, conditional moments or a solver, such as the inversion of
@dupire1994 and the calibration of the leverage function.

A new model requires a parameter dataclass, its kernels and a pricer implementing
`price_chain`. We price a chain and not a single option, because the strikes of an expiry share
one transform grid and one forward density solve can cover several expiries. Each model supports
only the capabilities its mathematics permits: paths, a transform or a terminal distribution.
Unsupported combinations raise `NotImplementedError`. Each stable model carries two valuation
methods, at the cost of more code, to check prices independently on the same quotes.

For the log-normal and Heston models, moment generating functions feed the transform pricers
through the Lipton-Lewis formula, and the simulators return terminal log-prices, volatilities
and quadratic variances. The finite-difference solvers are independent of the model: a
one-dimensional theta scheme and two-dimensional ADI schemes take grids, coefficients and
boundary conditions and run backward for values or forward for densities. The forward pricers
report the total and the negative mass of the density at each expiry and do not repair it.
Numerical kernels are compiled with Numba and not written as C extensions, so the installation
needs no build toolchain, at the cost of a compilation delay at the first call.

The stable root namespace has 35 explicit exports, which cover option chains, the log-normal and
Heston models, terminal-distribution pricers, calibration controls and vanilla analytics
delegated to `vanilla-option-pricers`. Provisional and research modules are imported by their
module paths, and their contracts are not yet fixed.

Tests check limiting cases and closed-form identities, compare transform prices with Monte Carlo
and finite-difference prices, and require a failed calibration to raise `CalibrationError`.
In the [three-month log-normal example](https://github.com/ArturSepp/StochVolModels/blob/v2.20.0/examples/docs/logsv_model.py#L188),
transform and simulated prices at five strikes differ by at most 1.14 Monte Carlo standard
errors (50,000 paths).
Continuous integration tests the source on Linux, Windows and macOS and the installed wheel
on Linux. For 2.20.0, the Linux fast tests covered 88.4% of the stable code and 77.9% of
the whole package.

# Research impact statement

@mueller2024hedging used `stochvolmodels` to price 19 vanilla options at each Heston simulation
step in a deep hedging study of a cliquet option. @brongers2026
followed the reference implementation's Fourier pricing method when extending the factor
Heath-Jarrow-Morton model to correct swap-rate loadings.
The SWE-Quant benchmark drew 14 coding tasks from this repository, including local variance
discretisation [@li2026swequant].

The quadratic-drift paper identifies this repository as its pricing and calibration
implementation [@sepp2023logsv]. Published applications include factor Heath-Jarrow-Morton
dynamics [@sepp2025factorhjm], cryptocurrency inverse options [@lucic2024inverse],
impermanent loss hedging [@lipton2025il] and barrier options [@lipton2022barrier].
The Hawkes pricer values options in @liu2025jumps, accepted by the
*SIAM Journal on Financial Mathematics*. The package supports a study of robust volatility models [@sepp2023robust]
submitted to the *Frontiers of Mathematical Finance* and a manuscript on the rough log-normal
model [@sepp2026rough] submitted to *Quantitative Finance*.

Development has been public since August 2022, with commits in 28 calendar months through
release 2.20.0. About three quarters came after June 2026 as we expanded testing, continuous
integration and provisional modules. One merged external contribution reproduced and fixed a
NumPy incompatibility. The offline quickstart and synthetic calibration example use generated inputs.

# AI usage disclosure

From July to November 2026, Anthropic's Claude (Opus 5 and 5.5, Fable 5, 5.1 and 5.2) and OpenAI
Codex (Sol 5.6, 6.0 and 6.2) assisted with software development, refactoring, tests,
documentation and paper preparation. This included implementing the finite-difference solvers
and local stochastic volatility calibration from the author's C++ code and specifications.
No model in the package originated from a generative-AI system. In December 2026, OpenAI
Codex (GPT-6.3 Astra) and Claude (Fable 5.2) assisted with the literature search, reference
checks and manuscript revision.

The author made the methodological and architectural decisions, reviewed and validated
the assisted outputs, and remains responsible for the work. An assisted numerical change
is accepted against a reference computed by a different method, and all changes pass the
same test suite and continuous integration.

# Acknowledgements

We thank Parviz Rakhmonov, co-author of the model papers, for his contributions to the software,
and Vladimir Lucic and Alexander Lipton for their research contributions to our co-authored
papers. We thank Rukhsora Rakhmonova, Florian Bourgey, Pavel (`quant1729`) and Michael Sharp for
their contributions to the repository. This work received no specific funding.

# References
