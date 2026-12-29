---
myst:
  html_meta:
    description: >-
      Which stochvolmodels layers may import each other, where optional data providers
      enter, and how to check a dependency before adding it.
---

# Package architecture and import rules

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-12-28](https://github.com/ArturSepp/StochVolModels/commit/140b72ef4b71b02b7341bb845a402d0ed4e260ae)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

A model can produce simulated paths without loading a pricer. A payoff can read those paths
without knowing which model produced them. These boundaries let the same payoff run against
several models and keep optional data providers out of a basic import. The model and payoff
protocols described here are provisional and live in their respective modules.

## Choosing a layer

Read each row from left to right. For example, `models` can read an option chain from
`data`. An import of a model from `data` would reverse that dependency. Every layer may
use the Python standard library and modules in its own layer. A dash means no additional
imports. The last row reserves a name for a future workflow package.

| Layer | Responsibility | Other layers it may import | External packages |
|---|---|---|---|
| `__init__` | Resolve public names on demand | — | — |
| `architecture` | Define the import policy | — | — |
| `local_path` | Resolve resource and output paths | — | — |
| `utils` | Share numerical helpers and conventions | — | `numpy`, `scipy`, `numba` |
| `data` | Represent option chains, paths and densities | `utils` | `numpy`, `pandas`, `numba`, `vanilla_option_pricers` |
| `estimation` | Estimate and forecast volatility from observations | — | `numpy`, `pandas`, `scipy` |
| `fitters` | Fit surfaces to quotes and check residuals | `data`, `utils` | `numpy`, `pandas`, `scipy`, `numba`, `vanilla_option_pricers` |
| `pde_solvers` | Solve partial differential equations on grids | `utils` | `numpy`, `scipy`, `numba` |
| `models` | Define dynamics, parameters and model coefficients | `data`, `utils`, `pde_solvers` | `numpy`, `scipy`, `numba` |
| `pricers` | Compute prices and implied volatilities | `models`, `pde_solvers`, `data`, `utils` | `numpy`, `scipy`, `numba`, `vanilla_option_pricers` |
| `products` | Specify payoff and settlement terms | `data` | `numpy` |
| `valuation` | Integrate payoffs and discount cash flows | `products`, `data`, `utils` | `numpy`, `numba` |
| `calibration` | Fit LogSV parameters and report solver diagnostics | `architecture`, `local_path`, `utils`, `data`, `estimation`, `fitters`, `pde_solvers`, `models`, `pricers`, `products`, `valuation` | `numpy`, `scipy`, `vanilla_option_pricers` |

## From a quote to a payoff

1. An `OptionChain` groups strikes, option types and quotes by expiry with the corresponding
   forward and discount factor. The [conventions guide](option_chains_and_conventions.md)
   defines time to maturity, price units and volatility quotations.
2. A `PathModel` returns `ModelPaths`. The asset array has axes for path, observation time
   and asset, in that order. One asset still occupies an axis of length one. The paths specify
   the sampling and target measures, numeraire, scheme and units of each additional state.
3. A `Payoff` declares the assets, expiry and units it needs and returns a value per path.
   Valuation applies the appropriate weights and discounting. For example, changing a barrier
   observation schedule changes a product. Changing how its cash flows are averaged belongs
   in valuation.

For a European option, a model may instead expose a log transform through `TransformModel`,
a terminal price through `TerminalDistributionModel` or implied volatilities through
`TerminalSmileModel`. A terminal smile alone cannot supply intermediate fixings for a barrier.
See [software design](software_design.md) for the concrete implementations.

## Exceptions and lazy imports

The root resolves exports lazily. Research adapters and the historical quote loader stay
outside its import path. The two OptionChainAnalytics adapters under `fitters.adapters` may
import the provider for type checking or inside a function. The `local_path` module loads
`yaml` on demand. Plotting dependencies in the utilities layer belong in `utils.plots`.

The following facade entry points can import a workflow inside the function body.
The LogSV pricer delegates calibration to `stochvolmodels.calibration.model.calibrate_logsv`
and returns the fitted parameters. The private objective constructor keeps existing
direct calls working. Neither path loads the optimizer workflow at module import time.

| Facade entry point | Permitted layer |
|---|---|
| `pricers.logsv_pricer.LogSVPricer.calibrate_model_params_to_chain` | `calibration` |
| `pricers.logsv_pricer._LogSvCalibrationObjective` | `calibration` |
| `pricers.model_pricer.ModelPricer.calibrate_model_params_to_chain` | `calibration` |
| `pricers.model_pricer.ModelPricer.model_mc_price_chain` | `valuation` |

Existing modules have some narrower exceptions to the table. For example, the density
container uses the grid definition from `pde_solvers.grids`. The policy in
`src/stochvolmodels/architecture.py` records each of these dependencies against its source
module. Moving that import to another data module requires a fresh review.

## Checking a change

Run the following from the repository root in the test environment.

```console
python -m pytest src/stochvolmodels/tests/test_import_directions.py src/stochvolmodels/tests/test_architecture_doc.py
python scripts/check_package_guides.py
```

The first command checks import statements, literal dynamic imports and the package's lazy
export tables. It reports the source module, line and target for a forbidden import. It also
flags unused exceptions and compares both tables on this page with the policy. Computed module
names outside the export tables require separate review. The second command checks the module
lists and dependency links in the package guides.
