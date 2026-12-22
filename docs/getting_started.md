---
myst:
  html_meta:
    description: >-
      Install stochvolmodels and price a first European option under the log-normal stochastic
      volatility model offline: one vanilla price and implied volatility, and a two-maturity chain.
---

# Installation and first result

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-16](https://github.com/ArturSepp/StochVolModels/commit/e9e01403a6ba36aad7708049028c64438a606234)*

Implemented in [stochvolmodels](https://github.com/ArturSepp/StochVolModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/StochVolModels/blob/main/CITATION.cff).

Use this path when you want a deterministic European-option result under a stochastic-volatility
model, entirely offline. It demonstrates the stable `LogSvParams`, `LogSVPricer`, and
`OptionChain` API. It does not calibrate parameters or run Monte Carlo.

## Reproducible released workflow

### Reproduce the JOSS submission

Use [stochvolmodels 2.20.0](https://pypi.org/project/stochvolmodels/2.20.0/) with Python 3.12
(minimum 3.11.5). In a clean environment and an empty directory outside the checkout,
install the core wheel and download its [matching script](https://github.com/ArturSepp/StochVolModels/blob/v2.20.0/examples/getting_started/quickstart.py):

```console
python -m pip install "stochvolmodels==2.20.0"
python -m pip check
python -I -c "from importlib.metadata import version; import stochvolmodels as p; print(p.__file__); assert p.__version__ == version('stochvolmodels') == '2.20.0'"
python -I -c "import urllib.request as r; r.urlretrieve('https://raw.githubusercontent.com/ArturSepp/StochVolModels/v2.20.0/examples/getting_started/quickstart.py', 'quickstart.py')"
python -I quickstart.py
```

Installation and saving the script need internet access; the calculation below runs offline.
Measure installation separately from execution, and allow any first Numba compilation to finish.
Expect a vanilla price of `0.197698` and implied volatility of `1.001478`.

For the **source checks**, open the [submitted revision](https://github.com/ArturSepp/StochVolModels/tree/155840066d90b526e3ba2ca2403f7145d7a1b759)
in a separate checkout outside synced folders. Its manuscript accompanies the
[v2.20.0 software](https://github.com/ArturSepp/StochVolModels/tree/v2.20.0).
From that checkout's root, use a fresh Python 3.12 environment with uv. Install the project
itself so that the distribution metadata and source agree.

```console
uv sync --locked --group test --python 3.12
uv run --no-sync python -c "from pathlib import Path; import stochvolmodels as p; assert p.__version__ == '2.20.0' and Path(p.__file__).is_relative_to(Path('src').resolve())"
uv run --no-sync python -c "from examples.docs.calibration import Locals, run_local; run_local(Locals.GRADIENT)"
uv run --no-sync python -c "from examples.docs.logsv_model import Locals, run_local; run_local(Locals.FIRST_SLICE)"
uv run --no-sync pytest -m paper_replication
```

The synthetic calibration checks that each fit more than halves the initial volatility
error. The five-strike example checks transform prices against simulated prices within
three Monte Carlo standard errors. Neither needs a data provider. The longer
[Bitcoin refit](app_bitcoin_options.md#study-design-and-data) uses a historical snapshot.
For help or to report a discrepancy, see the [contribution guide](https://github.com/ArturSepp/StochVolModels/blob/v2.20.0/CONTRIBUTING.md).

The quickstart alone prices one European call and a two-maturity, five-strike chain under fixed
LogSV parameters. Maturities are in years, forwards are normalised to one and volatility is
annualised. The script asserts four numerical results and prints prices, implied volatilities,
array shapes and elapsed time. It needs no historical quotes, credentials, calibration or
Monte Carlo. No research extra is required.

[Stable documentation](https://stochvolmodels.readthedocs.io/en/stable/) is the release channel;
[latest](https://stochvolmodels.readthedocs.io/en/latest/) follows main and may include unreleased changes. Check the build's
source version; a stable alias is not proof of the latest PyPI upload. Existing figures,
results and conventions below remain the canonical example's contract.

## Installation

Versions 2.18.8 and 2.20.0 require Python 3.11.5 or newer. Versions 2.6.0 through 2.18.7 required
Python 3.11 or newer. Python 3.12 is the development and primary CI interpreter.
Published version 2.5.0 retains its original Python 3.10 requirement.

Install the released core package:

```console
python -m pip install stochvolmodels
```

For a source checkout, create an environment and install the project in editable mode:

```console
uv sync --locked --group test
```

Optional research, plotting, numerical-fit, notebook, and documentation tools are separated from
the core runtime. For example, `uv sync --locked --extra docs` installs the documentation stack.
The installed release is `stochvolmodels.__version__`.

## Run the authoritative quickstart

From a checkout:

```console
python examples/getting_started/quickstart.py
```

The blocks below are excerpts of
[`examples/getting_started/quickstart.py`](../examples/getting_started/quickstart.py). The
documentation checker verifies that they match the script line for line, and CI runs the script on
Linux, Windows and macOS.

```python
import numpy as np
from scipy.special import ndtr

import stochvolmodels as svm
```

Define the model parameters and price one at-the-money call with a three-month maturity:

```python
params = svm.LogSvParams(
    sigma0=1.0,
    theta=1.0,
    kappa1=5.0,
    kappa2=5.0,
    beta=0.2,
    volvol=2.0,
)
pricer = svm.LogSVPricer()

vanilla_price, vanilla_ivol = pricer.price_vanilla(
    params=params,
    ttm=0.25,
    forward=1.0,
    strike=1.0,
    optiontype="C",
)
```

Then price a quote-free chain with two maturities and five strikes, and convert the prices to
implied volatilities:

```python
chain = svm.OptionChain.get_uniform_chain(
    ttms=np.array([0.25, 0.5]),
    ids=np.array(["3m", "6m"]),
    forwards=np.array([1.0, 1.0]),
    strikes=np.array([0.8, 0.9, 1.0, 1.1, 1.2]),
)
chain_prices, chain_ivols = pricer.compute_chain_prices_with_vols(
    option_chain=chain,
    params=params,
)
```

With `2.20.0`, the corrected-coefficient reference run produces vanilla
price `0.197698`, vanilla implied volatility `1.001478`, and six-month at-the-money
price/volatility `0.275623`/`0.997347`. The script asserts all four and independently
reconstructs prices from implied volatilities using the Black formula. This is a
price/volatility consistency check, not a bound on finite-expansion pricing error.

For comparison, `2.6.0` retains its earlier reference values: `0.197331`,
`0.999577`, `0.275202` and `0.995757`, respectively. Use its
[version-matched quickstart](https://github.com/ArturSepp/StochVolModels/blob/v2.6.0/examples/getting_started/quickstart.py)
when reproducing that release. Each version's tagged script asserts its own results.
Elapsed time is machine-dependent; the
first process pays Numba compilation cost, so later calls are usually faster.

Change `sigma0` and `theta` first to move the current and long-run volatility levels. Then change
`beta` for return/volatility dependence and `volvol` for volatility-of-volatility. The symbols,
units and conventions are defined on the [conventions page](option_chains_and_conventions.md).
See the [LogSV guide](logsv_model.md) before changing drift constraints, and the [calibration
guide](calibration.md) before fitting market data.

## Failure modes and non-goals

- A `ValueError` normally indicates inconsistent maturities, forwards, strikes, quote arrays, or
  unsupported option codes.
- A slow first call is expected JIT compilation, not network activity.
- This quickstart does not validate a trading convention, calibrate to live quotes, or provide an
  American/general path-dependent pricing workflow.

## Optional Colab trial

Use the
[LogSV quickstart notebook](https://colab.research.google.com/github/ArturSepp/StochVolModels/blob/main/examples/getting_started/quickstart_colab.ipynb)
for a one-click hosted trial. The output-free notebook installs the latest PyPI wheel, reads its
version, downloads `quickstart.py` from the matching release tag, displays that source, and runs it.
This keeps the notebook on the same tested `LogSvParams` and `LogSVPricer` implementation as the
offline example rather than maintaining a second pricing workflow.

For the submission, open the [tagged notebook](https://github.com/ArturSepp/StochVolModels/blob/v2.20.0/examples/getting_started/quickstart_colab.ipynb)
in a fresh runtime and replace the first install command with
`%pip install --quiet stochvolmodels==2.20.0`. Check the reported version before running
the downloaded script. The notebook tag alone does not pin the package.

Colab needs network access for installation and the version-matched source download; the LogSV
pricing calculation itself performs no network or credentialed operation.

## See also

- [Option chains, notation and conventions](option_chains_and_conventions.md)
- [Examples and recipes](examples.md)
