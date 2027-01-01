# Valuation and hedging of cryptocurrency inverse options

Vladimir Lucic and Artur Sepp, [*Quantitative Finance* 24(7), 851–869 (2024)](https://doi.org/10.1080/14697688.2024.2364804) · [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4606748)

The [delta comparison](compare_net_delta.py) plots net deltas under the
forward and inverse quotation conventions. It uses generated grids and
parameters specified in the script. It covers Figures 1 and 2 of the paper.
The strategy backtests and the other exhibits are in
[VolTradingStrats](https://github.com/ArturSepp/VolTradingStrats/blob/main/papers/crypto_options_qf_2024/README.md).

From the StochVolModels repository root, use your external Python environment.

```console
python -m pip install -e ".[research]"
python -m papers.inverse_options_qf_2023.compare_net_delta
```

The default case writes the delta comparison to the package output directory.
Select `Locals.PNL_COMP` in the runner to plot the profit-and-loss comparison.
