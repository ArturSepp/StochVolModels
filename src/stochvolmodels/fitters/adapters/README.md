# stochvolmodels.fitters.adapters

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Convert native quotes or optional OptionChainAnalytics observations into aligned calibration and diagnostic inputs. diagnostic_chain_from_oca returns the selected chain and a separate report of quote IDs, scales and source quality.

[Parent package guide](../README.md).

## Preserve quote identity and units

`option_chain_from_oca` takes a single reconstructed OptionChainAnalytics snapshot.
Supply the observation time upstream. Use `diagnostic_chain_from_oca` when you
also need the quote IDs, price scales and selection report. The optional provider
is only needed for this conversion.

For an independent input check, use `normalized_vanilla_price_bounds` and
`diagnose_native_quotes`. Verify one call and one put against their original
premiums after scaling. A new adapter should preserve the original quote ID through
selection so that the [fit diagnostics](../diagnostics.py) can identify each residual.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Convert native quotes or optional OptionChainAnalytics observations into aligned calibration and diagnostic inputs. | [`fitters.adapters.native_quotes`](native_quotes.py), [`fitters.adapters.oca`](oca.py) | [surface_diagnostics.py](../../../../examples/docs/surface_diagnostics.py) | — |
| [`native_quotes.py`](native_quotes.py) | Native quote scales and conditional additive-price admissibility diagnostics. | [`fitters.diagnostics`](../diagnostics.py) | [test_native_quote_diagnostics.py](../../tests/test_native_quote_diagnostics.py) | — |
| [`oca.py`](oca.py) | Convert point-in-time OptionChainAnalytics objects into SVM calibration inputs. | [`data.option_chain`](../../data/option_chain.py) | [test_oca_option_chain_adapter.py](../../tests/test_oca_option_chain_adapter.py) | `option_chain_analytics` |
| [`oca_diagnostics.py`](oca_diagnostics.py) | Return an SVM chain plus provenance for selected OCA contracts, units and quality. | [`data.option_chain`](../../data/option_chain.py), [`fitters.adapters.oca`](oca.py), [`fitters.diagnostics`](../diagnostics.py) | [oca_surface_diagnostics.py](../../../../examples/fitters/oca_surface_diagnostics.py) | `option_chain_analytics` |
