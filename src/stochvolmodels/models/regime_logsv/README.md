# stochvolmodels.models.regime_logsv

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Specify a two-state equilibrium LogSV model, its change of measure and the associated risk-neutral dynamics.

[Parent package guide](../README.md).

## Condition on the initial regime

`RegimeSwitchLogSvParams` groups the two volatility dynamics, transitions
and risk premia. Start with `solve_regime_switch_equilibrium` in
[equilibrium.py](equilibrium.py) and inspect `evaluate_risk_neutral_state`
before computing option values. Track which dynamics and state correspond
to the historical and pricing measures.

The [pricer](../../pricers/regime_switch_logsv_pricer.py) can report results
conditional on the starting regime. Match that initial condition in the
simulation. For a limiting test, make the regimes identical and verify
that conditioning no longer changes the smile.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Specify a two-state equilibrium LogSV model, its change of measure and the associated risk-neutral dynamics. | Lazy [`models.regime_logsv.equilibrium`](equilibrium.py), [`models.regime_logsv.params`](params.py) | [run_regime_switch_logsv_pricer.py](../../../../examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| [`equilibrium.py`](equilibrium.py) | Compute equilibrium measure changes and regime-dependent risk premia. | [`models.regime_logsv.params`](params.py) | [run_regime_switch_logsv_pricer.py](../../../../examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| [`params.py`](params.py) | Specify two-state regime dynamics, volatility loadings and equilibrium parameters. | — | [run_regime_switch_logsv_pricer.py](../../../../examples/pricers/run_regime_switch_logsv_pricer.py) | — |
| [`simulation.py`](simulation.py) | Induced risk-neutral simulation for the two-state equilibrium LogSV model. | [`models.regime_logsv.equilibrium`](equilibrium.py), [`models.regime_logsv.params`](params.py) | [test_regime_switch_logsv_characterization.py](../../tests/test_regime_switch_logsv_characterization.py) | — |
