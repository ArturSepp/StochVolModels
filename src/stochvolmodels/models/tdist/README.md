# stochvolmodels.models.tdist

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Specify the terminal asset distribution with Student-t innovations, a floor and a martingale drift.

[Parent package guide](../README.md).

## Account for the zero floor

`TdistParams` describes an arithmetic-return shock at one maturity. The
degrees of freedom `nu` must exceed two for the variance convention. Flooring
the terminal asset at zero introduces an atom and changes the mean.
`imply_drift_tdist` finds the drift consistent with the forward.

Use `compute_default_prob_tdist` for the mass at zero and
`compute_forward_tdist` for the first moment. When validating a new quadrature,
check both quantities before comparing [vanilla prices](../../pricers/tdist/README.md).
An integral over positive prices alone misses the atom.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Specify the terminal asset distribution with Student-t innovations, a floor and a martingale drift. | Lazy [`models.tdist.distribution`](distribution.py), [`models.tdist.params`](params.py) | [run_tdist_pricer.py](../../../../examples/pricers/run_tdist_pricer.py) | — |
| [`distribution.py`](distribution.py) | Student-t terminal-law densities, truncated moments and martingale drift. | — | [run_tdist.py](../../../../examples/fitters/run_tdist.py) | — |
| [`params.py`](params.py) | Parameters for the floored Student-t terminal asset distribution. | [`models.base`](../base.py) | [run_tdist_pricer.py](../../../../examples/pricers/run_tdist_pricer.py) | — |
