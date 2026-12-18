# stochvolmodels.models.gmm

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-24](https://github.com/ArturSepp/StochVolModels/commit/eeada927e0400ab07ee3858c1e5c054e9fa0e9e4)*

Implemented in [StochVolModels](https://github.com/ArturSepp/StochVolModels). Software citation [CITATION.cff](../../../../CITATION.cff).

Represent an expiry's log returns as a finite Gaussian mixture with component weights, means and volatilities.

[Parent package guide](../README.md).

## Interpret the terminal mixture

`GmmParams` describes one expiry. Component `i` has mean log return
`gmm_mus[i] * ttm` and standard deviation `gmm_vols[i] * sqrt(ttm)`.
`compute_state_pdfs` returns the component columns and the weighted density.
Use `compute_pdf` when only the aggregate is needed.

Check that the weights sum to one and the mixture reproduces the forward.
Integrating the density alone checks only the first condition. Use
[GmmPricer](../../pricers/gmm_pricer.py) for option prices. Fitting another
expiry independently does not define transition probabilities between the two.

## Module reference

Read each row as importer → imported SVM module. Names are relative to stochvolmodels. Lazy marks on-demand imports and export lookups, typing marks type-checking edges. The last column gives directly used optional packages, test tools or checkout namespaces. A dash means none.

| Module | Analytics | Direct SVM imports | Example or test | Optional or checkout |
|---|---|---|---|---|
| [`__init__.py`](__init__.py) | Represent an expiry's log returns as a finite Gaussian mixture with component weights, means and volatilities. | [`models.gmm.gmm`](gmm.py) | [run_gmm_pricer.py](../../../../examples/pricers/run_gmm_pricer.py) | — |
| [`gmm.py`](gmm.py) | Gaussian-mixture parameters and terminal log-return densities. | [`models.base`](../base.py), [`utils.funcs`](../../utils/funcs.py) | [run_gmm_pricer.py](../../../../examples/pricers/run_gmm_pricer.py) | — |
