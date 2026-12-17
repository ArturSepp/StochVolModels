"""Provisional one-factor diffusion registry and compatibility imports.

The parameter class selects the generator. Both LogSV drift specifications
use LogSvParams. The four family parameter names remain available here
while the working-paper code migrates to the family packages.
"""

from __future__ import annotations

from typing import Any, TypeVar, cast

import numpy as np

from stochvolmodels.models._factor import FactorCoefficients, FactorSpec, VarianceMoments
from stochvolmodels.models.exp_ou.factor import SPEC as EXP_OU
from stochvolmodels.models.exp_ou.params import ExpOUParams
from stochvolmodels.models.garch_diffusion.factor import SPEC as GARCH_DIFFUSION
from stochvolmodels.models.garch_diffusion.params import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol.factor import SPEC as GAUSSIAN_VOL
from stochvolmodels.models.gaussian_vol.params import GaussianVolParams
from stochvolmodels.models.heston.factor import SPEC as HESTON
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.factor import SPEC as LOGSV
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.three_halves.factor import SPEC as THREE_HALVES
from stochvolmodels.models.three_halves.params import ThreeHalvesParams


OneFactorParams = (HestonParams | GaussianVolParams | ExpOUParams | LogSvParams
                   | GarchDiffusionParams | ThreeHalvesParams)
P = TypeVar("P", bound=OneFactorParams)

_FACTOR_SPECS: dict[type[OneFactorParams], FactorSpec[Any]] = {
    HestonParams: HESTON,
    GaussianVolParams: GAUSSIAN_VOL,
    ExpOUParams: EXP_OU,
    LogSvParams: LOGSV,
    GarchDiffusionParams: GARCH_DIFFUSION,
    ThreeHalvesParams: THREE_HALVES,
}


def factor_spec(p: P) -> FactorSpec[P]:
    """Resolve a parameter class or its subclass to the corresponding family operations."""
    for cls in type(p).__mro__:
        if cls in _FACTOR_SPECS:
            return cast(FactorSpec[P], _FACTOR_SPECS[cls])
    raise TypeError(f"unsupported one-factor parameters {type(p).__qualname__}: {p!r}")


def factor_width(p: OneFactorParams) -> float:
    """Validate the pricing domain and suggest the original state truncation.

    Returns
    -------
    float
        Upper variance for Heston, half-width around the initial state otherwise.
        A deterministic, constant OU state can have zero half-width.
    """
    spec = factor_spec(p)
    spec.validate(p)
    return spec.suggest_width(p)


def factor_coefficients(p: OneFactorParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate the four local rates at validated collocation states."""
    return factor_spec(p).factor_coefficients(p, y)


def deterministic_variance(p: OneFactorParams, times: np.ndarray) -> np.ndarray | None:
    """Return integrated variance at each maturity in the zero-noise limit."""
    return factor_spec(p).deterministic_variance(p, times)


def stationary_moments(p: OneFactorParams) -> VarianceMoments:
    """Compute stationary E[V] and E[V²] without imposing moment constraints on pricing.

    Raises
    ------
    ValueError
        If the parameters have no unique positive stationary law or no finite second moment.
    """
    return factor_spec(p).stationary_moments(p)
