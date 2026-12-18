"""Select a factor generator and path transition from native model parameters.

The six families cover seven specifications. LogSV uses linear drift for
kappa2 = 0 and quadratic drift for positive kappa2. The first registered
class in the method resolution order selects both operations. The path
factory loads its simulation code only when requested.

Under the money-market measure, use annualised decimal volatility, squared
volatility for variance levels and years for time. Start with factor_width
to validate the pricing domain. Read factor_spec for coordinate and boundary
conventions. Request stationary_moments separately when fitting requires them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import numpy as np

from stochvolmodels.models._factor import FactorCoefficients, FactorSpec, VarianceMoments
from stochvolmodels.models.exp_ou.factor import SPEC as EXP_OU
from stochvolmodels.models.exp_ou.params import ExpOUParams as _ExpOUParams
from stochvolmodels.models.garch_diffusion.factor import SPEC as GARCH_DIFFUSION
from stochvolmodels.models.garch_diffusion.params import (
    GarchDiffusionParams as _GarchDiffusionParams,
)
from stochvolmodels.models.gaussian_vol.factor import SPEC as GAUSSIAN_VOL
from stochvolmodels.models.gaussian_vol.params import GaussianVolParams as _GaussianVolParams
from stochvolmodels.models.heston.factor import SPEC as HESTON
from stochvolmodels.models.heston.params import HestonParams as _HestonParams
from stochvolmodels.models.logsv.factor import SPEC as LOGSV
from stochvolmodels.models.logsv.params import LogSvParams as _LogSvParams
from stochvolmodels.models.three_halves.factor import SPEC as THREE_HALVES
from stochvolmodels.models.three_halves.params import ThreeHalvesParams as _ThreeHalvesParams

if TYPE_CHECKING:
    from stochvolmodels.data.model_paths import ModelPaths
    from stochvolmodels.models._simulation import Dynamics, Simulation
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig


OneFactorParams = (_HestonParams | _GaussianVolParams | _ExpOUParams | _LogSvParams
                   | _GarchDiffusionParams | _ThreeHalvesParams)
P = TypeVar("P", bound=OneFactorParams)


def _heston_step(p):
    """Load the QE-M kernel only for simulation."""
    from stochvolmodels.models.heston.simulation import dynamics

    return dynamics(p)


def _gaussian_step(p):
    """Load the signed OU transition on demand."""
    from stochvolmodels.models.gaussian_vol.simulation import dynamics

    return dynamics(p)


def _exp_ou_step(p):
    """Load the log-volatility OU transition on demand."""
    from stochvolmodels.models.exp_ou.simulation import dynamics

    return dynamics(p)


def _logsv_step(p):
    """Resolve the logsv transition on demand."""
    from stochvolmodels.models.logsv.simulation import dynamics

    return dynamics(p)


def _garch_step(p):
    """Resolve the garch transition on demand."""
    from stochvolmodels.models.garch_diffusion.simulation import dynamics

    return dynamics(p)


def _three_halves_step(p):
    """Resolve the three halves transition on demand."""
    from stochvolmodels.models.three_halves.simulation import dynamics

    return dynamics(p)


class _Family(NamedTuple):
    """One registration ties a generator to its lazily loaded path transition."""

    spec: FactorSpec[Any]
    dynamics: Callable[[Any], Dynamics]


_FAMILIES: dict[type[OneFactorParams], _Family] = {
    _HestonParams: _Family(HESTON, _heston_step),
    _GaussianVolParams: _Family(GAUSSIAN_VOL, _gaussian_step),
    _ExpOUParams: _Family(EXP_OU, _exp_ou_step),
    _LogSvParams: _Family(LOGSV, _logsv_step),
    _GarchDiffusionParams: _Family(GARCH_DIFFUSION, _garch_step),
    _ThreeHalvesParams: _Family(THREE_HALVES, _three_halves_step),
}


def _family(p: OneFactorParams) -> _Family:
    """Resolve subclasses identically for transforms and paths."""
    for cls in type(p).__mro__:
        if cls in _FAMILIES:
            return _FAMILIES[cls]
    raise TypeError(f"unsupported one-factor parameters {type(p).__qualname__}: {p!r}")


def factor_spec(p: P) -> FactorSpec[P]:
    """Resolve the family without validating parameter values.

    Parameters
    ----------
    p : OneFactorParams
        Native parameters of a registered one-factor family.

    Returns
    -------
    FactorSpec
        State coordinate, grid boundary and family operations.
    """
    return cast(FactorSpec[P], _family(p).spec)


def factor_width(p: OneFactorParams) -> float:
    """Validate the pricing domain and suggest a state truncation.

    Parameters
    ----------
    p : OneFactorParams
        Native parameters of a registered one-factor family.

    Returns
    -------
    float
        Upper variance for Heston or half-width about the initial state
        otherwise. A constant deterministic OU state can have zero width.
    """
    spec = factor_spec(p)
    spec.validate(p)
    return spec.suggest_width(p)


def factor_coefficients(p: OneFactorParams, y: np.ndarray) -> FactorCoefficients:
    """Evaluate local generator rates on the family grid.

    Parameters
    ----------
    p : OneFactorParams
        Native parameters of a registered one-factor family.
    y : np.ndarray
        Nodes in the coordinate of factor_spec(p). Validate p first.

    Returns
    -------
    FactorCoefficients
        Drift, factor variance rate, signed covariance rate with log return
        and instantaneous return variance, each with the shape of y.
    """
    return factor_spec(p).factor_coefficients(p, y)


def deterministic_variance(p: OneFactorParams, times: np.ndarray) -> np.ndarray | None:
    """Evaluate the cumulative variance along a deterministic trajectory.

    Parameters
    ----------
    p : OneFactorParams
        Native parameters of a registered one-factor family.
    times : np.ndarray
        Nonnegative maturities in years.

    Returns
    -------
    np.ndarray or None
        Integrated variance at each maturity, or None for a stochastic factor.
    """
    return factor_spec(p).deterministic_variance(p, times)


def stationary_moments(p: OneFactorParams) -> VarianceMoments:
    """Check stationary variance moments independently of pricing.

    Parameters
    ----------
    p : OneFactorParams
        Native parameters of a registered one-factor family.

    Returns
    -------
    VarianceMoments
        Long-run E[V] and E[V²] for instantaneous variance V.

    Raises
    ------
    ValueError
        For invalid inputs, a missing stationary law or a divergent second moment.
    """
    return factor_spec(p).stationary_moments(p)


@dataclass(frozen=True)
class OneFactorPathModel:
    """Money-market paths for all seven one-factor stochastic volatility specifications.

    Pass native model parameters. The observation grid in years starts at zero and
    determines both substeps and draw ordering. Keep the partition, seed, path count
    and groups_per_block fixed across refinements. Each logical block stores all
    first partners followed by all second partners when antithetics are enabled.
    """

    params: OneFactorParams

    def _simulation(self, **kwargs) -> Simulation:
        """Snapshot native inputs and select one transition before entering the loops."""
        from stochvolmodels.models._simulation import Simulation

        p = copy(self.params)
        family = _family(p)
        family.spec.validate(p)
        return Simulation(family.dynamics(p), **kwargs)

    def iter_path_blocks(
        self, *, observation_times: np.ndarray, config: LSVMonteCarloConfig,
        spot0: float = 1.0, measure: str = "Q_MMA", groups_per_block: int = 4096,
        refinement: int = 0, terminal_only: bool = False,
    ) -> Iterator[ModelPaths]:
        """Stream paths without splitting pairs between blocks.

        Parameters
        ----------
        observation_times : np.ndarray
            Increasing times in years starting at zero.
        config : LSVMonteCarloConfig
            Sampling configuration shared across blocks.
        spot0, measure
            Positive initial asset level and Q_MMA measure.
        groups_per_block, refinement
            Maximum independent groups per block and step bisections (0 to 8).
        terminal_only : bool
            Keep only initial and terminal observations on the original partition.

        Yields
        ------
        ModelPaths
            One block with absolute group IDs. Use those IDs to compute
            standard errors from antithetic pair averages.
        """
        return self._simulation(
            observation_times=observation_times, config=config, spot0=spot0, measure=measure,
            groups_per_block=groups_per_block, refinement=refinement, terminal_only=terminal_only,
        ).iter_blocks()

    def simulate_paths(
        self, *, observation_times: np.ndarray, config: LSVMonteCarloConfig,
        spot0: float = 1.0, measure: str = "Q_MMA", groups_per_block: int = 4096,
        refinement: int = 0, terminal_only: bool = False,
    ) -> ModelPaths:
        """Collect the same logical blocks as ``iter_path_blocks`` in increasing order.

        Parameters
        ----------
        observation_times
            Strictly increasing observation times in years, starting at zero.
        config
            LSVMonteCarloConfig specifying paths, steps per year, seed and antithetics.
        spot0, measure
            Initial positive zero-drift asset level and money-market measure Q_MMA.
        groups_per_block
            Logical stream size in independent groups, including a possible short last block.
        refinement
            Number of dyadic splits per base step, from zero to eight.
        terminal_only
            Retain just the initial and terminal observations on the same simulation grid.

        Returns
        -------
        ModelPaths
            Read-only paths with signed Gaussian sigma, instantaneous variance, cumulative
            integrated variance, log return and group IDs in the provenance.
        """
        return self._simulation(
            observation_times=observation_times, config=config, spot0=spot0, measure=measure,
            groups_per_block=groups_per_block, refinement=refinement, terminal_only=terminal_only,
        ).paths()
