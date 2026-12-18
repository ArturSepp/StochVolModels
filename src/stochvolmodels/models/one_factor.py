"""One-factor registry keyed by the parameter classes of the six model families."""

from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, cast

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
    from stochvolmodels.models._simulation import Simulation
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig


OneFactorParams = (_HestonParams | _GaussianVolParams | _ExpOUParams | _LogSvParams
                   | _GarchDiffusionParams | _ThreeHalvesParams)
P = TypeVar("P", bound=OneFactorParams)

_FACTOR_SPECS: dict[type[OneFactorParams], FactorSpec[Any]] = {
    _HestonParams: HESTON,
    _GaussianVolParams: GAUSSIAN_VOL,
    _ExpOUParams: EXP_OU,
    _LogSvParams: LOGSV,
    _GarchDiffusionParams: GARCH_DIFFUSION,
    _ThreeHalvesParams: THREE_HALVES,
}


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


_SIMULATIONS = {
    _HestonParams: _heston_step,
    _GaussianVolParams: _gaussian_step,
    _ExpOUParams: _exp_ou_step,
    _LogSvParams: _logsv_step,
    _GarchDiffusionParams: _garch_step,
    _ThreeHalvesParams: _three_halves_step,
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
        for cls in type(p).__mro__:
            if cls in _FACTOR_SPECS:
                if cls not in _SIMULATIONS:
                    raise NotImplementedError(f"one-factor paths unavailable for {cls.__name__}")
                _FACTOR_SPECS[cls].validate(p)
                return Simulation(_SIMULATIONS[cls](p), **kwargs)
        raise TypeError(f"unsupported one-factor parameters {type(p).__qualname__}")

    def iter_path_blocks(
        self, *, observation_times: np.ndarray, config: LSVMonteCarloConfig,
        spot0: float = 1.0, measure: str = "Q_MMA", groups_per_block: int = 4096,
        refinement: int = 0, terminal_only: bool = False,
    ) -> Iterator[ModelPaths]:
        """Stream complete independent groups without holding previous path blocks.

        Parameters match ``simulate_paths``. Group IDs are absolute across blocks.
        Pass them to ``value_paths`` when estimating uncertainty with antithetics.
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
