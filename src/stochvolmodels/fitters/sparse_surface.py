"""Sequential calibration of sparse native Black smiles in log-forward coordinates.

Each expiry adds a local volatility time bucket while earlier buckets stay fixed.
The solver scales price errors by Black vega and checks the implied volatility
residuals again on a finer space and time grid.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
import vanilla_option_pricers as vop

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.fitters.surface_checks import check_call_slice
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer


@dataclass(frozen=True)
class SparseSurfaceFit:
    """Surface and coarse/refined IV residuals in absolute-volatility basis points, by expiry."""

    surface: LocalVolSurface
    residual_iv_bp: tuple[np.ndarray, ...]
    refined_iv_bp: tuple[np.ndarray, ...]
    condition_numbers: tuple[float, ...]
    status: str


def fit_sparse_local_vol_surface(
    chain: OptionChain, *, grid_size: int = 401, log_width: float = 2.0
) -> SparseSurfaceFit:
    """Bootstrap piecewise-constant time buckets on each expiry's native strike knots.

    Native strikes and forwards have the same units. Discount factors are positive and
    implied volatilities are annual decimal Black vols. Prices are fitted per unit of
    discounted forward. Prior buckets remain fixed when calibrating a later expiry.
    """
    times = np.asarray(chain.ttms, dtype=float)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or times[0] <= 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("require positive increasing expiries")
    if grid_size < 31 or grid_size % 2 != 1 or not np.isfinite(log_width) or log_width <= 0:
        raise ValueError("require odd grid size >= 31 and positive log width")
    mids = chain.get_mid_vols()
    if mids is None or len(mids) != len(times):
        raise ValueError("require one decimal Black volatility row per expiry")
    rows = []
    for i, t in enumerate(times):
        forward, discount = chain.forwards[i], chain.discfactors[i]
        if not np.isfinite([forward, discount]).all() or min(forward, discount) <= 0:
            raise ValueError("require positive native forward and discount")
        k = np.asarray(chain.strikes_ttms[i], dtype=float) / forward
        iv = np.asarray(mids[i], dtype=float)
        if (
            k.ndim != 1
            or not k.size
            or iv.shape != k.shape
            or not np.isfinite(k).all()
            or not np.isfinite(iv).all()
            or np.any(k <= 0)
            or np.any(iv <= 0)
            or np.any(np.diff(k) <= 0)
        ):
            raise ValueError("require ordered positive strikes and matching finite positive vols")
        x = np.log(k)
        if np.max(np.abs(x)) >= log_width:
            raise ValueError("strikes must be inside the PDE domain")
        sides = np.where(k < 1, "P", "C")
        target = vop.compute_bsm_vanilla_slice_prices(t, 1.0, k, iv, sides)
        calls = target + np.where(k < 1, 1 - k, 0.0)
        if len(k) >= 2:
            report = check_call_slice(
                k, calls, forward=1.0, discount=1.0, price_unit="unit forward"
            )
            if (report.table("checks").status == "fail").any():
                raise ValueError("strike arbitrage in input call prices")
        for prev_k, prev_calls, *_ in rows:
            overlap = np.union1d(k, prev_k)
            overlap = overlap[
                (overlap >= max(k[0], prev_k[0])) & (overlap <= min(k[-1], prev_k[-1]))
            ]
            if np.any(np.interp(overlap, k, calls) < np.interp(overlap, prev_k, prev_calls) - 1e-9):
                raise ValueError("calendar arbitrage on normalized call interpolants")
        vega = vop.compute_bsm_slice_vegas(t, 1.0, k, iv)
        if not np.all(np.isfinite(vega) & (vega > 1e-12)):
            raise ValueError("insufficient Black vega")
        one = OptionChain(
            ttms=np.array([t]),
            forwards=np.ones(1),
            discfactors=np.ones(1),
            ids=np.array([str(i)]),
            strikes_ttms=[k],
            optiontypes_ttms=[sides],
        )
        rows.append((k, calls, x, iv, target, vega, one))
    knots = np.unique(np.concatenate([row[2] for row in rows]))
    if len(knots) < 3:
        knots = np.unique(np.r_[-log_width, knots, log_width])
    space = Grid1D(knots)
    coarse = LocalVolPdePricer(grid=Grid1D.uniform(-log_width, log_width, grid_size))
    fine = LocalVolPdePricer(grid=Grid1D.uniform(-log_width, log_width, 2 * grid_size - 1))
    fitted, errors, refined, conditions = [], [], [], []
    status = "ok"
    for i, (_, _, x, iv, target, vega, one) in enumerate(rows):
        t = times[i]

        def mesh(step: float) -> np.ndarray:
            """Include each fitted expiry in the current propagation grid."""
            return np.unique(np.r_[np.arange(0.0, t, step), times[: i + 1]])

        weekly = mesh(7 / 365)

        def law(v: np.ndarray) -> LocalVolSurface:
            """Append the trial volatility bucket to the previously fitted buckets."""
            return LocalVolSurface(
                times[: i + 1], space, np.vstack([*fitted, np.interp(knots, x, v)])
            )

        def residual(v: np.ndarray) -> np.ndarray:
            """Scale the current expiry's premium errors by Black vega."""
            return (coarse.price_chain(one, law(v), time_grid=weekly)[0] - target) / vega

        fit = least_squares(
            residual, np.clip(iv, 0.01, 2.0), bounds=(0.01, 2.0), gtol=1e-11, ftol=1e-11, xtol=1e-11
        )
        surface = law(fit.x)
        first = coarse.price_chain_detailed(one, surface, time_grid=weekly)
        second = fine.price_chain_detailed(one, surface, time_grid=mesh(7 / 1460))
        a = 1e4 * (first.implied_vols[0] - iv)
        b = 1e4 * (second.implied_vols[0] - iv)
        cond = float(np.linalg.cond(fit.jac))
        if status == "ok":
            if not fit.success or np.any(fit.active_mask) or not np.isfinite(cond) or cond > 1e8:
                status = "ill_conditioned"
            elif not np.all(np.isfinite(a) & (abs(a) <= 1)):
                status = "fit_failed"
            elif not np.all(np.isfinite(b) & (abs(b) <= 5)):
                status = "refinement_failed"
        fitted.append(surface.values[-1])
        errors.append(a)
        refined.append(b)
        conditions.append(cond)
    return SparseSurfaceFit(surface, tuple(errors), tuple(refined), tuple(conditions), status)
