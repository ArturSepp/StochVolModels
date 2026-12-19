"""Paired spot and local-volatility sensitivities for fixed-coupon BRC positions."""

from dataclasses import dataclass, replace

import numpy as np

from stochvolmodels.pricers.barrier_reverse_convertible import BrcConfig, BrcStatus, value_brc_batch


@dataclass(frozen=True)
class BrcExposure:
    """Settlement-currency PV change per native spot unit or one absolute volatility point."""

    asset_id: str
    spot_delta: float
    spot_delta_se: float
    vega_1pct: float
    vega_1pct_se: float
    spot_groups: np.ndarray | None = None
    vega_groups: np.ndarray | None = None


def brc_exposures(requests, model, *, spot_bump=0.005, vol_bump=0.005, config=BrcConfig()):
    """Compute per-request, per-model-name central differences on common antithetic groups.

    Spot bumps scale the entire native outright forward curve for one name. A vol
    bump adds an absolute annual volatility to each node of that name's local surface.
    Original fixings, barrier history, coupons, discounts and other inputs stay fixed.
    All valuations use the configured maximum refinement. Standard errors use paired
    independent groups and are conditional on the model and time discretization.
    """
    if not (
        np.isfinite(spot_bump) and 0 < spot_bump < 1 and np.isfinite(vol_bump) and vol_bump > 0
    ):
        raise ValueError(
            "require a positive relative spot bump below one and positive absolute vol bump"
        )
    if config.mc.seed is None:
        raise ValueError("paired bump valuation requires a fixed seed")
    reqs = tuple(requests)
    cfg = replace(config, initial_refinement=config.max_refinement, keep_groups=True)
    result = [[] for _ in reqs]

    def bumped(i, sign, volatility):
        """Shift one local-volatility surface or scale one native forward curve."""
        if volatility:
            surfaces = list(model.surfaces)
            values = surfaces[i].values + sign * vol_bump
            if np.any(values <= 0):
                raise ValueError("volatility down bump reaches zero")
            surfaces[i] = replace(surfaces[i], values=values)
            return replace(model, surfaces=tuple(surfaces))
        fwds = model.forward_levels.copy()
        fwds[:, i] *= 1 + sign * spot_bump
        return replace(model, forward_levels=fwds)

    def difference(i, volatility, scale):
        """Estimate the sensitivity and its sampling error from paired valuations."""
        minus, plus = [
            value_brc_batch(reqs, bumped(i, sign, volatility), config=cfg) for sign in (-1, 1)
        ]
        estimates = []
        for a, b in zip(plus, minus, strict=True):
            if a.status in (BrcStatus.FIXED, BrcStatus.PAID) and a.status == b.status:
                samples = np.zeros(cfg.mc.paths // (2 if cfg.mc.antithetic else 1))
            else:
                if a.status != BrcStatus.OK or b.status != BrcStatus.OK:
                    raise ValueError(f"uncertified bumped BRC valuations: {a.status}, {b.status}")
                paired = a.pv_groups.paired_difference(b.pv_groups)
                samples = paired.group_values * scale
            samples.setflags(write=False)
            estimates.append(
                (
                    float(samples.mean()),
                    float(samples.std(ddof=1) / np.sqrt(len(samples))),
                    samples if config.keep_groups else None,
                )
            )
        return estimates

    for i, name in enumerate(model.asset_ids):
        deltas = difference(i, False, 1 / (2 * model.spots[i] * spot_bump))
        vegas = difference(i, True, 0.01 / (2 * vol_bump))
        for row, (d, de, dg), (v, ve, vg) in zip(result, deltas, vegas, strict=True):
            row.append(BrcExposure(name, d, de, v, ve, dg, vg))
    return tuple(tuple(row) for row in result)
