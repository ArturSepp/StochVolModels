"""European estimators over coupled one-factor blocks under the money-market measure."""

from dataclasses import replace
import warnings

import numpy as np
from numba.typed import List

from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.one_factor import OneFactorPathModel
from stochvolmodels.utils.mc_payoffs import _conditional_amounts
from stochvolmodels.valuation import reduce_discounted_mc


def _amounts(snapshot, k, call, conditional, capped):
    """Work in forward units until the final discounted reduction."""
    m, b, x, _, _ = snapshot
    if conditional:
        return _conditional_amounts(m+0.5*b, b, k, call, capped)
    with np.errstate(over="raise"):
        spot = np.exp(x)
    if np.any(spot <= 0):
        raise FloatingPointError("zero simulated forward from underflow")
    return np.maximum(spot-k if call else k-spot, 0.0)


def _estimate(plans, snapshots, k, call, scale, conditional, capped):
    """Estimate one quote on one block, retaining paired contributions only locally."""
    legs = []
    for plan, snapshot in zip(plans, snapshots, strict=True):
        amounts = _amounts(snapshot, k, call, conditional, capped)
        legs.append(reduce_discounted_mc(
            scale*amounts, snapshot[-1], stream_id=plan.stream_id,
            group_size=plan.group_size, keep_groups=len(plans) == 2,
        ))
    if len(legs) == 1:
        return legs[0]
    coarse, fine = legs
    # Difference the aligned group means before computing the extrapolated SE.
    result = fine.paired_difference(coarse.paired_difference(fine))
    return replace(result, group_values=None)


def _reduce(plans, rows, conditional, capped):
    """Stream once through each grid and merge disjoint blocks in logical order."""
    estimates = [[None]*len(k) for _, _, k, _ in rows]
    by_time = {}
    for i, (t, _, _, _) in enumerate(rows):
        by_time.setdefault(t, []).append(i)
    for block in range(plans[0].blocks):
        streams = [plan.expiries(block, conditional=conditional) for plan in plans]
        for t, *snapshots in zip(plans[0].partition, *streams, strict=True):
            for i in by_time.get(t, ()):
                _, scale, strikes, codes = rows[i]
                for j, (k, cp) in enumerate(zip(strikes, codes, strict=True)):
                    chunk = _estimate(plans, snapshots, k, cp == "C", scale, conditional, capped)
                    old = estimates[i][j]
                    estimates[i][j] = chunk if old is None else old.merge(chunk)
    return estimates


def price_chain(chain, params, config, block_size, level, estimator, capped, richardson,
                diagnostics, validate_quotes):
    """Validate the complete request before drawing. Resolve repeated expiry times once."""
    if estimator not in ("conditional", "direct"):
        raise ValueError("expected conditional or direct estimator")
    if type(capped) is not bool or type(richardson) is not bool:
        raise TypeError("capped and richardson must be booleans")
    if diagnostics is not None and not isinstance(diagnostics, dict):
        raise TypeError("diagnostics must be a dict")
    if type(level) is not int or not 0 <= level <= 8-int(richardson):
        raise ValueError("refinement must leave room for the finest level within 0 to 8")
    conditional = estimator == "conditional"
    if richardson and (not conditional or isinstance(params, HestonParams)):
        raise ValueError("Richardson requires conditional non-Heston pricing")
    t = np.asarray(chain.ttms)
    if (t.ndim != 1 or not t.size or t.dtype.kind not in "iuf"
            or not np.isfinite(t).all() or np.any(t < 0)):
        raise ValueError("expected a nonempty vector of finite nonnegative maturities")
    rows = []
    for expiry, f, d, k, cp in zip(t, chain.forwards, chain.discfactors, chain.strikes_ttms,
                                   chain.optiontypes_ttms, strict=True):
        strikes, codes = validate_quotes(f, d, k, cp)
        normalized = strikes/f
        if (not np.all(np.isfinite(normalized) & (normalized > 0))
                or not np.isfinite(f*d) or f*d <= 0):
            raise ValueError("invalid forward normalization or discount")
        rows.append((float(expiry), float(f*d), normalized, codes))

    times = np.unique(np.r_[0., t])
    model = OneFactorPathModel(params)
    plans = [model._simulation(
        observation_times=times, config=config, spot0=1., measure="Q_MMA",
        groups_per_block=block_size, refinement=i, terminal_only=False,
    ) for i in range(level, level+1+int(richardson))]
    fine = plans[-1]
    if fine.groups < 2:
        raise ValueError("pricing requires at least two independent groups")
    estimates = _reduce(plans, rows, conditional, capped)
    prices, errors = List(), List()
    invalid = []
    for i, (row, quotes) in enumerate(zip(rows, estimates, strict=True)):
        expiry, scale, k, cp = row
        price = np.array([quote.value for quote in quotes])
        se = np.array([quote.standard_error for quote in quotes])
        if not (np.isfinite(price).all() and np.isfinite(se).all()):
            raise FloatingPointError(f"nonfinite Monte Carlo estimate at expiry {expiry}")
        prices.append(price)
        errors.append(se)
        if expiry > 0:
            lower = scale*np.maximum(np.where(cp == "C", 1-k, k-1), 0.)
            upper = scale*np.where(cp == "C", 1., k)
            invalid.extend((i, int(j)) for j in np.flatnonzero((price <= lower) | (price >= upper)))
    if diagnostics is not None:
        diagnostics.update(
            estimator=estimator, capped=conditional and capped, richardson=richardson,
            refinement=level, finest_level=fine.refinement, scheme=fine.dynamics.scheme,
            partition=fine.partition, interval_steps=tuple(i.parents << fine.refinement
                                                           for i in fine.intervals),
            stream_id=fine.stream_id, seed=int(config.seed), groups=fine.groups,
            group_size=fine.group_size, groups_per_block=block_size, noninvertible=tuple(invalid),
        )
    if invalid:
        warnings.warn(f"Monte Carlo premiums outside open Black bounds at {invalid}",
                      RuntimeWarning, stacklevel=3)
    return prices, errors
