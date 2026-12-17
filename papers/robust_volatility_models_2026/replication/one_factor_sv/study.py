"""Offline surface and numerical conventions for the one-factor comparison."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import roots_legendre

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.exp_ou import ExpOUParams
from stochvolmodels.models.garch_diffusion import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import factor_width
from stochvolmodels.models.three_halves import ThreeHalvesParams
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid
from stochvolmodels.pricers.one_factor_sv import SVSettings


LOCAL = Path(__file__).resolve().parent / "local"
MARKETS = {"SPXW": 83, "GLD": 98, "TLT": 49, "TLT+": 75, "BTC Nov": 53, "BTC Mar": 62}
MODELS = ("Heston", "Gaussian", "Quadratic", "ExpOU", "ThreeHalves", "Linear", "GARCH")
KEYS = tuple(f"{m}/{n}" for m in MARKETS for n in MODELS)
SENSITIVITY = "BTC Mar/Heston original"
COLUMNS = ["market", "contract", "ttm", "forward_price", "strike", "discount",
           "optiontype", "bid_iv", "ask_iv"]
SOLVER = dict(max_nfev=100, diff_step=5e-4, x_scale="jac", ftol=2e-7, xtol=2e-7, gtol=2e-6)
METRICS = ("rmse_pp", "relative_pct", "coverage_pct")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    """Only write new, strict JSON results."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False, default=lambda v: v.tolist())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(model):
    if model == "Heston":
        return ("v0", "theta", "rho", "volvol")
    if model in ("Linear", "Quadratic"):
        return ("sigma0", "theta", "beta", "volvol")
    return ("initial_vol", "target_vol", "rho", "volvol")


def parameters(model, physical, x):
    """Historical speed never depends on the fitted target."""
    s, target, leverage, nu = map(float, x)
    k = physical["kappa"]
    if model == "Heston":
        return HestonParams(v0=s, theta=target, kappa=k, rho=leverage, volvol=nu)
    if model in ("Linear", "Quadratic"):
        k1, k2 = ((k, 0.) if model == "Linear" else (physical["kappa1"], physical["kappa2"]))
        return LogSvParams(sigma0=s, theta=target, kappa1=k1, kappa2=k2, beta=leverage, volvol=nu)
    if model == "Gaussian":
        return GaussianVolParams(sigma0=s, theta=target, kappa=k, rho=leverage, volvol=nu)
    if model == "ExpOU":
        return ExpOUParams(sigma0=s, m=np.log(target), kappa=k, rho=leverage, volvol=nu)
    if model == "GARCH":
        return GarchDiffusionParams(v0=s*s, theta=target*target, kappa=k, rho=leverage, volvol=nu)
    if model == "ThreeHalves":
        return ThreeHalvesParams(v0=s*s, a=k, c=k/(target*target), rho=leverage, volvol=nu)
    raise ValueError(f"Unknown model {model}")


def width(p, model, degree):
    """Recompute paper widths in the physical units of each collocation coordinate."""
    value = factor_width(p)
    if model == "ExpOU":
        value = min(6., value)
    elif model in ("Linear", "Quadratic"):
        value = min(4.5, max(2.6, 1.65*np.hypot(p.beta, p.volvol)))
    elif model == "GARCH":
        value = min(8., max(4., 1.15*p.volvol))
    elif model == "ThreeHalves":
        value = 6.
    if degree < 70 and model in ("Linear", "Quadratic", "ExpOU", "GARCH"):
        value *= .9
    return float(value)


@lru_cache(maxsize=8)
def quadrature(order):
    """Composite Gauss–Legendre rule, with unscaled du weights."""
    z, w = roots_legendre(order)
    edges = np.array([0., 1., 4., 16., 64., 256., 512., 1024., 2048.])
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half * (1+z)).ravel(), (half*w).ravel()


def settings(order, degree, domain):
    u, weights = quadrature(order)
    return SVSettings(grid=ChebyshevGrid(int(degree), domain), u=u, du_weights=weights)


@dataclass
class Surface:
    pool: OptionChain
    chain: OptionChain
    quotes: pd.DataFrame
    selected: pd.DataFrame
    indices: tuple
    weights: tuple
    ids: list


def _chain(market, groups):
    def col(name, dtype=float):
        return [g[name].to_numpy(dtype=dtype) for g in groups]

    return OptionChain(
        ttms=np.array([g.ttm.iloc[0] for g in groups]), ticker=market,
        forwards=np.ones(len(groups)), discfactors=np.array([g.discount.iloc[0] for g in groups]),
        strikes_ttms=[(g.strike/g.forward_price).to_numpy() for g in groups],
        optiontypes_ttms=col("optiontype", "U1"), bid_ivs=col("bid_iv"), ask_ivs=col("ask_iv"),
        ids=np.array([str(g.ttm.iloc[0]) for g in groups]),
    )


@lru_cache(maxsize=6)
def surface(folder, market):
    """Normalise each strike by its own forward before constructing expiry groups."""
    frame = pd.read_csv(folder / "quotes.csv", float_precision="round_trip")
    q = frame.loc[frame.market == market, COLUMNS].reset_index(drop=True)
    groups = [g for _, g in q.groupby("ttm", sort=False)]
    require(len(groups) == 4 and q.ttm.is_monotonic_increasing and q.contract.is_unique,
            f"Expected four ordered maturities and unique contracts for {market}")
    require((q.forward_price > 0).all() and all(g.discount.nunique() == 1 for g in groups),
            f"Invalid forwards or expiry discounts for {market}")
    pool = _chain(market, groups)
    q["mid_iv"] = np.concatenate(pool.get_mid_vols())
    q["delta"] = np.concatenate(pool.get_chain_deltas())
    q["vega"] = np.concatenate(pool.get_chain_vegas(is_unit_ttm_vega=False))
    groups = [g for _, g in q.groupby("ttm", sort=False)]
    indices = tuple(np.flatnonzero(g.delta.abs().to_numpy() > .05) for g in groups)
    kept = [g.iloc[ix].copy() for g, ix in zip(groups, indices, strict=True)]
    require(all(len(g) and g.vega.sum() > 0 for g in kept), f"Empty selected expiry for {market}")
    weights = tuple(g.vega.to_numpy() / (4*g.vega.sum()) for g in kept)
    selected = pd.concat(kept, ignore_index=True)
    selected["weight"] = np.concatenate(weights)
    return Surface(pool, _chain(market, kept), q, selected, indices, weights,
                   [g.contract.tolist() for g in kept])
