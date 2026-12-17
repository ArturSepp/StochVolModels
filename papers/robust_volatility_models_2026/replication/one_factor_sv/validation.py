"""Repository-only cross-checks. The fit and exhibit paths never import this module."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ndtr, roots_legendre

from stochvolmodels.models.logsv.affine_expansion import (
    ExpansionOrder, func_a_ode_quadratic_terms, func_rhs,
)
from stochvolmodels.pricers.logsv_pricer import LogSVPricer
from stochvolmodels.pricers.one_factor_sv import SVMethod, resolve_transform
from stochvolmodels.tests._chebyshev_references import _evolve, analytical
from stochvolmodels.utils.mgf_pricer import get_phi_grid_size

from .study import KEYS, LOCAL, MARKETS, digest, parameters, read, require, save, settings, surface


MESHES = ((900, 144), (1800, 288))
EXACT = ("Heston", "Gaussian", "ThreeHalves")


def pde(p, name, t, phi, n, steps):
    """Finite differences in volatility or variance with implicit startup."""
    garch = name == "GARCH"
    initial = p.v0 if garch else p.sigma0
    a, b = (-6, 14) if garch else (-7, 8)
    x = initial*np.exp(np.linspace(a, b, n+1))
    if name == "ExpOU":
        drift = x*(p.kappa*(p.m-np.log(x)) + .5*p.volvol**2)
        nu, rho = p.volvol, p.rho
    elif garch:
        drift = p.kappa*(p.theta-x)
        nu, rho = p.volvol, p.rho
    else:
        drift = (p.theta-x)*(p.kappa1+p.kappa2*x)
        nu = np.hypot(p.beta, p.volvol)
        rho = p.beta/nu
    s = np.sqrt(x) if garch else x
    diffusion = nu*x
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    dt = .5*t/steps
    f = np.empty_like(phi)
    for j, z in enumerate(phi):
        mu = drift-z*rho*diffusion*s
        lo, hi = np.zeros_like(mu), np.zeros_like(mu)
        lo[1:-1] = (diffusion[1:-1]**2-right*mu[1:-1])/(left*(left+right))
        hi[1:-1] = (diffusion[1:-1]**2+left*mu[1:-1])/(right*(left+right))
        # Upwind only where central drift would produce a negative real rate.
        correction = np.maximum.reduce([np.zeros_like(left), -lo[1:-1].real*left,
                                        -hi[1:-1].real*right])
        lo[1:-1] += correction/left
        hi[1:-1] += correction/right
        hi[0] = (diffusion[0]/left[0])**2
        lo[-1] = (diffusion[-1]/right[-1])**2
        diag = .5*z*(z+1)*s*s-lo-hi
        values = _evolve(dt*lo, dt*diag, dt*hi, steps)
        f[j] = np.interp(initial, x, values)
    return f


def reference(chain, p, model, mesh=None):
    """Independent inversion with a Black control variate on the half-contour."""
    z, w = roots_legendre(72 if mesh is None else 48)
    edges = np.array([0., 1., 4., 16., 64., 256., 512., 1024., 2048.])
    half = np.diff(edges)[:, None]/2
    u = (edges[:-1, None] + half*(1+z)).ravel()
    phi = -.5+1j*u
    kernel = (half*w).ravel()/(np.pi*(u*u+.25))
    prices = []
    for t, k, cp, d in zip(chain.ttms, chain.strikes_ttms, chain.optiontypes_ttms,
                            chain.discfactors, strict=True):
        raw = analytical(p, t, phi) if mesh is None else pde(p, model, t, phi, *mesh)
        sd = .2*np.sqrt(t)
        d1 = -np.log(k)/sd+.5*sd
        black = ndtr(d1)-k*ndtr(d1-sd)
        delta = raw-np.exp(.5*sd**2*phi*(phi+1))
        call = black-k*((np.exp(np.log(k)[:, None]*phi)*delta).real @ kernel)
        prices.append(d*np.where(cp == "C", call, call+k-1))
    return prices


def contributions(p, t: float, u: float, method: str) -> np.ndarray:
    """Real terms in the log-transform of Sepp and Rakhmonov, Eqs. (4.24)–(4.25)."""
    args = func_a_ode_quadratic_terms(
        p.theta, p.kappa1, p.kappa2, p.beta, p.volvol, -0.5 + 1j*u, 0j,
        expansion_order=ExpansionOrder.SECOND,
    )
    sol = solve_ivp(func_rhs, (0, t), np.zeros(5, complex), args=args,
                    method=method, rtol=1e-11, atol=1e-13)
    if not sol.success:
        raise RuntimeError(f"{method} failed at u={u}: {sol.message}")
    return sol.y[:, -1].real * (p.sigma0 - p.theta)**np.arange(5)


def sweep(p, times, grids):
    """Check the short-end expansion before inversion on the 53 recorded nodes."""
    u = np.unique(np.r_[0:101:2., 1., 5.])
    phi = -.5+1j*u
    t = times[0]
    low, high = [resolve_transform(p, method=SVMethod.CHEBYSHEV, settings=settings(o, *g))(
        p, times, phi)[0] for o, g in zip((48, 56), grids, strict=True)]
    coarse, fine = [pde(p, "Quadratic", t, phi, *m) for m in MESHES]
    ref = (4*fine-coarse)/3
    terms = np.array([contributions(p, t, v, "DOP853") for v in u])
    log_mod = terms.sum(axis=1)
    bdf = np.array([contributions(p, t, v, "BDF").sum() for v in u])
    rows = pd.DataFrame(dict(
        u=u, chebyshev=abs(high), expansion=np.exp(log_mod), pde=abs(ref), log_expansion=log_mod,
        grid_abs_modulus_gap=abs(abs(high)-abs(low)),
        ode_rel_modulus_gap=abs(np.expm1(bdf-log_mod)),
        pde_complex_gap=abs(high-ref), **{f"real_term_{j}": v for j, v in enumerate(terms.T)},
    ))
    require(np.isfinite(rows.to_numpy()).all(), "Non-finite sweep")
    rows["crossing_u"] = np.nan
    for i in np.flatnonzero((log_mod[:-1] <= 0) & (log_mod[1:] > 0)):
        rows.loc[i+1, "crossing_u"] = brentq(
            lambda v: contributions(p, t, v, "DOP853").sum(), u[i], u[i+1],
        )
    return rows


def legacy(c, p, iv):
    """Reproduce the frozen legacy grid, retaining only complete ODE prefixes."""
    pricer = LogSVPricer()
    scaler = pricer.set_vol_scaler(option_chain=c)
    count = get_phi_grid_size(vol_scaler=scaler)
    last_error = None
    for length in range(len(c.ttms), 0, -1):
        prefix = c if length == len(c.ttms) else c.get_slices_as_chain(c, list(c.ids[:length]))
        try:
            prices = pricer.price_chain(
                prefix, p, expansion_order=ExpansionOrder.SECOND, vol_scaler=float(scaler),
                max_phi=count, is_spot_measure=True, historical_backbone_order=False,
            )
        except FloatingPointError as exc:
            if "coefficient integration failed" not in str(exc):
                raise
            last_error = str(exc)
            continue
        break
    else:
        raise ArithmeticError(f"No complete expiry: {last_error}")
    valid = []
    for k, cp, d, px in zip(prefix.strikes_ttms, prefix.optiontypes_ttms, prefix.discfactors,
                            prices, strict=True):
        lo = d*np.maximum(np.where(cp == "C", 1-k, k-1), 0.)
        hi = d*np.where(cp == "C", 1., k)
        valid.append(np.isfinite(px) & (px > lo) & (px < hi))
    premium = np.concatenate(valid)
    vols = np.concatenate(prefix.compute_model_ivols_from_chain_data(prices))
    ok = premium & np.isfinite(vols) & (vols > 0)
    gaps = 100*abs(vols[ok]-iv[:len(ok)][ok])
    return dict(expansion_unpriced=len(iv)-len(ok), expansion_completed_expiries=length,
                expansion_ode_error=last_error, expansion_invalid_premiums=int((~premium).sum()),
                expansion_failed_iv=int((premium & ~ok).sum()), expansion_valid=int(ok.sum()),
                expansion_above_005_pp=int((gaps > .05).sum()),
                expansion_max_gap_pp=float(gaps.max()) if len(gaps) else None,
                expansion_max_phi=int(count), expansion_vol_scaler=float(scaler))


def validate(folder, r, frequency):
    c = surface(folder, r["market"]).chain
    model = r["model"]
    p = parameters(model, r["physical"], r["x"])
    if model in EXACT:
        prices = reference(c, p, model)
    else:
        coarse, fine = [reference(c, p, model, mesh) for mesh in MESHES]
        prices = [(4*b-a)/3 for a, b in zip(coarse, fine, strict=True)]
    iv = np.concatenate(c.compute_model_ivols_from_chain_data(prices))
    gap = 100*np.max(abs(iv-r["iv"]))
    require(np.all(iv > 0) and gap < .005, f'{r["market"]}/{model}: {gap} pp')
    result = dict(method="analytical" if model in EXACT else "PDE", gap_pp=gap,
                  reference_iv=iv, reference_prices=np.concatenate(prices))
    if frequency and model == "Quadratic":
        rows = sweep(p, c.ttms, r["grids"])
        log = legacy(c, p, np.array(r["iv"]))
        result.update(frequency=rows, summary=dict(
            market=r["market"], days=c.ttms[0]*365, observations=len(rows),
            breaches=int((rows.log_expansion > 0).sum()), **log,
        ))
    return result


def check(folder, source, workers=8):
    """Write an independent validation folder next to a completed replay or fit."""
    start = perf_counter()
    meta = read(source / "complete.json")
    stage = meta["stage"]
    require(meta["inputs"]["quotes.csv"] == digest(folder / "quotes.csv"),
            "Validation quotes differ from the saved run")
    frequency = stage == "replay"
    fits = read(source / "fits.json")
    if stage in ("fit", "replay", "relative"):
        require(set(fits) == set(KEYS), str(source))
    else:
        require(stage in ("bounds", "loadings", "sensitivity") and fits, str(source))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = source.parent / f"{stamp}-validation-{stage}"
    out.mkdir()
    print(out, flush=True)
    results, rows, summaries = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(validate, folder, fits[k], frequency): k for k in fits}
        for future in as_completed(tasks):
            k = tasks[future]
            result = future.result()
            if "frequency" in result:
                market = fits[k]["market"]
                rows[market] = result.pop("frequency").assign(market=market)
                summaries[market] = result.pop("summary")
            results[k] = result
            print(k, result["gap_pp"], flush=True)
    if frequency:
        pd.concat([rows[m] for m in MARKETS]).to_csv(out / "frequencies.csv", index=False)
        pd.DataFrame([summaries[m] for m in MARKETS]).to_csv(out / "summary.csv", index=False)
    save(out / "references.json", results)
    save(out / "complete.json", dict(stage=stage, source=source.name, meshes=MESHES,
                                     sha256=digest(source / "fits.json"),
                                     seconds=perf_counter()-start))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--inputs", type=Path, default=LOCAL / "inputs")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    check(args.inputs, args.source, args.workers)
