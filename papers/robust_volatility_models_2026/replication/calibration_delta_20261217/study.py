"""Reprice and calibrate the six vega-weighted surfaces above five market deltas.

Run from the repository root with src on PYTHONPATH. Restrict numerical libraries
to one thread per worker. Prior fits provide starting points only.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr

from ..calibration_vega_20261216 import study as previous
from ..calibration_vega_20261216.study import base, finite, pilot, save, score, law_moments

HERE = Path(__file__).resolve().parent
OUT = HERE / "fits.json"
DELTA_MIN = 0.05
MARKETS = previous.MARKETS
ALT = previous.ALT


@lru_cache(maxsize=6)
def load(label):
    """Filter once at the original market midpoint, then renormalise within expiry."""
    original, _ = previous.load(label)
    q = pd.concat(original.groups, ignore_index=True)
    k = q.strike.to_numpy()/q.forward_price.to_numpy()
    t = q.ttm.to_numpy()
    sd = q.mid_iv.to_numpy()*np.sqrt(t)
    d1 = -np.log(k)/sd + sd/2
    q["delta"] = ndtr(d1) - (q.optiontype == "P").to_numpy(dtype=float)
    q["vega"] = np.sqrt(t/(2*np.pi))*np.exp(-.5*d1**2)
    selected = q.loc[q.delta.abs() > DELTA_MIN].reset_index(drop=True)
    selected["weight"] = .25*selected.vega/selected.groupby("ttm").vega.transform("sum")
    groups = [g for _, g in selected.groupby("ttm", sort=False)]
    assert len(groups) == 4 and all(len(g) >= 3 for g in groups)
    c = pilot.OptionChain(
        ttms=np.array([g.ttm.iloc[0] for g in groups]), forwards=np.ones(4),
        strikes_ttms=[(g.strike/g.forward_price).to_numpy() for g in groups],
        optiontypes_ttms=[g.optiontype.to_numpy(dtype="U1") for g in groups],
        ids=original.chain.ids, ticker=label, discfactors=original.chain.discfactors,
        bid_ivs=[g.bid_iv.to_numpy() for g in groups],
        ask_ivs=[g.ask_iv.to_numpy() for g in groups])
    np.testing.assert_array_equal(c.ttms, original.chain.ttms)
    v = c.get_chain_vegas(is_unit_ttm_vega=False)
    weights = selected.weight.to_numpy()
    np.testing.assert_allclose(weights, pilot.flat(.25*a/a.sum() for a in v), atol=1e-13)
    hashes = dict(**original.hashes, delta_min=DELTA_MIN, warm_start=pilot.digest(previous.OUT))
    return pilot.Surface(original.case, c, groups, original.hist, hashes, {}, {},
                         weights, selected.mid_iv.to_numpy())


def capped(c, p, grid, order=44):
    """IJTAF Sec. 5, capped payoff under Q in units of contract forward."""
    phi, weights = base.nodes(order)
    transform = base.chebyshev_transform(p, c.ttms, phi, grid=grid)
    prices = []
    for k, kind, d, f in zip(c.strikes_ttms, c.optiontypes_ttms, c.discfactors,
                             transform, strict=True):
        x_star = -np.log(k)
        cap = k*(np.exp(-x_star[:, None]*phi) @ (weights*f)).real
        prices.append(d*(np.where(kind == "C", 1., k)-cap))
    return prices


def calibrate(label, key, retry=False):
    """Use identical data, delta convention, payoff and error scaling across models."""
    s = load(label)
    old = pilot.read(previous.OUT)["fits"][label+"/"+key]
    assert old["market"] == label and old["physical"] == s.hist and old["status"] == "validated"
    name, start = old["model"], np.array(old["x"])
    lo, hi = np.array(old["bounds"])
    native = name not in (*finite.ACTIVE, "ExpOU")
    if not native:
        lo, hi = finite.domain(s, name, finite.MAIN)
    x0 = start if native else finite.encode(name, start)
    n, width = old["runs"][-1]["degree"], old["runs"][-1]["width"]
    grids = old["grids"]
    if retry:
        n, width = grids[0]
        grids = [grids[1], [grids[1][0]+24, grids[1][1]*1.05]]
    order = 52 if retry else 44
    scale = 100*np.sqrt(s.weights)

    def evaluate(x):
        p = base.params(s, name, x)
        grid = base.ChebyshevGrid(n, width) if width else base.grid_for(p, name, n)
        return base.invert(s.chain, capped(s.chain, p, grid, order))

    def residual(y):
        try:
            return scale*(evaluate(y if native else finite.decode(name, y))-s.mid)
        except base.ERRORS:
            return np.full_like(scale, 1000.)

    begin = perf_counter()
    opt = least_squares(residual, np.clip(x0, lo, hi), bounds=(lo, hi),
                        max_nfev=100, **base.SOLVER)
    elapsed = perf_counter()-begin
    if not opt.success or np.linalg.norm(opt.fun) >= 100:
        raise ArithmeticError((label, key, opt.message, np.linalg.norm(opt.fun)))
    x = opt.x if native else finite.decode(name, opt.x)
    p = base.params(s, name, x)
    lower, upper = np.array(old["bounds"])
    assert np.all(x >= lower-1e-10) and np.all(x <= upper+1e-10)
    base.factor_width(p)
    usage = finite.usage(p, name)
    assert usage is None or usage <= 1-finite.MAIN+1e-12
    moments = finite.moments(p, name)
    assert np.isfinite(moments).all()
    np.testing.assert_allclose(law_moments(p, name), moments, rtol=1e-8)
    tests = []
    for g, quadrature in zip(grids, (48, 56), strict=True):
        px = capped(s.chain, p, base.ChebyshevGrid(*g), quadrature)
        base.check_shape(s, px)
        tests.append(base.invert(s.chain, px))
    iv = tests[-1]
    if name in ("Heston", "Gaussian", "ThreeHalves"):
        independent = finite.ref.price(s, p, name)
        method = "Analytical"
    else:
        a, b = [finite.ref.price(s, p, name, m) for m in ((900, 144), (1800, 288))]
        independent = [(4*y-z)/3 for z, y in zip(a, b, strict=True)]
        method = "PDE"
    base.check_shape(s, independent)
    ref = base.invert(s.chain, independent)
    gaps = [float(100*np.max(abs(iv-v))) for v in (evaluate(x), tests[0], ref)]
    result = score(s, iv)
    if max(gaps) >= finite.TOL:
        raise ArithmeticError((label, key, "IV gaps", gaps))
    print(label, key, "RMSE", result["rmse_pp"], "gaps", gaps,
          "seconds", round(elapsed, 2), flush=True)
    return dict(status="validated", market=label, date=s.case.date, key=key, model=name,
                x=x, parameters={k: v for k, v in asdict(p).items() if v is not None},
                physical=s.hist, bounds=old["bounds"], usage=usage, moments=moments,
                source=s.hashes, iv=iv, prices=pilot.flat(px), method=method, grids=grids,
                reference_iv=ref, optimizer_gap_pp=gaps[0], grid_gap_pp=gaps[1],
                reference_gap_pp=gaps[2], optimizer_s=elapsed, nfev=opt.nfev,
                degree=n, width=width, order=order, **result)


def fit(workers):
    """Write results only from the parent process and resume verified entries."""
    digest = pilot.digest(OUT) if OUT.exists() else None
    data = pilot.read(OUT) if digest else dict(
        environment=pilot.environment(), main_margin=finite.MAIN, solver=base.SOLVER, fits={},
        delta_min=DELTA_MIN, weighting="Market vega within each equally weighted expiry.")
    assert data["delta_min"] == DELTA_MIN
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        jobs = sorted(previous.tasks(), key=lambda z: z[1] != "Quadratic")
        for label, key in jobs:
            code = label+"/"+key
            if code in data["fits"]:
                assert data["fits"][code]["source"] == load(label).hashes
                continue
            pending[pool.submit(calibrate, label, key)] = (label, key)
        for task in as_completed(pending):
            label, key = pending[task]
            try:
                r = task.result()
            except Exception:
                traceback.print_exc()
                failed.append((label, key))
                continue
            data["fits"][label+"/"+key] = r
            assert (pilot.digest(OUT) if OUT.exists() else None) == digest
            save(OUT, data)
            digest = pilot.digest(OUT)
    for label, key in failed:
        r = calibrate(label, key, retry=True)
        data["fits"][label+"/"+key] = r
        assert pilot.digest(OUT) == digest
        save(OUT, data)
        digest = pilot.digest(OUT)


class Locals(Enum):
    FIT = auto()


def run_local(local=Locals.FIT, workers=8):
    if local != Locals.FIT:
        raise ValueError(local)
    fit(workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    run_local(workers=cli.parse_args().workers)
