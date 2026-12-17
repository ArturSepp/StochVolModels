"""Vega-weighted Chebyshev calibration on the frozen six-surface study.

Run the fit and report stages from the repository root with src on PYTHONPATH.
Use one numerical library thread per process. No market data is downloaded.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np
import pandas as pd

from stochvolmodels.pricers.chebyshev_pricer import _basis
from ..calibration_finite_variance_moment_20261216 import fit as finite
from ..calibration_finite_variance_moment_20261216.wing import contour
from ..calibration_finite_variance_moment_20261216.report import law_moments
from ..calibration_seven_chebyshev_20261216 import fit as base
from ..calibration_seven_chebyshev_20261216.exhibits import TITLE
from ..calibration_seven_chebyshev_20261216.fit import pilot, save

HERE = Path(__file__).resolve().parent
OUT = HERE / "fits.json"
BTC = HERE.parent / "calibration_btc_positive_20261216"
FILES = {"BTC Nov": BTC / "results.json", "BTC Mar": BTC / "2024-03-04/results.json"}
MARKETS = (*base.LABELS, *FILES)
ALT = "Heston original"
MODELS = ("GARCH", "Linear", "ThreeHalves", "Gaussian", "Quadratic", "ExpOU", "Heston")


@lru_cache(maxsize=6)
def load(label):
    """Restore per-quote forwards, fixed historical parameters and verified old solutions."""
    if label in FILES:
        path = FILES[label]
        data = pilot.read(path)
        q = pd.DataFrame(data["quotes"])
        old = dict(data["models"])
        if label == "BTC Mar":
            old[ALT] = old["Heston"]
            old["Heston"] = data["heston_common_initial"]
        date = data["timestamp"][:10]
        hist = data["physical"]
        assert data["history"]["end"] < date
        assert data["previous_comparison_sha256"] == pilot.digest(finite.HERE / "comparison.csv")
    else:
        path = finite.HERE / "quotes.csv"
        all_q = pd.read_csv(path, float_precision="round_trip")
        q = all_q[all_q.market == label].reset_index(drop=True)
        old = {name: pilot.read(finite.output(label, name)) for name in MODELS}
        date, hist = old["Heston"]["date"], old["Heston"]["physical"]
        for name, r in old.items():
            assert r["market"] == label and r["date"] == date and r["physical"] == hist
            np.testing.assert_allclose(q[name+"_iv"], pilot.flat(r["final"]["ivols"]),
                                       atol=1e-13, rtol=0)
    groups = [g for _, g in q.groupby("ttm", sort=False)]
    assert len(groups) == 4 and q.contract.is_unique and q.ttm.is_monotonic_increasing
    assert (q.ask_iv >= q.bid_iv).all() and q.bid_iv.min() > 0
    c = pilot.OptionChain(
        ttms=np.array([g.ttm.iloc[0] for g in groups]), forwards=np.ones(4),
        strikes_ttms=[(g.strike/g.forward_price).to_numpy(float) for g in groups],
        optiontypes_ttms=[g.optiontype.to_numpy(dtype="U1") for g in groups],
        ids=np.array([str(i) for i in range(4)]), ticker=label,
        discfactors=np.array([g.discount.iloc[0] for g in groups]),
        bid_ivs=[g.bid_iv.to_numpy(float) for g in groups],
        ask_ivs=[g.ask_iv.to_numpy(float) for g in groups])
    mid = pilot.flat(c.get_mid_vols())
    np.testing.assert_allclose(q.mid_iv, mid, atol=1e-13, rtol=0)
    vegas = c.get_chain_vegas(is_unit_ttm_vega=False)
    weights = pilot.flat(.25*v/v.sum() for v in vegas)
    assert np.isfinite(weights).all() and weights.min() > 0
    # Independent formula using unit-forward Black vega. Discount cancels per expiry.
    for g, v in zip(groups, vegas, strict=True):
        assert g.discount.nunique() == 1
        z = g.mid_iv.to_numpy()*np.sqrt(g.ttm.to_numpy())
        d1 = np.log((g.forward_price/g.strike).to_numpy())/z + .5*z
        raw = np.sqrt(g.ttm.to_numpy()/(2*np.pi))*np.exp(-.5*d1**2)
        np.testing.assert_allclose(raw, v, atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(weights[g.index].sum(), .25)
        np.testing.assert_allclose(g.weight, .25/len(g))
    case = SimpleNamespace(label=label, date=date, beta_start=1.)
    s = pilot.Surface(case, c, groups, hist, {"source": pilot.digest(path)},
                      {}, {}, weights, mid)
    for item in old.values():
        assert item["status"] == "validated" and item["margin"] == finite.MAIN
        iv = pilot.flat(item["final"]["ivols"])
        np.testing.assert_allclose(100*np.sqrt(q.weight @ (iv-mid)**2),
                                   item["final"]["rmse_pp"], atol=1e-10, rtol=0.)
        assert ((q.bid_iv <= iv) & (iv <= q.ask_iv)).sum() == item["final"]["inside_count"]
    return s, old


def score(s, iv):
    """Same vega weights for the calibration loss, relative error and coverage."""
    bid, ask = pilot.flat(s.chain.bid_ivs), pilot.flat(s.chain.ask_ivs)
    hits = (iv >= bid) & (iv <= ask)
    e = iv - s.mid
    w = s.weights
    assert np.all(np.isfinite(iv) & (iv > 0))
    return dict(rmse_pp=100*np.sqrt(w @ e**2), relative_pct=100*np.sqrt(w @ (e/s.mid)**2),
                coverage_pct=100*(w @ hits), inside=int(hits.sum()), quotes=len(iv),
                unweighted_coverage_pct=100*hits.mean())


def tail_spectral(p, name, times, k, n, width, tilt, order):
    """Damped call transform on a bounded state interval, following the GARCH check.

    In log variance for 3/2 write F=exp(tilt*g)U.
    Choose g' to cancel the real mixed derivative. The initial factor has g(0)=0.
    Check sensitivity to domain and tilt separately from the independent reference.
    """
    q, weights = contour(tilt, order)
    y, d1, d2, *_ = _basis(n, width, 0., True)
    assert name == "ThreeHalves"
    nu, rho = p.volvol, p.rho
    v = p.v0*np.exp(y)
    b = p.a-(p.c+.5*nu**2)*v
    cov = rho*nu*v
    gp, g = -rho/nu, -rho*y/nu
    correction = gp*b
    generator = .5*nu**2*v[:, None]*d2+b[:, None]*d1
    init = np.exp(-tilt*g)
    potential = (.5*q*(q-1)-(q*tilt-.5*tilt**2)*rho**2)[:, None]*v
    potential += tilt*correction
    vals = []
    j = np.arange(n+1)
    with np.errstate(over="raise", invalid="raise"):
        for i in range(0, len(q), 32):
            batch = generator+1j*q.imag[i:i+32, None, None]*cov[:, None]*d1
            batch[:, j, j] += potential[i:i+32]
            ev, u = np.linalg.eig(batch)
            rhs = np.broadcast_to(init[None, :, None], (len(batch), n+1, 1))
            co = u[:, n//2, :]*np.linalg.solve(u, rhs)[:, :, 0]
            vals.append((np.exp(times[:, None, None]*ev)*co).sum(axis=2))
        integrand = np.exp((1-q)*np.log(k[:, None]))*np.concatenate(vals, axis=1)/(q*(q-1))
    return integrand.real@weights


def conditional(p, t, strike, path):
    """Integrate out independent stock noise given the volatility Brownian motion.

    Linear drift admits an integrating factor. The SDE expresses the correlated
    stock increment through sigma(T) and integrated volatility. Trapezoidal time
    integration and scrambled Sobol bridges are refined on separate samples.
    """
    from scipy.special import ndtr

    dt = t/(path.shape[1]-1)
    nu2 = p.beta**2+p.volvol**2
    f = np.exp(np.sqrt(nu2*t)*path-(p.kappa1+.5*nu2)*np.linspace(0, t, path.shape[1]))
    a = 1/f
    v = f[:, 1:]*(p.sigma0+.5*p.kappa1*p.theta*dt*np.cumsum(a[:, :-1]+a[:, 1:], axis=1))
    i1 = dt*(v.sum(axis=1)+.5*(p.sigma0-v[:, -1]))
    i2 = dt*((v**2).sum(axis=1)+.5*(p.sigma0**2-v[:, -1]**2))
    m = p.beta/nu2*(v[:, -1]-p.sigma0-p.kappa1*(p.theta*t-i1))-.5*i2
    sd = p.volvol*np.sqrt(i2/nu2)
    d = (m-np.log(strike))/sd
    return np.exp(m+.5*sd*sd)*ndtr(d+sd)-strike*ndtr(d)


@lru_cache(maxsize=1)
def bridge(n, power, seed):
    """Sobol Brownian bridge on the unit interval."""
    from scipy.special import ndtri
    from scipy.stats import qmc

    z = ndtri(qmc.Sobol(n, scramble=True, seed=seed).random_base2(power))
    path = np.zeros((len(z), n+1))
    path[:, n] = z[:, 0]
    j = 1
    while j < n:
        h = n//(2*j)
        path[:, h::2*h] = (.5*(path[:, 0:-1:2*h]+path[:, 2*h::2*h])
                           + np.sqrt(.5*h/n)*z[:, j:2*j])
        j *= 2
    return path


def rare_calls(c, p, px, mode):
    """Importance-sample the three SPXW linear LogSV calls lost to cancellation.

    Proposal drifts approximated from the dominant conditional paths on eight
    coarse increments. The likelihood ratio removes the full shift. The reference
    uses a different proposal, independent scrambles and twice the time resolution.
    """
    settings = {"search": (128, 14, 2, 1200), "check": (128, 14, 5, 1300),
                "final": (256, 14, 8, 1400), "pde": (512, 13, 16, 1500)}
    n, power, runs, seed = settings[mode]
    shifts = np.array([[2.23, 1.8, .92, -.25, -1.35, -2.11, -2.58, -2.91],
                       [2.05, 2.19, 1.89, .85, -.59, -1.57, -1.99, -2.22],
                       [.85, .98, .58, -.22, -.84, -1.13, -1.37, -1.86]])
    if mode == "pde":
        shifts *= .93
    total = np.zeros(3)
    for j in range(runs):
        path = bridge(n, power, seed+j)
        increments = np.sqrt(8)*np.diff(path[:, ::n//8], axis=1)
        for i, drift in enumerate(shifts):
            assert c.optiontypes_ttms[i][-1] == "C"
            shift = np.interp(np.linspace(0., 8., n+1), np.arange(9),
                              np.r_[0., drift.cumsum()/np.sqrt(8)])
            lr = np.exp(-increments @ drift-.5*drift @ drift)
            price = conditional(p, c.ttms[i], c.strikes_ttms[i][-1], path+shift)
            total[i] += np.mean(lr*price)/runs
    for i, v in enumerate(total):
        px[i][-1] = v*c.discfactors[i]


def tail_prices(c, p, name, px, mode):
    """Keep all quotes, including far SPXW calls below 1e-11 per forward."""
    if name == "GARCH":
        finite.damped_calls(c, p, px, mode)
        return
    if name == "Linear":
        rare_calls(c, p, px, mode)
        return
    count = 3
    k = np.array([strikes[-1] for strikes in c.strikes_ttms[:count]])
    times = c.ttms[:count]
    assert all(kind[-1] == "C" for kind in c.optiontypes_ttms[:count])
    if mode == "pde":
        # Independent analytical solution on a separate contour.
        q, w = contour(32., 36)
        vals = [np.real(np.exp((1-q)*np.log(strike)) @
                        (w*finite.ref.analytical(p, t, -q)/(q*(q-1))))
                for t, strike in zip(times, k)]
    else:
        cfg = {"search": (72, 2.35, 105., 26), "check": (86, 2.6, 98., 30),
               "final": (100, 2.75, 102., 34)}
        vals = tail_spectral(p, name, times, k, *cfg[mode])
    for i, value in enumerate(vals):
        px[i][-1] = value*c.discfactors[i]


class TailObjective(base.Objective):
    """Use the same wing treatment during the final optimisation and verification."""

    def evaluate(self, x):
        p = base.params(self.s, self.name, x)
        c = self.s.chain
        f = base.chebyshev_transform(p, c.ttms, self.phi,
                                     grid=base.ChebyshevGrid(self.n, self.width))
        px = [d*(b-(a@g).real) for d, b, a, g in zip(
            c.discfactors, self.black, self.rows, f-self.control, strict=True)]
        tail_prices(c, p, self.name, px, "search")
        return base.invert(c, px)


def polish(s, name, run, lo, hi):
    """Optimise the full vector with resolved calls after the initial Lewis search."""
    from scipy.optimize import least_squares

    t = perf_counter()
    obj = TailObjective(s, name, run["degree"], run["order"], run["width"])
    if name in finite.ACTIVE:
        lo, hi = finite.domain(s, name, finite.MAIN)
    y = finite.encode(name, run["x"])
    res = least_squares(lambda z: obj(finite.decode(name, z)), np.clip(y, lo, hi),
                        bounds=(lo, hi), max_nfev=65, **base.SOLVER)
    x = finite.decode(name, res.x)
    return dict(stage="damped", success=bool(res.success and np.linalg.norm(res.fun) < 100),
                x0=run["x"], x=x, degree=obj.n, order=run["order"], width=obj.width,
                rmse_pp=np.linalg.norm(res.fun), calls=obj.calls, rejected=obj.rejected,
                message=res.message, nfev=res.nfev, wall_s=perf_counter()-t)


def verify(s, name, x, last, grids, wing):
    """Compare every strike with two larger grids and an independent analytical or PDE price."""
    start = perf_counter()
    p = base.params(s, name, x)
    objective = TailObjective if wing else base.Objective
    opt = objective(s, name, last["degree"], last["order"], last["width"]).evaluate(x)
    np.testing.assert_allclose(score(s, opt)["rmse_pp"], last["rmse_pp"], atol=2e-8)
    tests = []
    for i, (n, width) in enumerate(grids):
        grid = base.ChebyshevGrid(n, width)
        px = base.ChebyshevPricer(grid, spatial_tol=None).price_chain(s.chain, p)
        if wing:
            tail_prices(s.chain, p, name, px, "final" if i else "check")
        base.check_shape(s, px)
        tests.append(base.invert(s.chain, px))
    iv = tests[-1]
    if name in ("Heston", "Gaussian", "ThreeHalves"):
        independent = finite.ref.price(s, p, name)
        method = "Analytical"
    else:
        coarse = finite.ref.price(s, p, name, (900, 144))
        fine = finite.ref.price(s, p, name, (1800, 288))
        independent = [(4*b-a)/3 for a, b in zip(coarse, fine, strict=True)]
        method = "PDE"
    if wing:
        if name == "Linear":
            method = "PDE and independent conditional Sobol for 3 calls"
        tail_prices(s.chain, p, name, independent, "pde")
    base.check_shape(s, independent)
    ref = base.invert(s.chain, independent)
    gaps = [float(100*np.max(abs(iv-v))) for v in (opt, tests[0], ref)]
    return dict(iv=iv, prices=pilot.flat(px), reference_iv=ref, method=method, grids=grids,
                optimizer_gap_pp=gaps[0], grid_gap_pp=gaps[1], reference_gap_pp=gaps[2],
                max_gap_pp=max(gaps), check_s=perf_counter()-start, **score(s, iv))


def calibrate(label, key, retry=None):
    """Warm-start from each archived optimum and use its original parameter bounds."""
    s, prior = load(label)
    old = prior[key]
    name = old["model"]
    assert name == ("Heston" if key == ALT else key)
    x0 = old["x"] if retry is None else retry["x"]
    lo, hi = np.array(old["bounds"])
    pilot.invert(s.chain, [np.full(len(g), .05) for g in s.groups])
    last = old["runs"][-1]
    n, order, width = last["degree"], last["order"], last.get("width")
    wing = label == "SPXW" and name == "GARCH"
    grids = None
    if label == "SPXW" and name == "Linear":
        grids = old["grids"]
    if wing:
        grids = old["grids"]
    if name == "ThreeHalves" and label not in FILES:
        n, width, grids = 98, 8.6, [(112, 9.), (136, 10.)]
    if label == "GLD" and name == "ThreeHalves":
        n, width, grids = 92, 8.35, old["grids"]
    if retry is not None:
        n, order = max(102, n+14), 54
        grids = [(120, width*1.06), (144, width*1.19)] if width else None
    if name in (*finite.ACTIVE, "ExpOU"):
        run = finite.solve(s, name, finite.MAIN, "spxw-polish" if wing else "vega",
                           finite.encode(name, x0), n, order, width, 66)
    else:
        run = base.stage(s, name, "vega", np.array(x0), n, order, 66, width, (lo, hi))
    if not run["success"]:
        raise ArithmeticError((label, name, run))
    runs = (retry["runs"] if retry else [])+[run]
    if label == "SPXW" and name in ("Linear", "ThreeHalves"):
        wing = True
        run = polish(s, name, run, lo, hi)
        assert run["success"], run
        runs.append(run)
        print("Damped", name, run["x"], run["rmse_pp"], flush=True)
    x = run["x"]
    assert np.all(x >= lo-1e-12) and np.all(x <= hi+1e-12)
    p = base.params(s, name, x)
    base.factor_width(p)
    usage = finite.usage(p, name)
    assert usage is None or usage <= 1-finite.MAIN+1e-12
    ev, ev2 = finite.moments(p, name)
    assert np.isfinite(ev2) and ev2 >= ev*ev > 0
    np.testing.assert_allclose(law_moments(p, name), [ev, ev2], rtol=1e-8, atol=1e-13)
    if grids is None:
        grids = [(k, width*f if width else base.grid_for(p, name, k, f).width)
                 for k, f in ((100, 1.05), (128, 1.23))]
    check = verify(s, name, x, run, grids, wing)
    baseline = score(s, pilot.flat(old["final"]["ivols"]))
    ok = (check["max_gap_pp"] < finite.TOL and check["rmse_pp"] <= baseline["rmse_pp"]+1e-5)
    active = [k+side for k, a, b in zip(old["fields"], (x-lo)/(hi-lo), (hi-x)/(hi-lo))
              for side, d in ((" min", a), (" max", b)) if d < 1e-4]
    if usage is not None and 1-finite.MAIN-usage < 1e-6:
        active.append("moment")
    print(label, key, "passed" if ok else "review", "loss", baseline["rmse_pp"],
          check["rmse_pp"], "gap", check["max_gap_pp"], flush=True)
    return dict(status="validated" if ok else "review", market=label, date=s.case.date,
                key=key, x=x, model=name, old_x=old["x"], baseline=baseline, active=active,
                parameters={k: v for k, v in asdict(p).items() if v is not None},
                physical=s.hist, bounds=old["bounds"], usage=usage, mean_variance=ev,
                second_moment=ev2, runs=runs,
                source=s.hashes, **check)


def tasks():
    for name in (*MODELS, ALT):
        for label in MARKETS:
            if name != ALT or label == "BTC Mar":
                yield label, name


def fit(workers, only=None):
    digest = pilot.digest(OUT) if OUT.exists() else None
    data = pilot.read(OUT) if digest else dict(
        environment=pilot.environment(), main_margin=finite.MAIN, solver=base.SOLVER, fits={},
        weighting="Actual-maturity market Black vega normalized per expiry, four equal expiries."
    )
    fits = data["fits"]
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for label, key in tasks():
            if only and only != key:
                continue
            code = label+"/"+key
            prior = fits.get(code)
            if prior and prior["status"] == "validated":
                continue
            futures[pool.submit(calibrate, label, key, prior)] = code
        for future in as_completed(futures):
            code = futures[future]
            try:
                fits[code] = future.result()
            except Exception:
                traceback.print_exc()
                failed.append(code)
                continue
            if fits[code]["status"] != "validated":
                failed.append(code)
            assert (pilot.digest(OUT) if OUT.exists() else None) == digest
            save(OUT, data)
            digest = pilot.digest(OUT)
    if failed:
        raise ArithmeticError(failed)


def independent(s, prices, expected):
    """Invert saved discounted unit-forward prices with a separate Black bisection."""
    from scipy.special import ndtr

    q = pd.concat(s.groups, ignore_index=True)
    k = (q.strike/q.forward_price).to_numpy()
    t = np.sqrt(q.ttm.to_numpy())
    side = np.where(q.optiontype == "C", 1., -1.)
    target = np.asarray(prices)/q.discount.to_numpy()
    a, b = np.full_like(k, 1.e-10), np.full_like(k, 5.)
    for _ in range(58):
        vol = .5*(a+b)
        z = vol*t
        d = -np.log(k)/z + .5*z
        price = side*(ndtr(side*d)-k*ndtr(side*(d-z)))
        a, b = np.where(price < target, vol, a), np.where(price < target, b, vol)
    np.testing.assert_allclose(vol, expected, atol=1e-9, rtol=0.)
    # Compute by expiry using vega from a finite difference of the Black call.
    mid = ((q.bid_iv+q.ask_iv)/2).to_numpy()

    def calls(iv):
        z = iv*t
        d = -np.log(k)/z + .5*z
        return ndtr(d)-k*ndtr(d-z)

    delta = 1e-6
    vegas = (calls(mid+delta)-calls(mid-delta))/(2*delta)
    good = (q.bid_iv.to_numpy() <= vol) & (vol <= q.ask_iv.to_numpy())
    mse = []
    for _, g in q.groupby("ttm"):
        i = g.index.to_numpy()
        mse.append(np.average(np.stack(((vol[i]-mid[i])**2, (vol[i]/mid[i]-1)**2,
                                        good[i])), axis=1, weights=vegas[i]))
    x, y, cover = np.mean(mse, axis=0)
    return 100*np.sqrt(x), 100*np.sqrt(y), 100*cover, good.sum()


def tables(data):
    """Separate rescoring of the old fits from recalibration under identical weights."""
    from ..calibration_seven_chebyshev_20261216.exhibits import comparable

    records = []
    for label, key in tasks():
        s, prior = load(label)
        old = prior[key]
        r = data["fits"][label+"/"+key]
        assert r["status"] == "validated" and r["max_gap_pp"] < finite.TOL
        assert r["source"] == s.hashes and r["old_x"] == old["x"] and r["physical"] == s.hist
        assert r["bounds"] == old["bounds"] and r["model"] == old["model"]
        p = base.params(s, r["model"], r["x"])
        base.factor_width(p)
        usage = finite.usage(p, r["model"])
        assert usage is None or usage <= 1-finite.MAIN+1e-12
        np.testing.assert_allclose(law_moments(p, r["model"]),
                                   [r["mean_variance"], r["second_moment"]], rtol=1e-8)
        new = score(s, np.asarray(r["iv"]))
        prev = score(s, pilot.flat(old["final"]["ivols"]))
        for k in new:
            np.testing.assert_allclose([new[k], prev[k]], [r[k], r["baseline"][k]], atol=1e-11)
        for stats, px, iv in [(new, r["prices"], r["iv"]),
                              (prev, pilot.flat(old["final"]["prices"]),
                               pilot.flat(old["final"]["ivols"]))]:
            check = independent(s, px, iv)
            np.testing.assert_allclose(check, [stats["rmse_pp"], stats["relative_pct"],
                                               stats["coverage_pct"], stats["inside"]],
                                       atol=1e-6, rtol=0.)
        assert new["rmse_pp"] <= prev["rmse_pp"] + 1e-5
        ref = score(s, np.asarray(r["reference_iv"]))
        common = dict(surface=label, date=s.case.date, model=TITLE[r["model"]],
                      march_cap="original" if key == ALT else "common",
                      expiries=len(s.groups), **new)
        records.append(dict(
            **common, **comparable(r["model"], r["x"]), **r["parameters"],
            active=", ".join(r["active"]), method=r["method"],
            max_ref_iv_gap_pp=r["reference_gap_pp"], reference_rrmse_pct=ref["relative_pct"],
            reference_coverage_pct=ref["coverage_pct"],
            refit_seconds=sum(x["wall_s"] for x in r["runs"]),
            old_fit_vega_rmse_pp=prev["rmse_pp"], old_fit_vega_relative_pct=prev["relative_pct"],
            old_fit_vega_coverage_pct=prev["coverage_pct"],
            old_fit_equal_strike_rmse_pp=old["final"]["rmse_pp"],
            old_fit_equal_strike_relative_pct=100*np.sqrt(
                np.dot(np.concatenate([g.weight.to_numpy() for g in s.groups]),
                       (pilot.flat(old["final"]["ivols"])/s.mid-1)**2)),
            old_fit_inside=prev["inside"], old_fit_raw_coverage_pct=prev["unweighted_coverage_pct"]
        ))
    all_rows = pd.DataFrame(records)
    by_surface, ranking = [], []
    metrics = {"rmse_pp": True, "relative_pct": True, "coverage_pct": False,
               "unweighted_coverage_pct": False}
    for cap in ("common", "original"):
        special = (all_rows.surface == "BTC Mar") & (all_rows.model == "Heston")
        sample = all_rows[~special | (all_rows.march_cap == cap)].copy()
        sample["march_cap"] = cap
        assert len(sample) == 42 and not sample.duplicated(["model", "surface"]).any()
        for metric, lower in metrics.items():
            sample[metric+"_rank"] = sample.groupby("surface")[metric].rank(
                method="min", ascending=lower).astype(int)
        totals = sample.groupby("model")[["quotes", "inside", "old_fit_inside"]].sum()
        assert totals.quotes.eq(509).all()
        cols = [*metrics, "old_fit_vega_rmse_pp", "old_fit_vega_relative_pct",
                "old_fit_vega_coverage_pct", "old_fit_equal_strike_rmse_pp",
                "old_fit_equal_strike_relative_pct", "old_fit_raw_coverage_pct",
                "reference_rrmse_pct", "reference_coverage_pct"]
        overall = sample.groupby("model")[cols].mean().join(totals)
        overall.insert(0, "march_cap", cap)
        overall["pooled_coverage_pct"] = 100*overall.inside/overall.quotes
        for metric, lower in {**metrics, "pooled_coverage_pct": False,
                              "old_fit_vega_relative_pct": True,
                              "old_fit_vega_coverage_pct": False}.items():
            overall[metric+"_rank"] = overall[metric].rank(
                method="min", ascending=lower).astype(int)
        for metric in ("relative_pct", "coverage_pct"):
            winners = sample[sample[metric+"_rank"] == 1].groupby("model").size()
            overall[metric+"_wins"] = winners.reindex(overall.index, fill_value=0)
        by_surface.append(sample.sort_values(["surface", "relative_pct"]))
        ranking.append(overall.sort_values("relative_pct").reset_index())
    return pd.concat(by_surface, ignore_index=True), pd.concat(ranking, ignore_index=True)


def draw(rows, ranking):
    """Two panels share the relative-error ordering to make changes in rank visible."""
    import matplotlib.pyplot as plt

    df = rows.loc[rows.march_cap == "common"]
    ranks = ranking.loc[ranking.march_cap == "common"].set_index("model")
    fig = plt.figure(figsize=(13.8, 10.7), facecolor="white")
    ink, mute = "#163146", "#47657a"
    fig.text(.039, .946, "Comparing seven volatility models across six option surfaces",
             fontsize=20, color=ink, weight="bold")
    fig.text(.039, .906, "509 quotes across 24 expiries    /    Market Black vega within each "
             "expiry    /    Equal weights across expiries and surfaces", color=mute, fontsize=11)
    counts = df.groupby("surface").quotes.first()
    labels = ["SPXW", "GLD", "TLT", "TLT+", "BTC Nov ’23", "BTC Mar ’24"]
    for y, field, title, decimals, accent in [
            (.553, "relative_pct", "Relative IV RMSE (%)   ·   lower is better", 2, "#076d67"),
            (.142, "coverage_pct", "Bid–ask coverage by vega (%)   ·   higher is better",
             1, "#295b9a")]:
        fig.text(.039, y+.292, title, color=ink, fontsize=13, weight="bold")
        ax = fig.add_axes([.18, y, .795, .248])
        ax.set(xlim=(0, 8), ylim=(7, 0))
        ax.set_axis_off()
        mat = df.pivot(index="model", columns="surface", values=field)
        mat = mat.loc[ranks.index, list(MARKETS)].assign(Mean=ranks[field])
        for j, name in enumerate([*labels, "Mean", "Rank"]):
            ax.text(j+.5, -.45, name, color=ink, fontsize=10.5, weight="bold",
                    ha="center", va="center")
        for i, (model, row) in enumerate(mat.iterrows()):
            bg = "#eef3f6" if i % 2 == 0 else "#f8fafb"
            ax.text(-.12, i+.5, model, color=ink, fontsize=11, ha="right", va="center")
            for j, value in enumerate(row):
                col = mat.iloc[:, j]
                best = value == (col.min() if field == "relative_pct" else col.max())
                color = accent if best else ("#dfe9f0" if j == 6 else bg)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=color, ec="white"))
                ax.text(j+.5, i+.5, f"{value:.{decimals}f}", ha="center", va="center",
                        color="white" if best else ink, fontsize=10.8,
                        weight="bold" if best or j == 6 else "normal")
            rank = ranks.loc[model, field+"_rank"]
            ax.text(7.5, i+.5, f"{rank}", color=accent, ha="center", va="center",
                    fontsize=11.8, weight="bold")
    counts_line = "   ·   ".join(f"{n} {counts[m]}" for n, m in zip(labels, MARKETS))
    fig.text(.039, .093, "Quotes per surface     "+counts_line, fontsize=10.2, color=mute)
    fig.text(.039, .060, "Shading marks each column leader. Coverage is the share of total "
             "normalized vega inside the quoted IV spread.", fontsize=10.2, color=mute)
    fig.text(.039, .032, "The March BTC Heston fit uses the common 80% initial volatility "
             "ceiling. The tables also report the original 70.71% ceiling.", color=mute,
             fontsize=10.2)
    fig.savefig(HERE / "comparison.png", dpi=150)
    plt.close(fig)


def report():
    data = pilot.read(OUT)
    assert set(data["fits"]) == {m+"/"+n for m, n in tasks()}
    surface, ranks = tables(data)
    surface.to_csv(HERE / "surface_metrics.csv", index=False)
    ranks.to_csv(HERE / "model_rankings.csv", index=False)
    draw(surface, ranks)
    print(ranks[["march_cap", "model", "rmse_pp", "relative_pct", "coverage_pct", "inside",
                 "relative_pct_rank", "coverage_pct_rank"]].round(5).to_string(index=False))


class Locals(Enum):
    FIT = auto()
    REPORT = auto()


def run_local(local=Locals.FIT, workers=8, only=None):
    if local == Locals.FIT:
        fit(workers, only)
    elif local == Locals.REPORT:
        report()
    else:
        raise ValueError(local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--model", choices=(*MODELS, ALT))
    cli.add_argument("--stage", choices=("fit", "report"), default="fit")
    args = cli.parse_args()
    run_local(Locals[args.stage.upper()], args.workers, args.model)
