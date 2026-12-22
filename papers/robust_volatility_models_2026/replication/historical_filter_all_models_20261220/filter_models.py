"""Historical estimation for the seven diffusions in Section 3. See REPORT.md for usage."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.integrate import cumulative_simpson
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import hyp1f1, logsumexp, ndtr

from stochvolmodels.models.exp_ou.params import ExpOUParams
from stochvolmodels.models.garch_diffusion.params import GarchDiffusionParams
from stochvolmodels.models.gaussian_vol.params import GaussianVolParams
from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.one_factor import stationary_moments
from stochvolmodels.models.three_halves.params import ThreeHalvesParams

from ..cross_asset_physical_pricing_20261124 import physical
from ..spx_physical_pricing_20261124 import physical as original
from ..spx_risklab_history_20261219 import history as risklab

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[2]
REFS = {
    "spx": risklab.HERE / "spx/2026-07-15/history.json",
    "gld": risklab.PANEL / "gld/2024-03-28/history.json",
    "tlt": physical.OUT / "tlt_positive_physical.json",
    "btc": ROOT / "calibration_btc_positive_20261216/2024-03-04/results.json",
}
TICKERS = dict(spx="SPXW", gld="GLD", tlt="TLT", btc="BTC")
HESTON, SIGNED, EXPOU, LINEAR, QUAD, GARCH, THREE = range(7)
MODELS = ("Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves")
LABELS = ("Heston", "Signed Gaussian", "Exponential OU", "Linear LogSV", "Quadratic LogSV",
          "GARCH diffusion", "3/2")
COORDS = ("V", "Y", "log sigma", "log sigma", "log sigma", "log V", "log V")
PRICING = ("kappa_Q", "kappa_Q", "m_Q", "kappa_Q", "historical_CQ", "kappa_Q", "c_Q")
TAU = original.TAU
LOW = 1e-6
CAP = 1 - .0001  # calibration_panel_20261217.design.MARGIN
Z, W = np.polynomial.hermite.hermgauss(7)
Z, W = Z * np.sqrt(2), W / np.sqrt(np.pi)
GL_X, GL_W = np.polynomial.legendre.leggauss(24)
OPTIONS = dict(maxiter=240, ftol=3e-11, gtol=1e-6, maxls=35)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sample(asset):
    """Assemble the frozen history, including the separate closing observation."""
    ref = read(REFS[asset])
    if asset == "btc":
        ref = ref["history"]
    frame, hashes = risklab.read_history(ref["case"])
    if asset == "spx":
        rv, meta = risklab.spy_rv()
        frame = frame.assign(rv=rv.reindex(frame.index))
        hashes[risklab.RV_FILE.name] = meta["sha256"]
    cutoff = ref["date"]
    if asset == "btc":
        # Same physical.source and inclusive timestamp as inputs.observations.
        cutoff = pd.Timestamp(cutoff + " 08:00", tz="UTC")
    frame = frame.loc[:cutoff]
    pre = frame.iloc[:-1]
    mean = float(pre.ret.mean())
    meta = dict(case=ref["case"], date=str(frame.index[-1].date()),
                start=str(pre.index[0].date()), end=str(pre.index[-1].date()), n=len(pre),
                rv_n=int(pre.rv.count()), index_n=int(pre.iv_index.count()), hashes=hashes,
                mean_return=mean, index=float(frame.iv_index.iloc[-1]))
    if any(ref[key] != val for key, val in meta.items()) or meta["end"] >= meta["date"]:
        raise ValueError(f"Frozen history mismatch for {asset}: {meta}")
    if asset == "btc" and frame.index[-1] != cutoff:
        raise ValueError("BTC timestamp")
    arrays = ((frame.ret - mean).to_numpy(), np.log(frame.rv.to_numpy()),
              np.log(frame.iv_index.to_numpy()))
    return meta, arrays, float(pre.iv_index.median()), ref, pre.index


def design(asset, model, level):
    """Two starts in native diffusion units, with a volatility level L as search coordinate."""
    bounds = list(physical.BOUNDS)
    if asset == "btc":
        bounds[0] = (0.035, 2.5)
    starts = [[level, 3, 2, 1.2, -.30, .4, -.5, .65, .04],
              [level * .85, 1, 4, 1.7, .35, .12, -.4, .85, .02]]
    if asset == "spx":
        starts = [[.19, 3, 1.8, 1.4, -.65, .50, -.50, .65, .05],
                  [.16, .3, 4, 2, -.82, .18, -.35, .85, .025]]
    if model == QUAD:
        return starts, bounds, np.array([.2, 5, 5, 1, 1, 2, 1, 1, .1]), original.NAMES
    d = (2 * level, level, 1., 1., 1., 2., 2 / level)[model]
    price_unit = 1 / level**2 if model == THREE else 1.
    seeds = []
    for i, (l0, k1, q, v, rho, _, ar, sr, sv) in enumerate(starts):
        k = k1 + q
        price = k * (.5 if i == 0 else .85) * price_unit
        if model == EXPOU:
            price = np.log(l0) + (.2 if i == 0 else .08)
        if model in (HESTON, GARCH) and i == 1:
            v = 1.
        if model == THREE and asset == "spx":
            v = (.8, 1.)[i]
            price = (.2, .05)[i]*k*price_unit
        seeds.append([l0, k, d*v, rho, price, ar, sr, sv])
    price_box = (LOW, None)
    if model == EXPOU:
        price_box = (None, None)
    if model == THREE:
        price_box = (0., None)
    box = [bounds[0], (LOW, 60.), (.18*d, 6*d), bounds[4], price_box, *bounds[6:]]
    if model == GARCH:
        box[1] = (.1, 60.)
    scale = np.array([level, 5., d, 1., 1. if model == EXPOU else 5.*price_unit, 1., 1., .1])
    names = ("L", "a" if model == THREE else "kappa", "v" if model == LINEAR else "nu",
             "rho", "c_Q_excess" if model == THREE else PRICING[model], *original.NAMES[6:])
    return seeds, box, scale, names


def parameters(model, x):
    """Translate the search vector to the physical SDE and a single historical Q coefficient."""
    if model == QUAD:
        return original.parameters(x)
    level, k, v, rho, price, ar, sr, sv = x
    p = dict(rho=rho, log_RV_offset=ar, log_RV_noise=sr, log_VIX_noise=sv)
    if model == THREE:
        return dict(p, a=k, c=k/level**2, nu=v, c_Q=max(LOW, rho*v - .5*v**2) + price)
    p.update(kappa=k, **{PRICING[model]: price})
    if model == EXPOU:
        return dict(p, m=np.log(level), nu=v)
    if model == LINEAR:
        return dict(p, theta=level, v=v, beta=rho*v, epsilon=v*np.sqrt(1-rho**2))
    return dict(p, theta=level**2 if model in (HESTON, GARCH) else level, nu=v)


def three_halves_map(p, nodes):
    """Integrate the log-variance derivative of expected integrated variance.

    Reciprocal CIR gives X_T=1/V_T as a scaled gamma mixture of shape 1+d+N,
    N ~ Poisson(mu). Ito's formula gives (c_Q+nu²/2) I = a*T+y+E[log X_T].
    Differentiating w.r.t. y and using the digamma recurrence leaves
    d E[1/(d+N)] = 1F1(1,1+d,-mu). At the small-V endpoint the primitive
    is d/mu to first order. This avoids imposing a reflecting high-V boundary.
    """
    a, v2 = p["a"], p["nu"]**2
    d = 1 + 2*p["c_Q"]/v2
    y = np.linspace(-24., 12., 8*(nodes-1)+1)
    mu = (2*a/v2/np.expm1(TAU*a))*np.exp(-y)
    slope = hyp1f1(1, 1+d, -mu)
    integral = cumulative_simpson(slope, x=y, initial=d/mu[0])
    return y, .5*np.log(integral/(TAU*(p["c_Q"] + .5*v2)))


def vix_map(model, p, nodes=301, steps=48):
    """Log index under Q. Return a grid or polynomial coefficients in the level state."""
    if model == QUAD:
        # Preserve the order of floating-point operations of the original CN source term.
        return original.vix_map(p, p["historical_CQ"], nodes, steps)
    limits = np.log([.004, 5.])
    if model == THREE:
        return three_halves_map(p, nodes)
    k = p["kappa"]
    if model == EXPOU:
        y = np.linspace(*limits, nodes)
        t = .5 * TAU * (1 + GL_X)
        change = -np.expm1(-k*t)
        mean = y[:, None]*(1-change) + p["m_Q"]*change
        var = -.5*p["nu"]**2*np.expm1(-2*k*t)/k
        return y, .5 * logsumexp(2*(mean + var), b=GL_W/2, axis=1)
    # Closed moment systems under Q with a fixed intercept kappa_P theta_P.
    # Rows are the derivatives of (1, u, u², integral) for volatility models,
    # or of (1, u, 0, integral) for variance models.
    a, b = k*p["theta"], p["kappa_Q"]
    gen = np.zeros((4, 4))
    gen[1, :2] = a, -b
    if model in (HESTON, GARCH):
        gen[3, 1] = 1.
    else:
        gen[2, 1:3] = 2*a, -2*b
        if model == SIGNED:
            gen[2, 0] = p["nu"]**2
        else:
            gen[2, 2] += p["v"]**2
        gen[3, 2] = 1.
    coefficients = expm(TAU*gen)[3, :3] / TAU
    return np.empty(0), coefficients.copy()


@njit(nogil=True)
def filter_path(model, returns, logrv, logvix, x, ygrid, mapping, nodes, weights, dt):
    """Appendix C, stages 1 to 3. Keep signed shocks and average conditional variances."""
    level, k = x[0], x[1]
    ar, sr, sv = x[-3], x[-2], x[-1]
    if model == QUAD:
        v, rho = x[3], x[4]
    else:
        v, rho = x[2], x[3]
    beta, eps2 = rho*v, v*v*(1-rho*rho)
    m, var = np.log(level), .35**2
    if model == HESTON:
        m, var = level**2, (.70 * level**2)**2
    elif model == SIGNED:
        m, var = level, (.35 * level)**2
    elif model == GARCH or model == THREE:
        m, var = 2*m, .70**2
    history = np.zeros((len(returns), 6))
    logw = np.log(weights)
    for t in range(len(returns)):
        state = m + np.sqrt(var) * nodes
        r = returns[t]
        if model == HESTON or model == SIGNED:
            # Outside the CIR support g vanishes. No state or probability is projected.
            g = np.sqrt(np.maximum(state, 0.)) if model == HESTON else state
            s = np.copysign(np.maximum(np.abs(g), 1e-6), g)
            log_s = np.log(np.abs(s))
            log_g = np.log(np.abs(g))
            theta = level**2 if model == HESTON else level
            drift = k * (theta - state)
            loading = g if model == HESTON else np.ones_like(state)
            next_mean = state + drift*dt + beta*loading*r/s
        elif model == GARCH or model == THREE:
            log_s = .5*state
            log_g = log_s
            s = np.exp(log_s)
            if model == GARCH:
                drift = k*(level**2/np.exp(state) - 1) - .5*v*v
                next_mean = state + drift*dt + beta*r/s
            else:
                drift = k - (k/level**2 + .5*v*v)*np.exp(state)
                next_mean = state + drift*dt + beta*r
                loading = s
        else:
            log_s = state
            log_g = state
            s = np.exp(state)
            if model == EXPOU:
                drift = k*(np.log(level) - state)
            else:
                q = x[2] if model == QUAD else 0.
                drift = k*(level/s - 1) + q*(1 - s/level) - .5*v*v
            next_mean = state + drift*dt + beta*r/s
        z = r / (s * np.sqrt(dt))
        lw = logw - .5 * (np.log(2 * np.pi * dt) + 2 * log_s + z * z)
        if np.isfinite(logrv[t]):
            u = (logrv[t] - np.log(dt) - 2 * log_g - ar) / sr
            lw -= .5 * (np.log(2 * np.pi * sr**2) + u * u)
        high = lw.max()
        ww = np.exp(lw - high)
        ll = high + np.log(ww.sum())
        ww /= ww.sum()
        m = np.sum(ww * next_mean)
        residual = eps2 * dt
        if model == HESTON or model == THREE:
            residual *= np.sum(ww * loading**2)
        var = residual + np.sum(ww * (next_mean - m)**2)
        if not np.isfinite(m + var) or var <= 0 or (model >= EXPOU and abs(m) > 15):
            return history, False
        quad = m + np.sqrt(var) * nodes
        if model == HESTON:
            history[t, 4] = np.sum(weights[quad <= 0])
        if np.isfinite(logvix[t]):
            if len(ygrid):
                mapped = np.interp(quad, ygrid, mapping)
                history[t, 3] = max(ygrid[0] - quad.min(), quad.max() - ygrid[-1], 0.)
            else:
                if model == HESTON:
                    u0 = np.maximum(quad, 0.)  # map at its zero endpoint
                elif model == SIGNED:
                    u0 = quad
                else:
                    u0 = np.exp(quad)
                mapped = .5*np.log(mapping[0] + u0*(mapping[1] + mapping[2]*u0))
            pred = np.sum(weights * mapped)
            innovation = logvix[t] - pred
            vy = sv**2 + np.sum(weights * (mapped - pred)**2)
            cov = np.sum(weights * (mapped - pred) * (quad - m))
            m += cov / vy * innovation
            var -= cov * cov / vy
            ll -= .5 * (np.log(2 * np.pi * vy) + innovation**2 / vy)
        if var <= 0 or not np.isfinite(m + var + ll):
            return history, False
        if model == SIGNED:
            history[t, 5] = np.sum(weights[m + np.sqrt(var)*nodes < 0])
        history[t, :3] = (m, var, ll)
    return history, True


def evaluate(model, arrays, x, dt, fine=False):
    """Run the projection with the production or refined map."""
    p = parameters(model, x)
    grid, values = vix_map(model, p, 601 if fine else 301, 96 if fine else 48)
    return filter_path(model, *arrays, x, grid, values, Z, W, dt)


def stationary_rms(model, p):
    """The P marginal is unchanged by rotating the two Brownian motions to rho=0.

    The panel routine also checks pricing admissibility. Use one independent driver
    for the marginal calculation only, retaining the full physical diffusion norm.
    """
    if model in (LINEAR, QUAD):
        native = LogSvParams(sigma0=p["theta"], theta=p["theta"], beta=0., volvol=p["v"],
                             kappa1=p.get("kappa1", p.get("kappa")), kappa2=p.get("kappa2", 0.))
    elif model == THREE:
        native = ThreeHalvesParams(v0=p["a"]/p["c"], a=p["a"], c=p["c"], rho=0., volvol=p["nu"])
    else:
        common = dict(kappa=p["kappa"], rho=0., volvol=p["nu"])
        if model == EXPOU:
            native = ExpOUParams(sigma0=np.exp(p["m"]), m=p["m"], **common)
        elif model == SIGNED:
            native = GaussianVolParams(sigma0=p["theta"], theta=p["theta"], **common)
        else:
            cls = HestonParams if model == HESTON else GarchDiffusionParams
            native = cls(v0=p["theta"], theta=p["theta"], **common)
    return float(np.sqrt(stationary_moments(native).mean))


def independent_map(model, p, level):
    """Integrate E_Q[g²] over time independently of the production map at one level."""
    from scipy.integrate import quad
    from scipy.special import exprel

    def expected(t):
        if model == THREE:
            # X=1/V is scaled noncentral chi-square. Integrate its reciprocal moment
            # with the Poisson mixing law via the confluent hypergeometric function.
            a, v2 = p["a"], p["nu"]**2
            d = 1 + 2*p["c_Q"]/v2
            mu = 2*a / (v2*level**2*np.expm1(a*t))
            return 2*a*hyp1f1(1, 1+d, -mu) / (-v2*np.expm1(-a*t)*d)
        k = p["kappa"]
        if model == EXPOU:
            m = p["m_Q"] + (np.log(level)-p["m_Q"])*np.exp(-k*t)
            return np.exp(2*m + 2*p["nu"]**2*t*exprel(-2*k*t))
        a, b = k*p["theta"], p["kappa_Q"]
        if model in (HESTON, GARCH):
            return level**2*np.exp(-b*t) + a*t*exprel(-b*t)

        def mean(u):
            return level*np.exp(-b*u) + a*u*exprel(-b*u)

        if model == SIGNED:
            return mean(t)**2 + p["nu"]**2*t*exprel(-2*b*t)
        rate = p["v"]**2 - 2*b
        term = quad(lambda u: mean(u)*np.exp(rate*(t-u)), 0, t)[0]
        return level**2*np.exp(rate*t) + 2*a*term

    avg = quad(expected, 0., TAU, epsabs=1e-13, epsrel=1e-10)[0]/TAU
    return .5*np.log(avg)


def crosscheck(model, p, x, full, dt, path, level):
    """Require agreement with a separate reference and check log-map grid sensitivity."""
    if model == QUAD:
        grid, mapping = original.vix_map(p, p["historical_CQ"])
        ref, ok = original.filter_path(*full, x, grid, mapping, Z, W, dt)
        if not ok:
            raise ValueError("Baseline rejected selected parameters")
        np.testing.assert_allclose(path[:, :3], ref[:, :3], atol=1e-13, rtol=1e-13)
        checks = dict(original_path_max_abs=float(np.max(np.abs(path[:, :3]-ref[:, :3]))))
    else:
        grid, mapping = vix_map(model, p)
        errors = []
        for s in (-level if model == SIGNED else level/2, level, 3*level):
            if len(grid):
                coord = (2 if model == THREE else 1)*np.log(s)
                value = np.interp(coord, grid, mapping)
            else:
                u = s**2 if model in (HESTON, GARCH) else s
                value = .5*np.log(np.polynomial.polynomial.polyval(u, mapping))
            errors.append(abs(value - independent_map(model, p, s)))
        if not np.isfinite(errors).all() or max(errors) > 5e-5:
            raise ValueError((model, p, errors))
        checks = dict(log_map_max_abs=float(max(errors)))
    if model in (EXPOU, QUAD, THREE):
        finer, ok = evaluate(model, full, x, dt, fine=True)
        if not ok:
            raise ValueError("Refined grid failed")
        checks["refined_score_gap"] = float((finer[:-1, 2]-path[:-1, 2]).mean())
    return checks


def fit_history(asset, model, data, panel_bound=True):
    """Estimate on preceding sessions and filter the close once with the winning vector."""
    start = perf_counter()
    meta, full, level, ref, dates = data
    pre = tuple(a[:-1] for a in full)
    year = 365 if asset == "btc" else 252
    dt = 1 / year
    starts, box, scale, names = design(asset, model, level)
    capped = model == GARCH and panel_bound
    bounds = np.array(box, dtype=float) / scale[:, None]
    if capped:
        # Parameterise speed above its required minimum for each trial diffusion.
        bounds[1, 0] = 0.
        bounds[2, 1] = np.sqrt(2*CAP*box[1][1])/scale[2]

    def lower_speed(v):
        return max(box[1][0], v**2/(2*CAP))

    def decode(u):
        x = u*scale
        if capped:
            lo = lower_speed(x[2])
            x[1] = lo + (box[1][1]-lo)*x[1]/box[1][1]
        return x

    def loss(u):
        path, ok = evaluate(model, pre, decode(u), dt)
        return -path[:, 2].mean() if ok and np.isfinite(path).all() else 1e8

    runs = []
    for seed in starts:
        tick = perf_counter()
        u = np.array(seed)/scale
        if capped:
            lo = lower_speed(seed[2])
            u[1] = (seed[1]-lo)/(box[1][1]-lo)*box[1][1]/scale[1]
        if loss(u) == 1e8:
            raise ValueError(("Invalid start", asset, model, seed))
        res = minimize(loss, u, method="L-BFGS-B", bounds=bounds, options=OPTIONS)
        x = decode(res.x)
        runs.append(dict(start=seed, x=x.tolist(), mean_nll=float(res.fun),
                         success=bool(res.success and res.fun < 1e8), message=res.message,
                         iterations=res.nit, evaluations=res.nfev, seconds=perf_counter()-tick))
        print(asset, MODELS[model], len(runs), runs[-1]["success"], res.nit, res.fun, flush=True)
    good = [r for r in runs if r["success"]]
    if len(good) != 2:
        raise RuntimeError(runs)
    best = min(good, key=lambda r: r["mean_nll"])
    x = np.array(best["x"])
    path, ok = evaluate(model, full, x, dt)
    if not ok or not np.isfinite(path).all():
        raise ValueError("Invalid closing state")
    scores = path[:-1, 2]
    np.testing.assert_allclose(scores.mean(), -best["mean_nll"], rtol=0., atol=1e-13)
    stats = {}
    if model == HESTON:
        mass = path[:-1, 4]
        stats.update(predicted_nonpositive_mean=float(mass.mean()),
                     predicted_nonpositive_max=float(mass.max()),
                     first_peak_date=str(dates[mass.argmax()].date()),
                     sessions_at_peak=int((mass == mass.max()).sum()))
    if model == SIGNED:
        cdf = ndtr(-path[:-1, 0] / np.sqrt(path[:-1, 1]))
        stats.update(filtered_negative_mean=float(cdf.mean()),
                     filtered_negative_gh_mean=float(path[:-1, 5].mean()))
    p = parameters(model, x)
    speed = x[1] + x[2] if model == QUAD else x[1]
    record = dict(**meta, model=MODELS[model], coordinate=COORDS[model], year=year,
                  median_index=level, optimizer_fields=names, bounds=box, scale=scale.tolist(),
                  runs=runs, selected_start=runs.index(best)+1, parameters=p,
                  speed=speed, half_life=year*np.log(2)/speed,
                  pricing_coefficient=PRICING[model], mean_score=float(scores.mean()),
                  prior_state=path[-2, :2].tolist(), closing_state=path[-1, :2].tolist(),
                  max_grid_excursion=float(path[:, 3].max()), diagnostics=stats)
    if model == QUAD:
        old = ref["parameters"]
        diffs = {k: abs(p[k]-a)/abs(a) if a else abs(p[k]) for k, a in old.items()}
        gap = abs(record["mean_score"] - ref["mean_score"])
        rel = max(diffs.values())
        record["K1"] = dict(parameter_errors=diffs, max_error=rel, score_error=gap,
                            passed=bool(rel <= 1e-6 and gap <= 1e-8))
        print(asset, "K1", rel, gap, flush=True)
    record["checks"] = crosscheck(model, p, x, full, dt, path, level)
    if model == QUAD and not record["K1"]["passed"]:
        raise ValueError(record["K1"])
    if panel_bound:
        record["stationary_rms_vol"] = stationary_rms(model, p)
    if model == GARCH:
        record["moment_usage"] = p["nu"]**2/(2*p["kappa"])
        record["moment_cap"] = CAP if capped else None
        if capped:
            record["without_moment_cap"] = fit_history(asset, model, data, panel_bound=False)
    record["seconds"] = perf_counter()-start
    return record


def history_path(r):
    return HERE / r["case"] / r["date"] / r["model"] / "history.json"


def fit_all(workers):
    data = {key: sample(key) for key in REFS}
    seed = design("btc", QUAD, data["btc"][2])[0][0]
    evaluate(QUAD, data["btc"][1], np.array(seed), 1/365)
    with ThreadPoolExecutor(workers) as pool:
        jobs = [pool.submit(fit_history, asset, model, data[asset])
                for model in (QUAD, HESTON, SIGNED, THREE, LINEAR, GARCH, EXPOU)
                for asset in REFS]
        fits = {}
        for job in as_completed(jobs):
            r = job.result()
            fits[r["case"], r["model"]] = r
    result = {}
    for asset, (meta, *_) in data.items():
        group = [fits[meta["case"], name] for name in MODELS]
        for r in group:
            r["shared_speed"] = group[QUAD]["speed"]
            save(history_path(r), r)
        result[asset] = group
    return result


def projection_check():
    """Independent two-shock quadrature for stage 2, including a negative signed node."""
    from scipy.special import roots_hermitenorm

    z, w = roots_hermitenorm(7)
    w /= w.sum()
    dt, level, r = 1/252, .2, -.003
    rv = np.log(level**2*dt)
    gaps = {}
    for model, name in enumerate(MODELS):
        x = np.array(design("gld", model, level)[0][0])
        p = parameters(model, x)
        coord = (level**2, level, np.log(level), np.log(level), np.log(level),
                 np.log(level**2), np.log(level**2))[model]
        width = (.7*level**2, .35*level, .35, .35, .35, .7, .7)[model]
        y = coord + width*z
        nu = p.get("nu", p.get("v"))
        if model == HESTON:
            g = np.sqrt(y.clip(min=0.))
            drift, diff = p["kappa"]*(p["theta"]-y), nu*g
        elif model == SIGNED:
            g = y
            drift, diff = p["kappa"]*(p["theta"]-y), nu
        elif model == EXPOU:
            g = np.exp(y)
            drift, diff = p["kappa"]*(p["m"]-y), nu
        elif model in (LINEAR, QUAD):
            g = np.exp(y)
            k = p.get("kappa", p.get("kappa1"))
            drift = (k + p.get("kappa2", 0.)*g)*(p["theta"]-g)/g - .5*nu**2
            diff = nu
        elif model == GARCH:
            g = np.sqrt(np.exp(y))
            drift, diff = p["kappa"]*(p["theta"]/g**2-1) - .5*nu**2, nu
        else:
            g = np.sqrt(np.exp(y))
            drift, diff = p["a"] - (p["c"]+.5*nu**2)*g**2, nu*g
        sd = np.maximum(abs(g), 1e-6)*np.sqrt(dt)
        with np.errstate(divide="ignore"):
            u = (rv - np.log(dt*g**2) - x[-3])/x[-2]
        density = np.exp(-.5*((r/sd)**2 + u**2))/(2*np.pi*sd*x[-2])
        evidence = w @ density
        joint = np.outer(w*density/evidence, w)
        rho = p["rho"]
        shock = rho*r/np.copysign(sd, g)[:, None] + np.sqrt(1-rho**2)*z
        end = (y+dt*drift)[:, None] + np.sqrt(dt)*np.asarray(diff).reshape(-1, 1)*shock
        m = np.sum(joint*end)
        ref = [m, np.sum(joint*(end-m)**2), np.log(evidence)]
        path, ok = evaluate(model, (np.array([r]), np.array([rv]), np.array([np.nan])), x, dt)
        if not ok:
            raise ValueError(name)
        np.testing.assert_allclose(path[0, :3], ref, atol=1e-13, rtol=1e-13)
        gaps[name] = float(max(abs(path[0, :3]-ref)))
    return gaps


def report(fits):
    """Render the comparison and all three checks from the selected histories."""
    rows = [r for group in fits.values() for r in group]
    lines = ["""# Historical volatility filters at four example dates

Study by [Artur Sepp](https://github.com/ArturSepp) and Parviz Rakhmonov · 20 December 2026

[StochVolModels](https://github.com/ArturSepp/StochVolModels) ·
[Software citation](../../../../CITATION.cff) · [Estimation script](filter_models.py) ·
[Run record](run_record.json)

## Results

The score is the mean log predictive density per session at the fitted parameters.
Higher scores indicate a better in-sample fit within an example. Each row uses the
same returns, realised variance (RV) observations and volatility-index closes as
the other rows for that example. No option prices enter these estimates.

| Example | Highest score | Next highest | Score difference |
|---|---|---|---:|"""]
    for key, group in fits.items():
        a, b = sorted(group, key=lambda r: -r["mean_score"])[:2]
        lines.append(f'| {TICKERS[key]} | {LABELS[group.index(a)]} | {LABELS[group.index(b)]} '
                     f'| {a["mean_score"]-b["mean_score"]:.7f} |')
    lines.append("""
Speeds are annual. The own speed is κ, except for 3/2 (a) and quadratic LogSV
(κ₁ + κ₂θ). The latter is also the shared speed previously used for all seven
models. Half-life is sessions per year × log(2) / own speed, with 365 sessions
for BTC and 252 otherwise. RMS is the physical stationary root-mean-square
annual volatility. The diffusion column gives ν or total v in the model's own
units. The pricing column gives the single coefficient in the 30-day index map.

**K2 passed.** Both starts converged in all 28 fits. The two rightmost columns
show the minimised negative mean log density. The score reverses the sign of
the smaller objective. Select a model name to open its full history record.
""")
    qnames = ("κQ", "κQ", "mQ", "κQ", "CQ", "κQ", "cQ")
    for key, group in fits.items():
        first = group[0]
        lines.extend([
            f'### {TICKERS[key]} · {first["date"]}', "",
            f'{first["start"]} through {first["end"]} · {first["n"]:,} returns · '
            f'{first["rv_n"]:,} RV observations · {first["index_n"]:,} index closes', "",
            "| Model | Own speed | Half-life | Shared speed | RMS | ρ | Diffusion | "
            "Pricing | Score | Start 1 | Start 2 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for i, r in enumerate(group):
            p = r["parameters"]
            v = p.get("v", p.get("nu"))
            q = p[PRICING[i]]
            a, b = r["runs"]
            link = history_path(r).relative_to(HERE).as_posix()
            lines.append(
                f'| [{LABELS[i]}]({link}) | {r["speed"]:.5f} | {r["half_life"]:.2f} '
                f'| {r["shared_speed"]:.5f} | {r["stationary_rms_vol"]:.3%} '
                f'| {p["rho"]:.6f} | {v:.6f} | {qnames[i]} = {q:.7g} | {r["mean_score"]:.9f} '
                f'| {a["mean_nll"]:.12f} | {b["mean_nll"]:.12f} |')
        lines.append("")
    lines.append("""## Checks

### K1 · Quadratic LogSV reproduction

The comparison covers every stored physical, pricing and measurement parameter.
The tolerance is 1e-6 relative, with absolute error for stored zeros, and 1e-8
absolute for the score. The path check compares the filtered means, variances
and session scores with the original filter at the selected vector.

| Example | Stored score | Refit score | Max parameter error | Score error | Max path error | K1 |
|---|---:|---:|---:|---:|---:|---|""")
    for key, group in fits.items():
        ref = read(REFS[key])
        r = group[QUAD]
        k = r["K1"]
        lines.append(f'| {TICKERS[key]} | {ref.get("history", ref)["mean_score"]:.12f} '
                     f'| {r["mean_score"]:.12f} | {k["max_error"]:.3g} | {k["score_error"]:.3g} '
                     f'| {r["checks"]["original_path_max_abs"]:.3g} | Pass |')
    gap = max(abs(r["runs"][0]["mean_nll"]-r["runs"][1]["mean_nll"]) for r in rows)
    lines.append(f"""
### K2 · Agreement between starts

The largest absolute objective difference was {gap:.3g} per session. Every
start had a finite initial path. A penalty value cannot qualify as convergence.
The solver messages, iteration counts and both solution vectors are in each record.

### K3 · Probability outside the positive half-line

All entries are fractions over estimation sessions. Heston uses the seven
predicted node weights at V ≤ 0 before the index update. For signed Gaussian,
the filtered probability of Y < 0 after the index update is the normal CDF
at zero. The last column gives its seven-node approximation.

| Example | Heston mean | Heston max | First peak | Peak days | Gaussian mean | GH mean |
|---|---:|---:|---|---:|---:|---:|""")
    for key, group in fits.items():
        h, s = [r["diagnostics"] for r in group[:2]]
        lines.append(f'| {TICKERS[key]} | {h["predicted_nonpositive_mean"]:.7g} '
                     f'| {h["predicted_nonpositive_max"]:.7g} | {h["first_peak_date"]} '
                     f'| {h["sessions_at_peak"]} | {s["filtered_negative_mean"]:.5g} '
                     f'| {s["filtered_negative_gh_mean"]:.5g} |')
    lines.append("""
The SPXW peak shows that a small average can conceal substantial negative
mass in a single Gaussian prediction. This is a diagnostic of the projection.
The continuous-time Heston state has nonnegative support.

## GARCH sensitivity and pricing limits

The [panel routine](../../../../src/stochvolmodels/models/one_factor.py)
`stationary_moments` returns both E[V] and E[V²] and rejects a divergent second
moment. The principal GARCH fits therefore apply the panel bound
ν²/(2κ) ≤ 0.9999. The table below removes that bound with the same starts.
Both starts converged for all four comparisons. The unrestricted estimates
are under `without_moment_cap` in the GARCH histories. Their stationary mean
variance is θ even when E[V²] diverges.

| Example | Bounded κ | Free κ | Free ν²/(2κ) | Free score | Score gain | Start 1 | Start 2 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for key, group in fits.items():
        r = group[GARCH]
        u = r["without_moment_cap"]
        a, b = u["runs"]
        lines.append(f'| {TICKERS[key]} | {r["speed"]:.5f} | {u["speed"]:.5f} '
                     f'| {u["moment_usage"]:.6f} | {u["mean_score"]:.9f} '
                     f'| {u["mean_score"]-r["mean_score"]:.9f} '
                     f'| {a["mean_nll"]:.12f} | {b["mean_nll"]:.12f} |')
    margins = []
    capped = []
    for key, group in fits.items():
        p = group[QUAD]["parameters"]
        margin = p["historical_CQ"] - max(0., p["beta"])
        margins.append(f"{TICKERS[key]} {margin:.7g}")
        if group[GARCH]["moment_usage"] >= CAP-1e-8:
            capped.append(TICKERS[key])
    lines.append(f"""
The GARCH moment bound is active for {", ".join(capped)}. Removing it leaves
the highest-scoring model unchanged in each example. The largest effect is
on SPXW, where the unrestricted GARCH speed falls from
{fits["spx"][GARCH]["speed"]:.3f} to {fits["spx"][GARCH]["without_moment_cap"]["speed"]:.3f}.

The historical fits allow either sign of ρ. For GLD the positive fitted ρ
in exponential OU, linear LogSV and GARCH violates the corresponding stock
martingale condition in Section 3. A positive pricing speed alone does not
resolve that issue. Values of κQ or cQ at 1e-6 indicate an active search
boundary. The quadratic pricing margins are {", ".join(margins)}.

RMS uses √E[V] from the panel function. For the marginal law alone the script
rotates the two Brownian drivers to one independent driver of the same total
diffusion norm. This leaves the law unchanged and avoids imposing the package's
pricing correlation check on a physical moment. Filtering uses the fitted ρ.

## Estimation details

The script imports the original history loaders, replaces SPX RV with the same
SPY Risk Lab series and cuts BTC at 08:00 UTC. It checks the source hashes,
session counts, dates, index close and mean return against each frozen record.
Only sessions before the example date enter the mean return, index median and
objective. The final observation updates the state with the selected parameters.
State pairs in the histories are mean and variance in the filter coordinate.

Appendix C uses seven Gauss–Hermite nodes. The return identifies the common
shock. At each node the RV measurement uses log(g² Δt) + a_R when RV exists.
Propagation adds the posterior-weighted mean of (1 − ρ²) ν_y² Δt to the
variance of the node means. A Gaussian update uses the closing log index.

Heston and signed Gaussian use a 1e-6 floor on |g| only for the return
density and the shock, retaining the sign of Y. For nonpositive Heston nodes
the square-root loading vanishes, a positive RV has zero likelihood and the
index map uses its zero endpoint. The Gaussian states and weights remain
untruncated. There is no Feller restriction. The initial mean and standard
deviation are (L², 0.70 L²) for V, (L, 0.35 L) for Y, (log L, 0.35) for log σ
and (2 log L, 0.70) for log V. These widths use the local change of coordinate
from Appendix C.

### Index maps and numerical checks

The map is half the logarithm of average expected variance over 30/365 years.
Heston, signed Gaussian, linear LogSV and GARCH hold κθ fixed and integrate
closed moment equations by matrix exponential. Exponential OU changes m and
integrates its lognormal expectation with 24 Gauss–Legendre nodes. Quadratic
LogSV keeps A and B and uses the original 301-point, 48-step map. Exponential
OU uses the same log-volatility grid. The 3/2 map holds a fixed and integrates
the log-state derivative obtained from reciprocal CIR on 2,401 log-variance
points from −24 to 12. This accommodates the high predicted nodes in SPXW.
""")
    err = max(r["checks"].get("log_map_max_abs", 0.) for r in rows)
    delta = max(abs(r["checks"].get("refined_score_gap", 0.)) for r in rows)
    lines.append(f"""At three states per non-quadratic fit, direct time integration agrees with
the log map to {err:.3g} or better. Doubling grid intervals and quadratic time
steps at fixed parameters changed mean scores by at most {delta:.3g}. No fitted
grid interpolation went beyond an endpoint. An independent two-shock quadrature
checks propagation for all seven specifications, including a negative signed node.

### Starting vectors and bounds

M is the pre-date median index in decimal volatility units. L is √θ for Heston
and GARCH, exp(m) for exponential OU, √(a/c) for 3/2 and θ otherwise.
The following vectors are in the original quadratic search coordinates
(L, κ₁, κ₂θ, v, ρ, 0.20 × margin, a_R, s_R, s_V).

| Example | M | Start 1 | Start 2 |
|---|---:|---|---|""")
    for key, group in fits.items():
        r = group[QUAD]
        seeds = [", ".join(f"{v:.7g}" for v in run["start"]) for run in r["runs"]]
        lines.append(f'| {TICKERS[key]} | {r["median_index"]:.7g} | {seeds[0]} | {seeds[1]} |')
    lines.append("""
For the other six specifications keep L, ρ and the three measurement entries.
Set the initial speed K to the sum of the two speed entries, and multiply the
v entry by D below for the native diffusion. The two pricing starts follow
in order. For 3/2 the search variable is excess over max(1e-6, ρν − ν²/2).

| Model | D | Pricing start 1 | Pricing start 2 | Diffusion exception |
|---|---:|---|---|---|
| Heston | 2M | 0.5K | 0.85K | Start 2 uses D |
| Signed Gaussian | M | 0.5K | 0.85K | None |
| Exponential OU | 1 | log L + 0.20 | log L + 0.08 | None |
| Linear LogSV | 1 | 0.5K | 0.85K | None |
| GARCH diffusion | 2 | 0.5K | 0.85K | Start 2 uses D |
| 3/2 except SPXW | 2/M | 0.5K/M² | 0.85K/M² | None |
| 3/2 SPXW | 2/M | 0.2K/M² | 0.05K/M² | 0.8D and D |

- L lies in [0.035, 0.75], with a BTC upper limit of 2.5. The ρ interval
  is [−0.985, 0.985]. The intervals for a_R, s_R and s_V are [−2.5, 1],
  [0.12, 2.2] and [0.002, 0.45].
- Quadratic LogSV uses κ₁ in [0, 60], κ₂θ in [0, 40], v in [0.18, 6] and
  0.20 × margin in [0, 32]. CQ = max(ρv, 0) + margin.
- Otherwise κ or a lies in [1e-6, 60], with a GARCH lower limit of 0.1.
  Diffusion lies in [0.18D, 6D]. For the principal GARCH fit the solver
  varies κ above max(0.1, ν²/(2 × 0.9999)) within this box.
- κQ is at least 1e-6, mQ is unbounded and the 3/2 excess is nonnegative.
  These pricing variables have no upper cap.

L-BFGS-B uses finite differences on scaled coordinates with at most 240
iterations, 35 line-search steps, ftol = 3e-11 and gtol = 1e-6.
The histories give both full starting vectors and parameter bounds in native
search units. The comparison measures in-sample fit only.

## Reproduction

Run from the repository root in PowerShell with the designated external environment.
The script rewrites only the results in its own directory.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$study = 'papers.robust_volatility_models_2026.replication.historical_filter_all_models_20261220'
$py = "$env:SystemDrive\\Python\\StochVolModels312\\Scripts\\python.exe"
& $py -B -m "$study.filter_models" --workers 6
```
""")
    return "\n".join(lines)


def digests(paths):
    return {p.relative_to(REPO).as_posix(): original.sha(p) for p in sorted(paths)}


def inputs():
    """All frozen files opened by the data loaders and the local numerical sources."""
    bbg = original.BBG
    data = physical.OUT / "inputs"
    models = REPO / "src/stochvolmodels/models"
    paths = [
        *REFS.values(), risklab.RV_FILE, original.OUT / "inputs/rv5.rda",
        bbg / "bloomberg_request.json", bbg / "inputs/bloomberg_reference_split_adjusted.csv",
        bbg / "inputs/bloomberg_reference_cash_adjusted.csv",
        bbg / "inputs/bloomberg_volatility.csv",
        data / "gld_risklab.txt", data / "tlt_risklab.txt",
        data / "btc_history.json", data / "btc_history.csv",
        Path(original.__file__), Path(physical.__file__), Path(risklab.__file__),
        physical.OUT / "panel_inputs.py", physical.OUT / "oca_inputs.py",
        models / "one_factor.py", models / "_factor.py",
    ]
    for family in ("heston", "gaussian_vol", "exp_ou", "logsv", "garch_diffusion", "three_halves"):
        paths.extend([models / family / "factor.py", models / family / "params.py"])
    return digests(paths)


def payload_hash(record):
    """Hash the JSON object without the self-referential field."""
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify():
    """Verify every input and output and independently reconstruct both start objectives."""
    record = read(HERE / "run_record.json")
    if record.pop("payload_sha256") != payload_hash(record):
        raise ValueError("Run record checksum mismatch")
    if record["inputs"] != inputs() or record["script"] != digests([Path(__file__)]):
        raise ValueError("Source or input changed")
    paths = list(HERE.rglob("history.json"))
    if len(paths) != 28 or record["outputs"] != digests(paths + [HERE / "REPORT.md"]):
        raise ValueError("Output count or checksum mismatch")
    data = {key: sample(key) for key in REFS}
    by_case = {sample_data[0]["case"]: sample_data for sample_data in data.values()}
    for path in paths:
        r = read(path)
        meta, full, *_ = by_case[r["case"]]
        model = MODELS.index(r["model"])
        if path != history_path(r) or any(r[k] != v for k, v in meta.items()):
            raise ValueError(path)
        for fit in [r] + ([r["without_moment_cap"]] if model == GARCH else []):
            for run in fit["runs"]:
                h, ok = evaluate(model, full, np.array(run["x"]), 1/r["year"])
                if not ok or not run["success"]:
                    raise ValueError(path)
                np.testing.assert_allclose(h[:-1, 2].mean(), -run["mean_nll"], rtol=0, atol=1e-12)
            best = min(fit["runs"], key=lambda run: run["mean_nll"])
            if fit["parameters"] != parameters(model, np.array(best["x"])):
                raise ValueError(path)
            np.testing.assert_allclose(fit["mean_score"], -best["mean_nll"], rtol=0, atol=1e-12)
        if model == QUAD and not r["K1"]["passed"]:
            raise ValueError(path)
    projection_check()
    print("Verified input and output hashes, 28 histories, both starts and GARCH sensitivities.")


class Locals(Enum):
    FIT = "fit"
    VERIFY = "verify"


def run_local(local=Locals.FIT, workers=6):
    if local == Locals.VERIFY:
        verify()
        return
    start = perf_counter()
    packages = ("stochvolmodels", "numpy", "scipy", "pandas", "numba", "llvmlite", "pyarrow")
    record = dict(
        started_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
        platform=platform.platform(), executable=sys.executable,
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        packages={key: importlib.metadata.version(key) for key in packages},
        workers=workers, optimizer=OPTIONS, script=digests([Path(__file__)]), inputs=inputs(),
        paths_relative_to="repository root", hash_algorithm="SHA-256",
        payload_definition="Sorted compact JSON with payload_sha256 omitted, ASCII escapes, UTF-8",
    )
    record["projection_max_abs_error"] = projection_check()
    fits = fit_all(workers)
    rows = [r for group in fits.values() for r in group]
    if any(r["max_grid_excursion"] > 0 for r in rows):
        raise ValueError("Grid excursion, review the index domain")
    dest = HERE / "REPORT.md"
    dest.write_text(report(fits), encoding="utf-8", newline="\n")
    record["outputs"] = digests([dest] + [history_path(r) for r in rows])
    record["timings_seconds"] = dict(
        elapsed=perf_counter()-start,
        fits={r["case"]+"/"+r["model"]: r["seconds"] for r in rows},
        garch_includes_sensitivity=True,
    )
    record["completed_utc"] = datetime.now(timezone.utc).isoformat()
    record["payload_sha256"] = payload_hash(record)
    save(HERE / "run_record.json", record)
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[x.value for x in Locals], nargs="?", default="fit")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run_local(Locals(args.stage), args.workers)
