"""Validate the fitted histories and compute stationary pricing moments and dated contrasts."""

from __future__ import annotations

import argparse
import json
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import kve, logsumexp

from . import estimate as est
from .estimate import BASE, FLOORS, HERE, MAIN, ORDER, core, hf, panel

ASSETS = ("SPX", "GLD", "TLT", "BTC")
PAIRS = (("positive", BASE), ("affine", BASE), ("affine", "positive"))
SCORE_EPS = 1e-6  # Total log likelihood, not per observation.


def integrate(a, b, c, v, power):
    """Direct integral of the invariant density in log sigma, centred on its mode."""
    lam = 2*b/v**2 - 1 + power
    lo, hi = 2*a/v**2, 2*c/v**2
    disc = np.hypot(lam, 2*np.sqrt(lo*hi))
    s = (lam+disc)/(2*hi) if lam >= 0 else 2*lo/(disc-lam)
    loc = np.log(s)
    left, right = lo/s, hi*s

    def density(x):
        return np.exp(lam*x-left*np.expm1(-x)-right*np.expm1(x))

    # Integrals here are only for the GIG case. Both tails decay exponentially in sigma
    # or its reciprocal, including for very small but strictly positive C.
    mass = quad(density, -70., 70., points=[-20, -5, -1, 0, 1, 5, 20],
                epsabs=1e-12, epsrel=1e-11, limit=200)[0]
    return np.log(mass)+lam*loc-left-right


def stationary(q):
    """Stationary distribution of sigma. Missing moments distinguish infinity from no law."""
    a, b, c, v = (float(q[k]) for k in ("A", "B", "C", "v"))
    assert a >= 0 and c >= 0 and v > 0
    lam = 2*b/v**2-1
    err = 0.
    powers = np.arange(1, 5)
    if a > 0 and c > 0:
        family = "GIG"
        z = 4*np.sqrt(a*c)/v**2
        integrals = np.array([integrate(a, b, c, v, i) for i in range(5)])
        direct = np.exp(integrals[1:]-integrals[0])
        values = (a/c)**(.5*powers)*kve(lam+powers, z)/kve(lam, z)
        core.require(np.isfinite(values).all(), "GIG moments")
        err = float(np.max(np.abs(values/direct-1)))
        core.require(err < 1e-8, "Invariant density quadrature")
    elif a > 0 and c == 0 and lam < 0:
        family = "inverse gamma"
        values = np.array([(2*a/v**2)**n/np.prod(-lam-powers[:n]) if n < -lam
                           else np.inf for n in powers])
    elif a == 0 and c > 0 and lam > 0:
        family = "gamma"
        values = np.array([(v**2/(2*c))**n*np.prod(lam+powers[:n]-1) for n in powers])
    else:
        family = "none"
        values = np.full(4, np.nan)
    m1, m2, m3, m4 = values
    for n, (before, curr, after) in enumerate(zip([1., m1, m2], values[:3], values[1:]), 1):
        if np.isfinite(after):
            check = a*before+(b+.5*(n-1)*v*v)*curr-c*after
            core.require(abs(check) < 1e-8*max(1., abs(a*before), abs(c*after)), "Moment identity")
    if np.isfinite(m4):
        core.require(m4 >= m2*m2 and m2 >= m1*m1, "Variance signs")
    state = ("no invariant law" if family == "none" else
             "infinite E[V]" if not np.isfinite(m2) else
             "infinite E[V^2]" if not np.isfinite(m4) else "finite")
    return dict(law=family, status=state, inverse_gamma_shape=-lam if family == "inverse gamma"
                else np.nan, E_sigma=m1, E_V=m2, E_V2=m4, RMS_pct=100*np.sqrt(m2),
                Var_V=(m4-m2*m2 if np.isfinite(m2) else np.nan),
                finite_second=bool(np.isfinite(m4)), moment_check_error=err)


def split_score(x, pre, path, dt):
    """Independently recover return/RV score at the iterated priors."""
    r, rv, _ = pre
    prev = np.vstack(([np.log(x[0]), .35**2], path[:-1, :2]))
    z = prev[:, 0, None]+np.sqrt(prev[:, 1, None])*hf.Z
    lw = np.log(hf.W)-.5*(np.log(2*np.pi*dt)+2*z+(r[:, None]*np.exp(-z))**2/dt)
    valid = np.isfinite(rv)
    u = (rv[valid, None]-np.log(dt)-2*z[valid]-x[6])/x[7]
    lw[valid] -= .5*(np.log(2*np.pi*x[7]**2)+u**2)
    return float(logsumexp(lw, axis=1).sum())


def audit_record(r, c, sample):
    meta, data, _, _, _ = sample
    pre = tuple(a[:-1] for a in data)
    dt = 1/r["year"]
    spec = r["spec"]
    assert all(r[k] == v for k, v in meta.items()) and r["end"] < r["date"]
    assert r["date"] == c["date"] and r["floor"] == FLOORS[spec]
    x = np.array(r["x"])
    p, q = est.unpack(x)
    assert p == r["physical"] and q == r["pricing"]
    assert len(x) == (10 if spec.startswith("affine") else 9)
    assert abs(q["C"]-max(p["beta"], 0.)-q["margin"]) < 1e-12
    assert q["margin"] >= r["floor"]-1e-12
    assert q["A"] == p["A"] and q["B"] == p["B"]+q["shift"]
    assert q["C"] >= max(0., q["beta"])-1e-12
    tags, close = [], []
    for field, value, (lo, hi) in zip(r["fields"], x, r["bounds"], strict=True):
        if lo is None and hi is None:
            continue
        assert lo-1e-10 <= value <= hi+1e-10
        for side, edge in (("lower", lo), ("upper", hi)):
            if abs(value-edge)/(hi-lo) < 1e-4:
                key = ("margin" if field == "historical_Q_margin_times_020" else field)+"."+side
                tags.append(key)
                if abs(value-edge) < 1e-8*(.20 if key.startswith("margin.") else 1.):
                    close.append(key)
    likelihoods = []
    errors = []
    for run in r["runs"]:
        if not run["success"]:
            continue
        xx = np.array(run["x"])
        pp, qq = est.unpack(xx)
        yy, mapping = hf.original.vix_map(dict(pp, B=qq["B"]), qq["C"])
        chk, valid = hf.original.filter_path(*pre, xx[:9], yy, mapping, hf.Z, hf.W, dt)
        assert valid and chk[:, 4].max() == 0
        errors.append(abs(chk[:, 2].mean()-run["mean_score"]))
        likelihoods.append(run["mean_score"])
    assert max(errors) < 1e-11 and max(likelihoods) == r["mean_score"]
    assert r["runs"][r["selected_start"]-1]["x"] == r["x"]
    path, valid = est.evaluate(x, pre, dt)
    assert valid and abs(path[:, 2].sum()-r["total_score"]) < 1e-8
    first = split_score(x, pre, path, dt)
    fine, valid = est.evaluate(x, pre, dt, 601, 96)
    assert valid and fine[:, 3].max() == 0
    wide, valid = est.evaluate(x, pre, dt, 901, 144, (.002, 10.))
    assert valid and wide[:, 3].max() == 0
    # At identical spot volatility on each date, separate the fitted 30-day map
    # from the invariant law over an infinite horizon.
    anchor = sample[3]["parameters"]["theta"]
    grid, mapping = hf.original.vix_map(dict(p, B=q["B"]), q["C"], 901, 144, (.002, 10.))
    index_30 = 100*np.exp(np.interp(np.log(anchor), grid, mapping))
    exact_error = np.nan
    if q["C"] == 0:
        a, b, v = q["A"], q["B"], q["v"]
        mat = np.array([[0, 0, 0, 0], [a, b, 0, 0], [0, 2*a, 2*b+v*v, 0], [0, 0, 1, 0]])
        integral = (expm(hf.TAU*mat) @ [1, anchor, anchor**2, 0])[-1]
        exact_error = abs(index_30-100*np.sqrt(integral/hf.TAU))
    base_gap = np.nan
    if spec == BASE:
        frozen = core.read(panel.output(c, "Quadratic"))
        base_gap = abs(frozen["mean_score"]-r["mean_score"])
        assert base_gap < 1e-8
    return dict(asset=r["asset"], date=r["date"], market=r["market"], spec=spec,
                start=r["start"], end=r["end"], n=r["n"], index_n=r["index_n"], floor=r["floor"],
                mean_score=r["mean_score"], loglik=r["total_score"], return_rv=first,
                index_loglik=r["total_score"]-first, fine_loglik=fine[:, 2].sum(),
                wide_loglik=wide[:, 2].sum(), parameters=len(x), A=p["A"], B_P=p["B"],
                C_P=p["C"], B_Q=q["B"], C_Q=q["C"], shift=q["shift"], beta=p["beta"],
                margin=q["margin"], slack=q["margin"]-r["floor"], stock_gap=q["C"]-p["beta"],
                v=p["v"], epsilon=p["epsilon"], rho=p["rho"], theta=p["theta"],
                kappa1=p["kappa1"], kappa2=p["kappa2"], K=p["kappa1"]+p["theta"]*p["kappa2"],
                rv_offset=x[6], rv_noise=x[7], index_noise=x[8], **stationary(q),
                exact=("margin.lower" in close), binding=("margin.lower" in tags),
                other=" ".join(t for t in tags if t!="margin.lower"),
                all_bounds=" ".join(tags), any_limit=bool(tags),
                replay_max=max(errors), baseline_gap=base_gap, max_excursion=r["max_excursion"],
                anchor_pct=100*anchor, Q_index30_pct=index_30, analytic_error_pp=exact_error,
                starts=len(r["runs"]), failed_starts=len(r["runs"])-len(likelihoods),
                selected=r["selected_start"], spread=max(likelihoods)-min(likelihoods),
                history=est.file(c, spec).relative_to(HERE).as_posix())


def contrasts(d):
    pairs = list(PAIRS)
    for suffix in ("low", "high"):
        a, b = "positive_"+suffix, "affine_"+suffix
        if a in set(d.spec):
            pairs.extend([(a, BASE), (b, BASE), (b, a), (a, "positive"), (b, "affine")])
    tables = []
    for model, ref in pairs:
        u = d[d.spec == model].set_index("market")
        v = d[d.spec == ref].set_index("market").loc[u.index]
        t = u[["asset", "date", "n", "spec"]].copy()
        t["reference"] = ref
        for col in ("loglik", "mean_score", "index_loglik", "return_rv", "wide_loglik",
                    "fine_loglik", "B_Q", "C_Q", "K"):
            t["delta_"+col] = u[col]-v[col]
        t["delta_AIC"] = 2*(u.parameters-v.parameters)-2*t.delta_loglik
        t["delta_BIC"] = (u.parameters-v.parameters)*np.log(t.n)-2*t.delta_loglik
        t["better"] = t.delta_loglik > SCORE_EPS
        t["tied"] = abs(t.delta_loglik) <= SCORE_EPS
        tables.append(t.reset_index())
    return pd.concat(tables, ignore_index=True)


def groups(t):
    return [("Panel",t)]+[(a,t[t.asset == a]) for a in ASSETS]


def summarize(d):
    stats = []
    for spec,t in d.groupby("spec", sort=False):
        for asset,g in groups(t):
            ok = g[g.finite_second]
            sm = dict(spec=spec, asset=asset, surfaces=len(g), margin_exact=g.exact.sum(),
                      margin_bound=g.binding.sum(), other_bounds=g.other.ne("").sum(),
                      any_bound=g.any_limit.sum(), C_zero=g.C_Q.eq(0).sum(),
                      stock_equality=(g.stock_gap.abs()<1e-8).sum(),
                      no_law=g.law.eq("none").sum(), infinite_EV=g.status.eq("infinite E[V]").sum(),
                      infinite_EV2=g.status.eq("infinite E[V^2]").sum(), finite_both=len(ok),
                      median_C=g.C_Q.median(), median_B=g.B_Q.median(),
                      median_shift=g["shift"].median(), median_index=g.Q_index30_pct.median(),
                      median_K=g.K.median(), mean_score=g.mean_score.mean())
            for col in ("E_V", "E_V2", "Var_V", "RMS_pct"):
                finite = g.loc[np.isfinite(g[col]), col]
                sm["n_"+col] = len(finite)
                sm["median_"+col] = finite.median()
                sm["min_"+col] = finite.min()
                sm["max_"+col] = finite.max()
            stats.append(sm)
    return pd.DataFrame(stats)


def contrast_summary(pairs):
    out = []
    for (s, ref),t in pairs.groupby(["spec","reference"], sort=False):
        for asset,g in groups(t):
            out.append(dict(spec=s, reference=ref, asset=asset, n=len(g),
                            mean_delta=g.delta_loglik.mean(), median_delta=g.delta_loglik.median(),
                            min_delta=g.delta_loglik.min(), max_delta=g.delta_loglik.max(),
                            mean_per_session=g.delta_mean_score.mean(), improves=g.better.sum(),
                            ties=g.tied.sum(), worse=(~g.better & ~g.tied).sum(),
                            better_AIC=(g.delta_AIC < -2*SCORE_EPS).sum(),
                            better_BIC=(g.delta_BIC < -2*SCORE_EPS).sum(),
                            mean_index=g.delta_index_loglik.mean(),
                            mean_return_rv=g.delta_return_rv.mean(),
                            fine_better=(g.delta_fine_loglik > SCORE_EPS).sum(),
                            wide_better=(g.delta_wide_loglik > SCORE_EPS).sum()))
    return pd.DataFrame(out)


class Locals(Enum):
    MAIN = "main"
    ALL = "all"


def run_local(local=Locals.ALL):
    start = perf_counter()
    cases, hashes = est.inputs()
    saved = core.read(est.RUN)
    assert saved["inputs"] == hashes
    samples = panel.samples(cases)
    plan = MAIN if local == Locals.MAIN else ORDER
    rows = []
    for spec in plan:
        for key, case in cases.items():
            path = est.file(case, spec)
            assert saved["outputs"][path.relative_to(HERE).as_posix()] == core.digest(path)
            r = core.read(path)
            assert (r["market"],r["spec"]) == (key,spec)
            rows.append(audit_record(r, case, samples[key]))
        print("Checked",spec,flush=True)
    d = pd.DataFrame(rows)
    assert d.groupby("spec").size().eq(38).all() and not d.duplicated(["spec","market"]).any()
    p = contrasts(d)
    s = summarize(d)
    comp = contrast_summary(p)
    assert np.allclose(p.delta_loglik,p.delta_return_rv+p.delta_index_loglik,atol=1e-9)
    for name, tab in (("estimates",d), ("contrasts",p), ("summary",s), ("likelihoods",comp)):
        tab.to_csv(HERE/(name+".csv"),index=False,lineterminator="\n")
    check = dict(records=len(d), starts=int(d.starts.sum()),
                 unsuccessful=int(d.failed_starts.sum()),
                 exact_baseline_max=d.baseline_gap.max(), replay_max=d.replay_max.max(),
                 max_excursion=d.max_excursion.max(), max_moment_error=d.moment_check_error.max(),
                 max_fine_per_session=((d.fine_loglik-d.loglik)/d.n).abs().max(),
                 max_wide_per_session=((d.wide_loglik-d.loglik)/d.n).abs().max(),
                 max_start_gap=d.spread.max(), seconds=perf_counter()-start,
                 exact_C0_map_max_pp=d.analytic_error_pp.max(),
                 analysis_sha256=core.digest(Path(__file__)))
    est.save(HERE/"checks.json",check)
    print(json.dumps(check,indent=1))
    print(s[s.asset == "Panel"].iloc[:,:19].to_string(index=False))
    print(comp[comp.asset == "Panel"].iloc[:,:13].round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",choices=["main","all"],default="all")
    run_local(Locals(cli.parse_args().stage))
