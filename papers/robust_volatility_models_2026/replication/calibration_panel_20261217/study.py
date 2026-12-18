"""W2. Fit the prespecified panel using capped Chebyshev prices and two starts.

The only unrestricted Heston fit is kept outside the ranking set. A failed
verification triggers one grid promotion. A second failure remains in the panel.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from functools import cache
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import least_squares

import stochvolmodels as svm
from stochvolmodels.models.one_factor import factor_width, stationary_moments
from ..one_factor_sv import validation as independent
from .design import (
    HERE, MARGIN, REUSE, TOL, archive, core, gate, invert, price, score, write_json,
)

CAP = 1-MARGIN
FREE = "GLD 2024-03-28/Heston"
OUT = HERE / "fits.json"
ERRORS = (ArithmeticError, ValueError, np.linalg.LinAlgError)
GAPS = ("optimizer_gap_pp", "grid_gap_pp", "reference_gap_pp")


@cache
def cases() -> dict:
    return core.read(HERE / "design.json")


def details(key: str, free: bool = False) -> dict:
    label, model = key.split("/")
    d = cases()[label]
    core.require(not d["excluded"] and (not free or key == FREE), key)
    initial = archive()[d["anchor"]+"/"+model]
    h = d["physical"]
    limits = np.array(initial["bounds"])
    if d["sample"] == "panel" and d["asset"] == "BTC":
        limits[1, 0] = 1.5**2 if model == "Heston" else 1.5
    if model == "Quadratic":
        limits[1, 2] = min(3., h["kappa2"])
    if model == "ThreeHalves":
        limits[1, 1] = 5.
        limits[1, 3] = 12/h["theta"]
    return dict(
        market=label,
        asset=d["asset"],
        date=d["date"],
        key=model,
        model=model,
        physical=h,
        bounds=limits.tolist(),
        skew_pp=d["skew_pp"],
        skew_class=d["skew_class"],
        source=d["source"],
        anchor=d["anchor"],
        impose_feller=model == "Heston" and not free,
    )


def coordinates(d: dict) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.array(d["bounds"])
    k, model = d["physical"]["kappa"], d["model"]
    if d["impose_feller"]:
        lo[1] = max(lo[1], lo[3]**2/(2*k*CAP))
        lo[3], hi[3] = 0., 1.
    elif model in ("ExpOU", "GARCH"):
        lo[2] -= 1
        hi[2] -= 1
        if model == "GARCH":
            hi[3] = min(hi[3], np.sqrt(2*k*CAP))
    elif model == "Linear":
        hi[3] = np.sqrt(2*k*CAP/3)
        core.require(.2 < hi[3] <= 3., "Linear coordinates")
        lo[2], hi[2] = 1., 2.
    return lo, hi


def noise_room(d: dict, theta: float) -> float:
    """Admissible interval length for squared Heston volvol above its box floor."""
    lower, upper = d["bounds"]
    return max(0., min(upper[3]**2, 2*d["physical"]["kappa"]*theta*CAP)-lower[3]**2)


def encode(d: dict, x: np.ndarray) -> np.ndarray:
    y = np.clip(x, *d["bounds"])
    if d["impose_feller"]:
        y[3] = (y[3]**2-d["bounds"][0][3]**2)/max(noise_room(d, y[1]), 1e-16)
    elif d["model"] in ("ExpOU", "GARCH"):
        y[2] -= 1.
    elif d["model"] == "Linear":
        y[3] = np.hypot(y[2], y[3])
        y[2] = 1-y[2]/np.sqrt(max(1e-16, y[3]**2-.2**2))
    return np.clip(y, *coordinates(d))


def decode(d: dict, y: np.ndarray) -> np.ndarray:
    x = y.copy()
    if d["impose_feller"]:
        x[3] = np.sqrt(d["bounds"][0][3]**2+y[3]*noise_room(d, y[1]))
    elif d["model"] in ("ExpOU", "GARCH"):
        x[2] += 1.
    elif d["model"] == "Linear":
        room = np.sqrt(max(0., y[3]**2-.2**2))
        x[2] = -(y[2]-1)*room
        x[3] = np.sqrt(.2**2+(1-(y[2]-1)**2)*room**2)
    return x


def seeds(d: dict) -> list[np.ndarray]:
    m = d["model"]
    x = np.array(archive()[d["anchor"]+"/"+m]["x"])
    atm = cases()[d["market"]]["atm"]
    x[0] = atm**2 if m == "Heston" else atm
    other = x.copy()
    if d["bounds"][1][2] > 0:
        other[2] *= -1
    return [encode(d, a) for a in (x, other)]


def restrictions(d: dict, x: np.ndarray) -> dict:
    """Check feasibility in native units and distinguish structural and search limits."""
    m, h = d["model"], d["physical"]
    p = core.parameters(m, h, x)
    factor_width(p)
    moments = stationary_moments(p)
    core.require(np.all(np.isfinite(moments)) and min(moments) > 0., "Invalid moments")
    usage = feller = None
    if m == "Linear":
        usage = 1.5*(p.beta**2+p.volvol**2)/p.kappa1
    elif m == "GARCH":
        usage = p.volvol**2/(2*p.kappa)
    elif m == "Heston":
        feller = p.volvol**2/(2*p.kappa*p.theta)
    core.require(usage is None or usage <= CAP+1e-12, "Moment usage")
    core.require(not d["impose_feller"] or feller <= CAP+1e-12, "Feller usage")
    active = {}
    for name, v, lo, hi in zip(core.fields(m), x, *d["bounds"], strict=True):
        core.require(lo-1e-10 <= v <= hi+1e-10, f"Box {name}")
        for side, edge in (("lower", lo), ("upper", hi)):
            if abs(v-edge) > 1e-7*max(1, abs(edge)):
                continue
            kind = "box"
            if side == "upper" and ((name == "rho" and m in ("ExpOU", "GARCH")) or
                                     (name == "beta" and (m == "Linear" or edge == h["kappa2"]))):
                kind = "martingale"
            elif name == "rho" and side == "lower":
                kind = "correlation"
            active[f"{name}.{side}"] = kind
    if usage is not None and usage >= CAP-1e-7:
        active["usage.upper"] = "moment"
    if d["impose_feller"] and feller >= CAP-1e-7:
        active["feller_usage.upper"] = "feller"
    if m == "ThreeHalves" and p.c+.5*p.volvol**2-p.rho*p.volvol <= 1e-7:
        active["rho_nu.upper"] = "martingale"
    return dict(
        x=x,
        parameters={k: v for k, v in asdict(p).items() if v is not None},
        moments=moments,
        stationary_rms_vol=np.sqrt(moments.mean),
        usage=usage,
        feller_usage=feller,
        active_limits=active,
    )


def grids(d: dict, x: np.ndarray) -> tuple[int, float | None, list]:
    """Same-asset grid policy. Recompute adaptive verification widths at the optimum."""
    m = d["model"]
    source = archive()[d["anchor"]+"/"+m]
    n, width = source["degree"], source["width"]
    verify = source["grids"]
    if d["anchor"] == "BTC Nov" and m == "ThreeHalves":
        # The existing cap-relaxation design of one_factor_sv.report.
        return 88, 9., [[112, 10.], [136, 11.]]
    if width is None:
        p = core.parameters(m, d["physical"], x)
        verify = [[k, core.width(p, m, k)*f] for k, f in ((100, 1.05), (128, 1.23))]
    return n, width, verify


def optimise(d: dict, s: core.Surface, n: int, width: float | None, order: int) -> list[dict]:
    m = d["model"]
    scale = 100*np.sqrt(s.selected.weight.values)
    mid = s.selected.mid_iv.values
    runs = []
    previous = None

    def residual(y: np.ndarray) -> np.ndarray:
        try:
            p = core.parameters(m, d["physical"], decode(d, y))
            grid = [n, width or core.width(p, m, n)]
            iv, _ = price(s, p, grid, order, shape=False)
            return scale*(iv-mid)
        except ERRORS:
            return np.full_like(mid, 1000.)

    for y in seeds(d):
        if np.array_equal(previous, y):
            runs.append(dict(runs[0], identical=True, seconds=0.))
            continue
        previous = y
        start = perf_counter()
        opt = least_squares(
            residual, y,
            bounds=coordinates(d),
            **core.SOLVER,
        )
        loss = float(np.linalg.norm(opt.fun))
        runs.append(dict(
            initial=decode(d, y),
            x=decode(d, opt.x),
            loss=loss,
            success=bool(opt.success and loss < 100),
            message=opt.message,
            nfev=opt.nfev,
            seconds=perf_counter()-start,
            identical=False,
        ))
    return runs


def verify(s: core.Surface, d: dict, run: dict, n: int, width: float | None,
           order: int, checks: list) -> dict:
    """Check all selected contracts on two larger grids and an independent inversion."""
    x = run["x"]
    m = d["model"]
    p = core.parameters(m, d["physical"], x)
    limits = restrictions(d, x)
    opt, _ = price(s, p, [n, width or core.width(p, m, n)], order, shape=False)
    coarse, _ = price(s, p, checks[0], 48)
    iv, prices = price(s, p, checks[1], 56)
    if m in independent.EXACT:
        other = independent.reference(s.chain, p, m)
        method = "Analytical"
    else:
        a, b = [independent.reference(s.chain, p, m, mesh) for mesh in independent.MESHES]
        other = [(4*y-z)/3 for z, y in zip(a, b, strict=True)]
        method = "PDE"
    ref = invert(s.chain, other, True)
    gaps = [float(100*np.max(abs(iv-v))) for v in (opt, coarse, ref)]
    core.require(max(gaps) < TOL, f"IV gaps in pp {gaps}")
    return dict(
        status="validated",
        iv=iv,
        prices=prices,
        reference_iv=ref,
        method=method,
        degree=n,
        width=width,
        order=order,
        grids=checks,
        nfev=run["nfev"],
        **dict(zip(GAPS, gaps, strict=True)),
        **score(s, iv),
        **limits,
    )


def calibrate(key: str, free: bool) -> dict:
    begin = perf_counter()
    d = details(key, free)
    s = core.surface(HERE, d["market"])
    n, width, checks = grids(d, decode(d, seeds(d)[0]))
    attempts = []
    result = dict(status="review", quotes=len(s.selected))
    for retry in (False, True):
        if retry:
            n, width = checks[0]
            checks = [checks[1], [checks[1][0]+24, checks[1][1]*1.05]]
        order = 52 if retry else 44
        runs = optimise(d, s, n, width, order)
        attempt = dict(
            degree=n,
            width=width,
            order=order,
            runs=runs,
        )
        attempts.append(attempt)
        converged = [r for r in runs if r["success"]]
        if not converged:
            attempt["error"] = "Neither start converged"
            continue
        best = min(converged, key=lambda r: r["loss"])
        attempt["winner"] = next(i+1 for i, r in enumerate(runs) if r is best)
        if not retry:
            checks = grids(d, best["x"])[2]
        attempt["grids"] = checks
        try:
            result = verify(s, d, best, n, width, order, checks)
            break
        except ERRORS as exc:
            attempt["error"] = str(exc)
            result.update(restrictions(d, best["x"]))
    return dict(
        **d,
        **result,
        attempts=attempts,
        reused=False,
        optimizer_s=sum(r["seconds"] for a in attempts for r in a["runs"]),
        wall_s=perf_counter()-begin,
    )


def reuse(key: str) -> dict:
    old = archive()[key].copy()
    d = details(key)
    checked = restrictions(d, np.array(old["x"]))
    np.testing.assert_allclose(checked["moments"], old["moments"], rtol=1e-8)
    old.update(d)
    old.update(checked)
    old.update(reused=True, attempts=[])
    return old


def metrics(fits: dict) -> pd.DataFrame:
    rows = []
    for key, r in sorted(fits.items()):
        h = r["physical"]
        row = {c: r.get(c) for c in (
            "market", "asset", "date", "model", "status", "skew_class", "quotes",
            "usage", "feller_usage", "stationary_rms_vol", "reused", "optimizer_s",
            "wall_s", "nfev", "method", *GAPS,
        )}
        row.update({k: r.get(v) for k, v in zip(("A_IV", "R_IV", "H_IV"), core.METRICS)})
        row.update({k+"_P": v for k, v in h.items()})
        row.update({f"skew{i+1}_pp": v for i, v in enumerate(r["skew_pp"])})
        row.update(dict(zip(core.fields(r["model"]), r.get("x", []))))
        row["active_limits"] = json.dumps(r.get("active_limits", {}), sort_keys=True)
        row["retried"] = len(r["attempts"]) > 1
        row["reason"] = r["attempts"][-1].get("error") if r["attempts"] else None
        rows.append(row)
    return pd.DataFrame(rows)


def environment() -> dict:
    root = HERE.parents[3]
    core.require((root / "src").resolve() in Path(svm.__file__).resolve().parents,
                 "Use checkout src on PYTHONPATH")
    return dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip(),
        executable=sys.executable,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        package=svm.__version__,
        pyproject=tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"],
        threads={name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        )},
    )


def fit(workers: int) -> None:
    """Checkpoint in the parent and resume only an identical screened design."""
    env = environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set thread counts to one")
    frozen = gate(workers)
    fingerprint = {f: core.digest(HERE / f) for f in (
        "design.py", "study.py", "quotes.csv", "design.json", "replay.csv",
    )}
    data = dict(
        environment=env,
        fingerprint=fingerprint,
        main_margin=MARGIN,
        delta_min=.05,
        weighting="Market vega within each equally weighted expiry.",
        solver={k: v for k, v in core.SOLVER.items() if k != "max_nfev"},
        max_nfev=core.SOLVER["max_nfev"],
        fits={k: reuse(k) for k in REUSE},
        reference={},
    )
    if OUT.exists():
        previous = core.read(OUT)
        core.require(previous["fingerprint"] == fingerprint and previous["environment"] == env,
                     "Changed source, inputs, replay or environment")
        data = previous
    else:
        write_json(OUT, data)
    markets = [m for m in frozen if not frozen[m]["excluded"]]
    order = ["GLD 2024-03-28", "TLT+", "SPXW", "BTC Mar", "BTC Nov", "GLD", "TLT"]
    order.extend(m for m in markets if m not in order)
    jobs = [(FREE, True)] + [(label+"/"+m, False) for label in order if label in markets
                              for m in core.MODELS]
    jobs = [(k, f) for k, f in jobs if k not in data["reference" if f else "fits"]]
    print("Starting", len(jobs), "jobs on", workers, "workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(calibrate, k, f): (k, f) for k, f in jobs}
        for task in as_completed(pending):
            key, free = pending[task]
            r = task.result()
            data["reference" if free else "fits"][key] = r
            write_json(OUT, data)
            print(len(data["fits"]), key, "reference" if free else "", r["status"],
                  r.get("rmse_pp"), round(r["wall_s"], 1), len(r["attempts"]), flush=True)
    table = metrics(data["fits"])
    core.require(len(table) == 7*len(markets) and set(data["reference"]) == {FREE}, "Accounting")
    table.to_csv(HERE / "surface_metrics.csv", index=False)
    print(table.groupby(["model", "status"]).size(), flush=True)


class Locals(Enum):
    FIT = auto()


def run_local(local: Locals = Locals.FIT, workers: int = 8) -> None:
    if local != Locals.FIT:
        raise ValueError(local)
    fit(workers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    run_local(workers=cli.parse_args().workers)
