"""Second-order affine expansion at the fitted LogSV parameters of Table 4.

Check for *What Is a Robust Stochastic Volatility Model?* (Sepp and Rakhmonov), brief of
19 December 2026 (``agents/2026-12-19_SOL_BRIEF_expansion_check_logsv.md``). The 38 linear
and 38 quadratic LogSV fits of ``calibration_panel_20261217/fits.json`` are repriced with
the second-order expansion of Sepp and Rakhmonov (2023), IJTAF Eqs. (4.14) and (4.24),
through ``resolve_transform(p, method=SVMethod.AFFINE_EXPANSION)``.

``price`` copies ``calibration_panel_20261217/design.py::price``. Only the transform line
differs: the transform is an argument evaluated on the same maturities and the same 448
frequency nodes of ``quadrature(56)``. The capped-payoff inversion, the discount, the Black
inversion (``design.invert``) and the weights are unchanged. With the collocation transform
on the stored check grid the copy reproduces the reported ``iv`` (K1).

A failed expansion is recorded with the expiry and frequency of its exception and is not
replaced by collocation or the PDE. There is no refit, no new data and no change to the
quadrature or the package. The finite-difference reference stays the reference of Table 4.

Run in PowerShell from the repository root, with the checkout ``src`` first on PYTHONPATH
and one BLAS thread per process (``REPORT.md`` gives the full PowerShell block)::

    $mod = 'papers.robust_volatility_models_2026.replication.expansion_check_20261219'
    python -B -m "$mod.expansion_check" --workers 18
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum, auto
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
import scipy

import stochvolmodels as svm
from stochvolmodels.models.one_factor import factor_width
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from stochvolmodels.pricers.one_factor_sv import SVMethod, resolve_transform
from ..calibration_panel_20261217 import design
from ..one_factor_sv import study as core

HERE = Path(__file__).resolve().parent
FITS = design.HERE / "fits.json"
MODELS = ("Linear", "Quadratic")
ORDER = 56                       # 448 nodes, the finer check grid of Table 4
TOL = .005                       # tolerance of Section 5.4, vol points
COARSE = .05
K1_TOL = 1e-10                   # vol points
EXAMPLES = {
    "SPXW": "SPXW 15 Jul 2026",
    "GLD 2024-03-28": "GLD 28 Mar 2024",
    "TLT+": "TLT 2 Aug 2024",
    "BTC Mar": "BTC 4 Mar 2024",
}
ERRORS = (ArithmeticError, ValueError, np.linalg.LinAlgError)
LOCATION = re.compile(r"expiry=([-+.\deEinf]+), u=([-+.\deEinf]+)")
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS")
Transform = Callable[[object, np.ndarray, np.ndarray], np.ndarray]


def records() -> dict:
    """The 76 validated linear and quadratic LogSV records of Table 4."""
    fits = core.read(FITS)["fits"]
    out = {k: r for k, r in fits.items() if r["model"] in MODELS}
    core.require(len(out) == 76 and all(r["status"] == "validated" for r in out.values()),
                 "Expected 76 validated LogSV records")
    for model in MODELS:
        core.require(sum(r["model"] == model for r in out.values()) == 38, model)
    return out


def price(s: core.Surface, p: object, transform: Transform, order: int,
          shape: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Capped payoff in contract-forward units. No tail replacement."""
    c = s.chain
    u, du = core.quadrature(order)
    phi = -.5+1j*u
    weights = du/(np.pi*(u*u+.25))
    f = transform(p, c.ttms, phi)
    prices = []
    for k, cp, d, row in zip(c.strikes_ttms, c.optiontypes_ttms, c.discfactors, f, strict=True):
        cap = k*(np.exp(np.log(k)[:, None]*phi) @ (weights*row)).real
        prices.append(d*(np.where(cp == "C", 1., k)-cap))
    return design.invert(c, prices, shape), np.concatenate(prices)


def collocation(grid: list) -> Transform:
    """The transform line of ``design.price`` on a stored (degree, width) grid."""
    return lambda p, t, z: chebyshev_transform(p, t, z, grid=ChebyshevGrid(*grid))


def expansion(p: object) -> Transform:
    """Second-order expansion, IJTAF Eqs. (4.14) and (4.24), as the package resolves it."""
    return resolve_transform(p, method=SVMethod.AFFINE_EXPANSION)


def default_collocation(p: object) -> Transform:
    """Collocation at the package default grid: degree 80 and ``factor_width(p)``."""
    return resolve_transform(p, method=SVMethod.CHEBYSHEV)


def fitted(r: dict, x: list | None = None) -> object:
    """Model parameters with the historical speeds; linear LogSV has kappa2 = 0."""
    return core.parameters(r["model"], r["physical"], r["x"] if x is None else x)


def loadings(p: object, longest: float) -> dict:
    v = float(np.hypot(p.beta, p.volvol))
    return dict(sigma0=p.sigma0, theta=p.theta, kappa1=p.kappa1, kappa2=p.kappa2,
                beta=p.beta, volvol=p.volvol, v=v, T=longest, v2T=v*v*longest)


def failure(exc: Exception) -> dict:
    """Keep the message and parse the first failing expiry and frequency where given."""
    hit = LOCATION.search(str(exc))
    return dict(
        status="failed",
        error=f"{type(exc).__name__}: {exc}",
        fail_expiry=float(hit[1]) if hit else np.nan,
        fail_u=float(hit[2]) if hit else np.nan,
    )


def check_k1(key: str, r: dict) -> dict:
    """K1. The copied function with collocation on the stored check grid."""
    s = core.surface(design.HERE, r["market"])
    p = fitted(r)
    stored = {k: v for k, v in r["parameters"].items() if k in ("sigma0", "theta", "kappa1",
                                                                  "kappa2", "beta", "volvol")}
    core.require(all(np.isclose(getattr(p, k), v, rtol=0, atol=0) for k, v in stored.items()),
                 f"{key} parameters differ from the record")
    iv, _ = price(s, p, collocation(r["grids"][-1]), ORDER)
    return dict(key=key, k1_max_diff_pp=float(100*np.max(abs(iv-np.asarray(r["iv"])))))


def reprice(key: str, r: dict) -> dict:
    """W1 step 2. Expansion against the reported and the finite-difference IV."""
    s = core.surface(design.HERE, r["market"])
    p = fitted(r)
    z = s.selected
    row = dict(key=key, market=r["market"], date=r["date"], model=r["model"],
               example=EXAMPLES.get(r["market"], ""), quotes=len(z),
               **loadings(p, float(s.chain.ttms.max())), A_reported=r["rmse_pp"])
    start = perf_counter()
    try:
        iv, _ = price(s, p, expansion(p), ORDER)
    except ERRORS as exc:
        row.update(failure(exc), seconds=perf_counter()-start)
        return row
    row.update(status="ok", error="", fail_expiry=np.nan, fail_u=np.nan,
               seconds=perf_counter()-start)
    w = z.weight.to_numpy()
    for name, field in (("iv", "iv"), ("ref", "reference_iv")):
        e = iv-np.asarray(r[field])
        row[f"max_gap_{name}_pp"] = float(100*np.max(abs(e)))
        row[f"rms_gap_{name}_pp"] = float(100*np.sqrt(w @ e**2))
    gap = 100*abs(iv-np.asarray(r["iv"]))
    worst = int(np.argmax(gap))
    a = design.score(s, iv)["rmse_pp"]
    row.update(
        A_expansion=float(a),
        dA=float(a-r["rmse_pp"]),
        above_0005=int((gap > TOL).sum()),
        above_005=int((gap > COARSE).sum()),
        worst_ttm=float(z.ttm.iloc[worst]),
        worst_moneyness=float(z.strike.iloc[worst]/z.forward_price.iloc[worst]),
        worst_type=str(z.optiontype.iloc[worst]),
    )
    return row


def sensitivity(key: str, r: dict) -> list[dict]:
    """W1 step 3. Fitted against historical loadings, expansion against default collocation.

    Historical loadings that violate the martingale restriction of the model (linear
    LogSV requires beta <= kappa2 = 0) are recorded as inadmissible and not priced.
    """
    s = core.surface(design.HERE, r["market"])
    h = r["physical"]
    longest = float(s.chain.ttms.max())
    rows = []
    for case, x in (("fitted", r["x"]), ("historical", [*r["x"][:2], h["beta"], h["epsilon"]])):
        p = fitted(r, x)
        row = dict(key=key, market=r["market"], example=EXAMPLES[r["market"]],
                   model=r["model"], loadings=case, **loadings(p, longest), grid_degree=80)
        rows.append(row)
        try:
            row["grid_width"] = float(factor_width(p))
        except ValueError as exc:
            row.update(failure(exc), failed="inadmissible")
            continue
        try:
            col, _ = price(s, p, default_collocation(p), ORDER)
            check, _ = price(s, p, collocation(r["grids"][-1]), ORDER)
        except ERRORS as exc:
            row.update(failure(exc), failed="collocation")
            continue
        row["collocation_grid_diff_pp"] = float(100*np.max(abs(col-check)))
        try:
            iv, _ = price(s, p, expansion(p), ORDER)
        except ERRORS as exc:
            row.update(failure(exc), failed="expansion")
            continue
        e = iv-col
        row.update(status="ok", error="", failed="",
                   max_gap_pp=float(100*np.max(abs(e))),
                   rms_gap_pp=float(100*np.sqrt(s.selected.weight.to_numpy() @ e**2)),
                   above_0005=int((100*abs(e) > TOL).sum()),
                   above_005=int((100*abs(e) > COARSE).sum()))
    return rows


def pool(fn: Callable, jobs: dict, workers: int, label: str) -> list:
    """Run one job per record; print progress in completion order."""
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending = {ex.submit(fn, k, r): k for k, r in jobs.items()}
        for i, task in enumerate(as_completed(pending), 1):
            out.append(task.result())
            print(label, i, len(pending), pending[task], flush=True)
    return out


def environment() -> dict:
    root = HERE.parents[3]
    core.require((root / "src").resolve() in Path(svm.__file__).resolve().parents,
                 "Use checkout src on PYTHONPATH")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root).decode().strip()
    return dict(commit=commit, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, package=svm.__version__,
                fits=core.digest(FITS), threads={n: os.environ.get(n) for n in THREADS})


def run_k1(fits: dict, workers: int) -> pd.DataFrame:
    frame = pd.DataFrame(pool(check_k1, fits, workers, "K1"))
    worst = float(frame.k1_max_diff_pp.max())
    print("K1 largest |collocation copy - iv| in pp:", worst, flush=True)
    core.require(len(frame) == 76 and worst <= K1_TOL, "K1 failed. Stop.")
    return frame


def run_w1(fits: dict, workers: int, k1: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    start = perf_counter()
    rows = pool(reprice, fits, workers, "W1")
    wall = perf_counter()-start
    frame = pd.DataFrame(rows).merge(k1, on="key", validate="one_to_one")
    frame = frame.sort_values(["model", "market"]).reset_index(drop=True)
    ok = frame.status == "ok"
    numbers = [c for c in frame if "gap" in c] + ["A_expansion", "dA"]
    finite = bool(np.isfinite(frame.loc[ok, numbers].to_numpy(dtype=float)).all())
    counts = {m: {s: int(n) for s, n in g.status.value_counts().items()}
              for m, g in frame.groupby("model")}
    print("K2 finite", finite, "counts", counts, flush=True)
    core.require(finite and all(sum(c.values()) == 38 for c in counts.values())
                 and set(counts) == set(MODELS), "K2 failed")
    frame.to_csv(HERE / "expansion_gaps.csv", index=False)
    k3 = dict(wall_s=wall, sum_fit_s=float(frame.seconds.sum()),
              median_fit_s=float(frame.seconds.median()), max_fit_s=float(frame.seconds.max()),
              workers=workers)
    print("K3", k3, flush=True)
    return frame, dict(K2=dict(finite=finite, counts=counts), K3=k3)


def run_sensitivity(fits: dict, workers: int) -> pd.DataFrame:
    jobs = {k: r for k, r in fits.items() if r["market"] in EXAMPLES}
    core.require(len(jobs) == 8, "Four examples, two models")
    rows = [row for out in pool(sensitivity, jobs, workers, "S") for row in out]
    frame = pd.DataFrame(rows)
    frame["example"] = pd.Categorical(frame.example, list(EXAMPLES.values()))
    frame = frame.sort_values(["example", "model", "loadings"]).reset_index(drop=True)
    frame.to_csv(HERE / "sensitivity.csv", index=False)
    return frame


def figure(frame: pd.DataFrame) -> None:
    """Largest gap of each ok fit against v^2 T, log axes, line at the 0.005 tolerance."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7., 4.6))
    for model, marker, colour in (("Linear", "o", "tab:blue"), ("Quadratic", "s", "tab:red")):
        g = frame.loc[(frame.model == model) & (frame.status == "ok")]
        ax.scatter(g.v2T, g.max_gap_iv_pp, marker=marker, s=34, facecolors="none",
                   edgecolors=colour, linewidths=1.2, label=f"{model} LogSV ({len(g)} fits)")
    ax.axhline(TOL, color="black", ls="--", lw=1., label="0.005 points (Section 5.4)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [.25, .5, 1., 2., 4.]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(r"$v^2 T$ with $v=\sqrt{\beta^2+\mathrm{volvol}^2}$, $T$ the longest expiry")
    ax.set_ylabel("Largest |expansion IV - reported IV| (vol points)")
    ax.set_title("Second-order expansion at the fitted LogSV parameters of Table 4", fontsize=10)
    ax.grid(True, which="both", lw=.3, alpha=.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(HERE / "gap_vs_v2T.png", dpi=160)
    plt.close(fig)


def summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, g in frame.groupby("model"):
        ok = g.loc[g.status == "ok"]
        rows.append(dict(
            model=model, ok=len(ok), failed=int((g.status != "ok").sum()),
            at_most_0005=int((ok.max_gap_iv_pp <= TOL).sum()),
            at_most_005=int((ok.max_gap_iv_pp <= COARSE).sum()),
            above_005=int((ok.max_gap_iv_pp > COARSE).sum()),
            median_max_gap=ok.max_gap_iv_pp.median(), largest_max_gap=ok.max_gap_iv_pp.max(),
            median_dA=ok.dA.median(), largest_abs_dA=ok.dA.abs().max(),
        ))
    return pd.DataFrame(rows)


class Locals(Enum):
    ALL = auto()
    K1 = auto()
    EXPANSION = auto()
    SENSITIVITY = auto()
    FIGURE = auto()


def run_local(local: Locals = Locals.ALL, workers: int = 8) -> None:
    fits = records()
    if local == Locals.K1:
        run_k1(fits, workers)
    elif local in (Locals.ALL, Locals.EXPANSION):
        env = environment()
        k1 = run_k1(fits, workers)
        frame, checks = run_w1(fits, workers, k1)
        checks = dict(environment=env, K1=dict(largest_pp=float(k1.k1_max_diff_pp.max()),
                                               tolerance_pp=K1_TOL), **checks)
        (HERE / "checks.json").write_text(json.dumps(checks, indent=1) + "\n", "utf-8")
        figure(frame)
        print(summary(frame).to_string(), flush=True)
        if local == Locals.ALL:
            print(run_sensitivity(fits, workers).to_string(), flush=True)
    elif local == Locals.SENSITIVITY:
        print(run_sensitivity(fits, workers).to_string(), flush=True)
    elif local == Locals.FIGURE:
        frame = pd.read_csv(HERE / "expansion_gaps.csv")
        figure(frame)
        print(summary(frame).to_string(), flush=True)
    else:
        raise ValueError(local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--local", choices=[m.name for m in Locals], default=Locals.ALL.name)
    args = cli.parse_args()
    run_local(local=Locals[args.local], workers=args.workers)
