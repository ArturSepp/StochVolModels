"""Convergence, fixed-vector prices and nearby checks for the spectral prototype."""
from __future__ import annotations

from dataclasses import asdict
from enum import Enum
from time import perf_counter

import numpy as np
import pandas as pd

from .diagnose import HERE, LAST, gaussian_grid, metrics, pilot, prices
from .spectral import transform
from .stress import FIELDS, LABELS, changes, load, target, vector

# 'fast' and 'wide' are the two main checks. The others separate resolution,
# domain width and Fourier quadrature effects.
TESTS = {
    "low": (24, 4., 64, 1600.),
    "fast": (48, 4., 64, 1600.),
    "degree": (80, 4., 64, 1600.),
    "wide": (80, 5., 64, 1600.),
    "fourier": (80, 5., 96, 2400.),
    "extended": (112, 6., 64, 1600.),
}


def cases(label, stress):
    """Identify each independent reference, rejecting misaligned inputs."""
    s, direct = load(label)
    if not stress:
        yield "direct", vector(direct), direct["final"]
        return
    old = pilot.read(LAST / f"{s.case.stem}_expansion_fit.json")
    assert old["input_hashes"] == s.hashes and old["physical"] == s.hist
    yield "expansion_fit", vector(old), old["pde"]
    for name in changes(vector(direct)):
        _, x, path = target(label, name)
        r = pilot.read(path)
        assert r["snapshot"] == label and r["name"] == name and r["input_hashes"] == s.hashes
        assert r["physical"] == s.hist
        np.testing.assert_equal(r["parameters"], dict(zip(FIELDS, x, strict=True)))
        yield name, x, r["final"]


def check(s, scenario, x, ref, tests):
    """Include every quote and compare model IVs directly, before computing market fit."""
    p = pilot.parameters(s, "LogSV", x)
    assert asdict(pilot.GRID) == ref["grid"]
    q = pd.concat(s.groups, ignore_index=True)[["contract", "expiry", "strike", "optiontype"]]
    q.insert(0, "market", s.case.label)
    q.insert(1, "scenario", scenario)
    q["pde_iv"] = pilot.flat(ref["ivols"])
    q["pde_premium"] = pilot.flat(ref["prices"])
    q["mid_iv"] = s.mid
    rows = []
    for test in tests:
        degree, width, order, cutoff = TESTS[test]
        phi, w = gaussian_grid(order, cutoff)
        t = perf_counter()
        f, diagnostics = transform(p, s.chain.ttms, phi, degree, width)
        px = prices(s, p, phi, w, f)
        elapsed = perf_counter()-t
        score, iv = metrics(s, px, ref)
        q[test+"_iv"] = iv
        q[test+"_premium"] = pilot.flat(px)
        q[test+"_gap_pp"] = 100*(iv-q.pde_iv)
        gap = q[test+"_gap_pp"].abs()
        diff = (q[test+"_premium"]-q.pde_premium).abs()
        row = dict(
            market=s.case.label, scenario=scenario, test=test, degree=degree,
            width=width, order=order, cutoff=cutoff, seconds=elapsed,
            **dict(zip(FIELDS, x, strict=True)), **diagnostics, **score,
            pde_rmse_pp=ref["rmse_pp"], max_price_gap_bp_forward=1e4*diff.max(),
            worst=q.loc[gap.idxmax(), "contract"] if gap.notna().all() else None,
            pass_005=bool(
                score["max_gap_pp"] <= .05 and diagnostics["max_modulus"] <= 1+1e-8
                and diagnostics["initial_residual"] < 1e-10
            ),
        )
        print(s.case.label, scenario, test, "max gap", score["max_gap_pp"], flush=True)
        rows.append(row)
    return q, rows


def controls():
    """Constant-vol limit, contour symmetry, and the initial value at positive diffusion."""
    from dataclasses import replace

    for label in LABELS:
        s, d = load(label)
        p = pilot.parameters(s, "LogSV", vector(d))
        z, _ = gaussian_grid(16, 1600.)
        v, _ = transform(p, np.r_[0., s.chain.ttms], np.r_[z, z.conj()])
        np.testing.assert_allclose(v[0], 1., atol=1e-11, rtol=0)
        np.testing.assert_allclose(v[:, :len(z)], v[:, len(z):].conj(), atol=1e-10, rtol=0)
        # Let both volatility loadings tend to zero at a stationary initial level.
        flat = replace(p, theta=p.sigma0, beta=0., volvol=1e-7, kappa1=0., kappa2=0.)
        v, _ = transform(flat, s.chain.ttms, z)
        exact = np.exp(.5*p.sigma0**2*s.chain.ttms[:, None]*z*(z+1))
        np.testing.assert_allclose(v, exact, atol=1e-10, rtol=0)
    print("Passed initial, conjugacy and Black limit controls", flush=True)


class Locals(Enum):
    BASE = 1
    STRESS = 2


def run_local(local=Locals.BASE):
    """Write separate results for the targets and additional robustness tests."""
    stress = local == Locals.STRESS
    prefix = "stress" if stress else "spectral"
    if not stress:
        controls()
    tests = ["fast", "wide"] if stress else list(TESTS)
    frames, rows = [], []
    for label in LABELS:
        s, _ = load(label)
        for name, x, ref in cases(label, stress):
            q, data = check(s, name, x, ref, tests)
            frames.append(q)
            rows.extend(data)
    pd.concat(frames, ignore_index=True).to_csv(HERE / f"{prefix}_quotes.csv", index=False)
    pd.DataFrame(rows).to_csv(HERE / f"{prefix}_summary.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    run_local(Locals.STRESS if args.stress else Locals.BASE)

