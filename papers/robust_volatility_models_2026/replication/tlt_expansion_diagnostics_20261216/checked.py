"""Checked spectral pricing for the frozen TLT chains, with an explicit PDE fallback.

No reference prices or IVs are passed to the decision rule. This implementation
is a study prototype, with the same H=1/2, flat-backbone conventions as the pilot.
"""
from __future__ import annotations

from dataclasses import asdict
from enum import Enum
from time import perf_counter

import numpy as np
import pandas as pd

from .diagnose import HERE, gaussian_grid, pilot, prices
from .path_checks import checks
from .spectral import transform
from .stress import BOUNDS, FIELDS, LABELS, load, reference
from .validate import cases

TOLERANCE_PP = .005


def trial(s, p, degree, width):
    """Reject invalid individual transforms or chains. Never clip or exclude a quote."""
    phi, w = gaussian_grid(64, 1600.)
    f, stats = transform(p, s.chain.ttms, phi, degree, width)
    if (stats["max_modulus"] > 1+1e-8 or stats["peak_real_eigenvalue"] > 1e-8
            or stats["initial_residual"] > 1e-9 or stats["max_sum_abs_weights"] > 1e5):
        raise ArithmeticError("Transform stability check")
    px = prices(s, p, phi, w, f)
    for i, values in enumerate(px):
        strikes = s.chain.strikes_ttms[i]
        types = s.chain.optiontypes_ttms[i]
        calls = values/s.chain.discfactors[i] + np.where(types == "C", 0., 1.-strikes)
        if not np.all(np.isfinite(calls)) or np.any(calls <= np.maximum(1.-strikes, 0.)):
            raise ArithmeticError("Missing or nonpositive time value")
        k, inverse = np.unique(strikes, return_inverse=True)
        c = np.array([calls[inverse == j].mean() for j in range(len(k))])
        slopes = np.diff(c)/np.diff(k)
        if (np.max(abs(c[inverse]-calls)) > 1e-10 or np.max(calls) >= 1.
                or np.any(slopes > 1e-9) or np.any(slopes < -1.-1e-9)
                or np.any(np.diff(slopes) < -1e-9)):
            raise ArithmeticError("Call parity, upper bound, monotonicity or convexity")
    iv = pilot.invert(s.chain, px)
    if not np.isfinite(iv).all() or np.any(iv <= 0):
        raise ArithmeticError("Black inversion")
    return px, iv


def gap(a, b):
    """Maximum IV distance in percentage points, using every strike."""
    return float(100*np.max(abs(a-b)))


def checked_chain(surface, x):
    """Evaluate one fixed-speed vector without access to its reference solution.

    Use same-domain degree refinement as well as a domain change. The
    a posteriori tolerance is empirical, not a bound on the true pricing error.
    """
    x = np.asarray(x, float)
    if (x.shape != BOUNDS[0].shape or not np.isfinite(x).all()
            or np.any(x < BOUNDS[0]) or np.any(x > BOUNDS[1])):
        raise ValueError(f"Expected an in-bounds vector ordered as {FIELDS}")
    if surface.case.label not in LABELS:
        raise ValueError("Only the TLT pair is supported")
    p = pilot.parameters(surface, "LogSV", x)
    t = perf_counter()
    info = {}
    try:
        _, a = trial(surface, p, 48, 4.)
        px, b = trial(surface, p, 80, 4.)
        _, c = trial(surface, p, 80, 5.)
        info.update(degree_gap_pp=gap(a, b), domain_gap_pp=gap(b, c))
        if max(info.values()) <= TOLERANCE_PP:
            return px, b, dict(info, route="80/4", seconds=perf_counter()-t)
        px, d = trial(surface, p, 96, 4.)
        _, e = trial(surface, p, 128, 5.)
        info.update(refined_degree_gap_pp=gap(b, d), refined_domain_gap_pp=gap(d, e))
        if max(gap(b, d), gap(d, e)) <= TOLERANCE_PP:
            return px, d, dict(info, route="96/4", seconds=perf_counter()-t)
        raise ArithmeticError("Resolution disagreement")
    except (ArithmeticError, np.linalg.LinAlgError, ValueError) as exc:
        ref = reference.evaluate(surface, x, pilot.GRID)
        return ref["prices"], pilot.flat(ref["ivols"]), dict(
            info, route="PDE", reason=str(exc), seconds=perf_counter()-t,
        )


class Locals(Enum):
    ALL = 1


def run_local(local: Locals = Locals.ALL):
    """Check all original, perturbed and intermediate parameter sets."""
    if local is not Locals.ALL:
        raise ValueError(local)
    rows, quotes = [], []
    for label in LABELS:
        s, _ = load(label)
        for name, x, ref in [*cases(label, False), *cases(label, True), *checks(label)]:
            assert ref["grid"] == asdict(pilot.GRID)
            px, iv, decision = checked_chain(s, x)
            delta = 100*(iv-pilot.flat(ref["ivols"]))
            q = pd.concat(s.groups, ignore_index=True)[["contract", "expiry", "ttm", "strike"]]
            q.insert(0, "market", label)
            q.insert(1, "scenario", name)
            q["route"] = decision["route"]
            q["premium"] = pilot.flat(px)
            q["reference_premium"] = pilot.flat(ref["prices"])
            q["iv"] = iv
            q["reference_iv"] = pilot.flat(ref["ivols"])
            q["gap_pp"] = delta
            quotes.append(q)
            entry = dict(
                market=label, scenario=name, **dict(zip(FIELDS, x, strict=True)), **decision,
                n=len(q), max_gap_pp=np.max(abs(delta)), above_005=int(np.sum(abs(delta) > .05)),
                rms_gap_pp=np.linalg.norm(np.sqrt(s.weights)*delta),
                market_rmse_pp=pilot.score(s, iv)["rmse_pp"], pde_rmse_pp=ref["rmse_pp"],
                worst=q.contract.iloc[np.argmax(abs(delta))],
            )
            rows.append(entry)
            print(label, name, entry["route"], entry["max_gap_pp"], flush=True)
        pd.DataFrame(rows).to_csv(HERE / "checked_summary.csv", index=False)
        pd.concat(quotes, ignore_index=True).to_csv(HERE / "checked_quotes.csv", index=False)


if __name__ == '__main__':
    run_local(local=Locals.ALL)

