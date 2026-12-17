"""Replay the Chebyshev note's fixed-parameter quadratic LogSV checks.

The default command reproduces the 53-row TLT+ CSV. Pass --all to include all
six vega-weighted fits and --summary FILE to save one row per surface. The
frequency CSV goes to stdout and progress to stderr. No fits are changed.
"""

import argparse
from enum import Enum, auto
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from stochvolmodels.models.logsv.affine_expansion import (
    ExpansionOrder,
    func_a_ode_quadratic_terms,
    func_rhs,
)
from stochvolmodels.models.one_factor import LogSvParams
from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from ..calibration_section_20261216 import make_exhibits as checks
from . import study


MESHES = ((900, 144), (1800, 288))


def contributions(p: LogSvParams, t: float, u: float, method: str) -> np.ndarray:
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
    """Compare the short expiry on the half-contour before any strike inversion."""
    u = np.unique(np.r_[0:101:2., 1., 5.])
    phi = -0.5 + 1j*u
    t = times[0]
    low, high = [chebyshev_transform(p, times, phi, grid=g)[0] for g in grids]
    coarse, fine = [checks.ref.pde(p, "Quadratic", t, phi, *m) for m in MESHES]
    reference = (4*fine - coarse)/3
    terms = np.array([contributions(p, t, v, "DOP853") for v in u])
    log_mod = terms.sum(axis=1)
    bdf = np.array([contributions(p, t, v, "BDF").sum() for v in u])
    rows = pd.DataFrame({
        "u": u, "chebyshev": abs(high), "expansion": np.exp(log_mod),
        "pde": abs(reference), "log_expansion": log_mod,
        "grid_abs_modulus_gap": abs(abs(high) - abs(low)),
        "ode_rel_modulus_gap": abs(np.expm1(bdf - log_mod)),
        "pde_complex_gap": abs(high - reference),
        **{f"real_term_{j}": v for j, v in enumerate(terms.T)},
    })
    if not np.isfinite(rows.to_numpy()).all():
        raise ArithmeticError("Non-finite frequency diagnostic")
    print("Expiry in days", t*365, "grids", grids, file=sys.stderr)
    rows["crossing_u"] = np.nan
    crossings = np.flatnonzero((log_mod[:-1] <= 0) & (log_mod[1:] > 0))
    for i in crossings:
        root = brentq(lambda v: contributions(p, t, v, "DOP853").sum(), u[i], u[i+1])
        rows.loc[i+1, "crossing_u"] = root
        print("Upward crossing", u[i], u[i+1], root, file=sys.stderr)
    for key in ("grid_abs_modulus_gap", "ode_rel_modulus_gap", "pde_complex_gap"):
        print("Maximum", key, rows[key].max(), file=sys.stderr)
    return rows


def premiums(s, p, grids, fit):
    """Reprice the full chain and check the stored IVs and strict Black bounds."""
    low, high = [checks.package_iv(s, p, grid) for grid in grids]
    coarse, fine = [checks.ref.price(s, p, "Quadratic", m) for m in MESHES]
    ref = checks.price_iv(s, [(4*y - x)/3 for x, y in zip(coarse, fine, strict=True)])
    np.testing.assert_allclose(high, fit["iv"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(ref, fit["reference_iv"], atol=1e-10, rtol=0)
    result = checks.expansion(s, p, high)
    accounted = sum(result["expansion_" + k] for k in (
        "unpriced", "invalid_premiums", "failed_iv", "valid"
    ))
    if accounted != len(high):
        raise ValueError("Expansion outcomes do not cover the full chain")
    result.update(quotes=len(high), grid_iv_gap_pp=checks.gap(low, high),
                  pde_iv_gap_pp=checks.gap(ref, high))
    print("Chain", result, file=sys.stderr)
    return result


class Locals(Enum):
    SWEEP = auto()
    FULL = auto()


def _surface(market, fit, local):
    """Use the exact fitted vector and grids for one frozen surface."""
    s, _ = study.load(market)
    if (fit["status"] != "validated" or fit["source"] != s.hashes
            or fit["date"] != s.case.date or fit["quotes"] != len(s.mid)
            or fit["market"] != market or fit["model"] != "Quadratic"):
        raise ValueError(f"The {market} fit and frozen chain do not match")
    p = study.base.params(s, "Quadratic", fit["x"])
    if any(getattr(p, k) != v for k, v in fit["parameters"].items()):
        raise ValueError("Reconstructed parameters differ from the fitted vector")
    grids = [ChebyshevGrid(*g) for g in fit["grids"]]
    print(market, fit["date"], file=sys.stderr, flush=True)
    rows = sweep(p, s.chain.ttms, grids)
    meta = dict(market=market, date=fit["date"], days=365*s.chain.ttms[0])
    crossings = rows["crossing_u"].dropna()
    gap = abs(rows["expansion"] - rows["chebyshev"])
    summary = dict(
        **meta, observations=len(rows), breaches=int((rows["log_expansion"] > 0).sum()),
        first_crossing_u=crossings.iloc[0] if len(crossings) else np.nan,
        max_modulus_gap=gap.max(), max_gap_u=rows.loc[gap.idxmax(), "u"],
        check_degree=grids[0].degree, check_width=grids[0].width,
        final_degree=grids[1].degree, final_width=grids[1].width,
    )
    for column in ("grid_abs_modulus_gap", "ode_rel_modulus_gap", "pde_complex_gap"):
        summary["max_" + column] = rows[column].max()
    selected = rows.set_index("u")
    for u in (40, 80, 100):
        for column in ("chebyshev", "expansion"):
            summary[f"{column}_{u}"] = selected.at[u, column]
    if local == Locals.FULL:
        summary.update(premiums(s, p, grids, fit))
    return rows.assign(**meta), summary


def _run(markets, local, summary_path=None):
    """Keep the original TLT+ columns for a single-surface run."""
    if local not in (Locals.SWEEP, Locals.FULL):
        raise ValueError(local)
    fits = study.pilot.read(study.OUT)["fits"]
    results = [_surface(m, fits[m + "/Quadratic"], local) for m in markets]
    frames, records = zip(*results)
    rows = pd.concat(frames, ignore_index=True)
    labels = ["market", "date", "days"]
    if len(markets) == 1:
        rows = rows.drop(columns=labels + ["crossing_u"])
    else:
        rows = rows[labels + [c for c in rows if c not in labels]]
    if summary_path is not None:
        pd.DataFrame(records).to_csv(summary_path, index=False, lineterminator="\n")
    rows.to_csv(sys.stdout, index=False, lineterminator="\n")


def run_local(local=Locals.FULL):
    """Replay the TLT+ worked example."""
    _run(("TLT+",), local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all", action="store_true", help="run all six surfaces")
    cli.add_argument("--summary", type=Path, help="write per-surface results to a CSV file")
    args = cli.parse_args()
    _run(study.MARKETS if args.all else ("TLT+",), Locals.FULL, args.summary)
