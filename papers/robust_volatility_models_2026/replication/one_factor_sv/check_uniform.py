"""Repository-only independent verification of the equal-strike exhibits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from stochvolmodels.models.heston.params import HestonParams
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.pricers.chebyshev_pricer import _operator
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVMethod

from .exhibits import STEMS, quotes, records
from .study import _chain, digest, quadrature, read, require, settings, width
from .validation import MESHES, legacy, reference


def projection(p, grid, times):
    """Compare raw (unguarded) eigenvector projection and direct matrix exponential."""
    op, cross, var, row = _operator(p, grid["degree"], grid["width"], 0.0)
    diag = np.diag_indices(len(var))
    phi = -.5+1j*quadrature(44)[0]
    assert len(phi) == 352 and len(times) == 4
    gaps = np.full((len(phi), len(times)), np.nan)
    for i, z in enumerate(phi):
        a = op - z * cross
        a[diag] += 0.5 * z * (1 + z) * var
        direct = np.array([row @ expm(t * a).sum(axis=1) for t in times])
        try:
            ev, u = np.linalg.eig(a)
            coeff = (row @ u) * np.linalg.solve(u, np.ones(len(var)))
            raw = (np.exp(np.outer(times, ev)) * coeff).sum(axis=1)
            gaps[i] = abs(raw - direct)
        except np.linalg.LinAlgError:
            continue
    bad = ~np.isfinite(gaps)
    worst = np.unravel_index(np.argmax(np.where(bad, -1, gaps)), gaps.shape)
    return dict(
        projections=gaps.size,
        nonfinite_projections=bad.sum(),
        nonfinite_frequencies=bad.any(axis=1).sum(),
        transform_max_gap=gaps[worst],
        worst_frequency=phi[worst[0]].imag,
        worst_days=365 * times[worst[1]],
    )


def verify(args):
    """Use the archived full quote pool and reprice at the original fixed parameters."""
    source, market = args
    (r, h, _, _), _ = records(source, market)
    q = quotes(source)
    c = _chain(market, [g for _, g in q.loc[q.market == market].groupby("ttm", sort=False)])
    p, hp = LogSvParams(**r["parameters"]), HestonParams(**h["parameters"])
    iv = np.asarray(q.loc[q.market == market, "Quadratic_iv"])
    hv = np.asarray(q.loc[q.market == market, "heston_iv"])
    pricer = OneFactorSVPricer()

    def model(params, grid):
        _, vol = pricer.compute_chain_prices_with_vols(
            c, params, method=SVMethod.CHEBYSHEV, settings=settings(56, *grid),
        )
        return np.concatenate(vol)

    def gap(x, y):
        v = 100*np.max(abs(x-y))
        require(np.isfinite(v), f"Invalid IV for {market}")
        return float(v)

    def invert(px):
        return np.concatenate(c.compute_model_ivols_from_chain_data(px))

    coarse, fine = [reference(c, p, "Quadratic", mesh) for mesh in MESHES]
    pde = invert([(4*b-a)/3 for a, b in zip(coarse, fine, strict=True)])
    heston = invert(reference(c, hp, "Heston"))
    check, final = [r[k]["grid"] for k in ("check", "final")]
    a, b = [model(p, (g["degree"], g["width"])) for g in (check, final)]
    hi = [model(hp, (n, w*width(hp, "Heston", n))) for n, w in ((96, 1.), (128, 1.15))]
    require(gap(pde, b) < .005 and gap(a, b) < .005, f"Uniform LogSV convergence: {market}")
    require(gap(b, iv) < .005 and gap(heston, hv) < .005, f"Uniform replay: {market}")
    return dict(market=market, quotes=len(iv), check_degree=check["degree"],
                check_width=check["width"], final_degree=final["degree"],
                final_width=final["width"], replay_gap_pp=gap(b, iv), grid_gap_pp=gap(a, b),
                pde_gap_pp=gap(pde, b), heston_analytic_gap_pp=gap(heston, hv),
                heston_collocation_gap_pp=max(gap(v, hv) for v in hi), heston_grid_gap_pp=gap(*hi),
                **legacy(c, p, b), **projection(p, final, c.ttms))


if __name__ == "__main__":
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--exhibits", type=Path, required=True)
    args = parser.parse_args()
    for name, expected in read(args.exhibits / "input_hashes.json").items():
        require(digest(args.source / name) == expected, name)
    with ProcessPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(verify, [(args.source, m) for m in STEMS]))
    df = pd.DataFrame(checks)
    df.to_csv(args.exhibits / "numerical_checks.csv", index=False, mode="x")
    print(df[["market", "quotes", "grid_gap_pp", "pde_gap_pp", "transform_max_gap"]])
