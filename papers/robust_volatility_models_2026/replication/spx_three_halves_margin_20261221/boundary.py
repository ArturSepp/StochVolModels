"""Audit the constrained optimum by reoptimising the three other coordinates at the exact floor."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .fit import (
    HERE,
    NAME,
    legacy,
    location,
    MARGINS,
    read,
    write,
    check,
    study,
    hf,
    core,
    lower_c,
    parameters,
)


def test_case(job):
    delta, label = job
    r = read(location(delta, label, "options"))
    surface = core.surface(study.HERE, label)
    x = np.asarray(r["x"])
    grid = [r["degree"], r["width_used"]]
    w = 100 * np.sqrt(surface.selected.weight.to_numpy())
    mid = surface.selected.mid_iv.to_numpy()

    def error(y, extra=0.0):
        s, rho, nu = y
        c = lower_c(nu, delta, rho) + extra
        par = parameters(NAME, r["physical"], [s, c, rho, nu])
        iv, _ = study.price(surface, par, grid, r["order"], shape=False)
        return w * (iv - mid)

    mask = [0, 2, 3]
    start = x[mask]
    bounds = np.array(r["bounds"])[:, mask]
    attempt = least_squares(error, start, bounds=bounds, **core.SOLVER)
    check(attempt.success, label)
    rmse = np.linalg.norm(attempt.fun)
    s, rho, nu = attempt.x
    floor = lower_c(nu, delta, rho)
    partial = (np.linalg.norm(error(attempt.x, 0.01)) - rmse) / 0.01
    pr = parameters(NAME, r["physical"], [s, floor, rho, nu])
    iv, _ = study.price(surface, pr, r["grids"][-1], 56, shape=True)
    gap = np.max(abs(w * (iv - mid) - attempt.fun) / w) * 100
    check(gap < study.TOL, label)
    return dict(
        market=label,
        margin=delta,
        fit_alpha=r["stationary"]["alpha"],
        rmse_pp=r["rmse_pp"],
        floor_rmse_pp=rmse,
        change=rmse - r["rmse_pp"],
        d_rmse_dc=partial,
        c=floor,
        nu=nu,
        rho=rho,
        sigma0=s,
        nfev=attempt.nfev,
        grid_gap_pp=gap,
    )


def run_local():
    start = perf_counter()
    work = [(d, label) for label in legacy.cases() for d in MARGINS]
    with ProcessPoolExecutor(max_workers=14) as pool:
        df = pd.DataFrame(pool.map(test_case, work))
    print(
        df[["market", "margin", "fit_alpha", "change", "d_rmse_dc", "nfev"]].to_string(index=False)
    )
    target = HERE / "option_boundary.csv"
    df.to_csv(target, index=False)
    write(
        HERE / "boundary_checks.json",
        dict(
            seconds=perf_counter() - start,
            inputs=hf.digests(
                [
                    Path(__file__),
                    HERE / "fit_record.json",
                    *[location(d, k, "options") for d, k in work],
                ]
            ),
            outputs=hf.digests([target]),
        ),
    )


if __name__ == "__main__":
    run_local()
