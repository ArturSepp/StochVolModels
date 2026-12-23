"""Check numerical resolution at the fitted vector, without reoptimising."""

from enum import Enum
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from .run_fits import FIELDS, HERE, Record, evaluate, fit_path, inputs, pilot

# The four independent perturbations of calibration_pde_20261029/run_pde.py.
GRIDS = {
    "space": pilot.PdeGrid(3201, 1024, 6., 64, 1600.),
    "time": pilot.PdeGrid(1601, 2048, 6., 64, 1600.),
    "domain": pilot.PdeGrid(2135, 1024, 8., 64, 1600.),
    "fourier": pilot.PdeGrid(1601, 1024, 6., 96, 2400.),
}


def check_one(job: tuple[str, str]) -> Record:
    label, name = job
    surface, heston, expansion = inputs(label)
    fit = pilot.read(fit_path(surface.case))
    x = np.array([fit["parameters"][key] for key in FIELDS])
    grid = GRIDS[name]
    refined = evaluate(surface, x, grid)
    final = fit["final"]
    gap = 100 * (pilot.flat(refined["ivols"]) - pilot.flat(final["ivols"]))
    price_gap = 1e4 * (pilot.flat(refined["prices"]) - pilot.flat(final["prices"]))
    worst = int(np.argmax(np.abs(gap)))
    df = pd.concat(surface.groups, ignore_index=True)
    baseline = final["rmse_pp"]
    value = refined["rmse_pp"]
    h = heston["final"]["rmse_pp"]
    e = expansion["final"]["rmse_pp"]
    r = expansion["pde"]["rmse_pp"]
    unchanged = all(np.sign(value - v) == np.sign(baseline - v) for v in (h, e, r))
    print(label, name, "score", value, "max IV change", abs(gap[worst]), flush=True)
    return {
        "market": label,
        "test": name,
        **asdict(grid),
        "reference_rmse_pp": baseline,
        "rmse_pp": value,
        "rmse_change_pp": value - baseline,
        "max_iv_change_pp": abs(gap[worst]),
        "worst_contract": df.contract.iloc[worst],
        "max_price_change_bpF": np.max(np.abs(price_gap)),
        "vs_heston_pp": value - h,
        "vs_expansion_pp": value - e,
        "vs_repriced_pp": value - r,
        "ranking_unchanged": unchanged,
    }


def _cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
    )
    return parser


class Locals(Enum):
    GRID_CHECKS = 1


def run_local(local: Locals, *, options=None):
    if local is not Locals.GRID_CHECKS:
        raise ValueError(f'Unknown local case: {local}')
    if options is not None:
        args = options
    elif __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_parser().parse_args()
    else:
        args = argparse.Namespace(
            workers=1,
        )
    jobs = [(label, test) for test in GRIDS for label in pilot.CASES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(check_one, jobs))
    pd.DataFrame(rows).to_csv(HERE / "grid_checks.csv", index=False)


if __name__ == '__main__':
    run_local(local=Locals.GRID_CHECKS)
