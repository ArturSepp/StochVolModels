"""Check numerical resolution at the fitted vector, without reoptimising."""

from enum import Enum
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from ..calibration_pde_fixed_kappa_20261216.grid_checks import GRIDS
from .run_fits import FIELDS, HERE, LABELS, Record, evaluate, fit_path, inputs, pilot, previous


def check_one(job: tuple[str, str]) -> Record:
    label, name = job
    surface, heston, expansion, cap3, old = inputs(label)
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
    # Use the same grid in all three PDE fits. The cap-8 checks include cap 3.
    checks = pd.read_csv(previous.HERE / "grid_checks.csv")
    match = checks.loc[(checks.market == label) & (checks.test == name)]
    if len(match) != 1:
        raise ValueError(f"Expected one cap-8 grid check for {label} {name}")
    old_row = match.iloc[0]
    for field, setting in asdict(grid).items():
        np.testing.assert_allclose(old_row[field], setting)
    np.testing.assert_allclose(old_row.reference_rmse_pp, old["final"]["rmse_pp"])
    np.testing.assert_allclose(
        old_row.cap3_same_grid_rmse_pp,
        old_row.rmse_pp - old_row.vs_cap3_same_grid_pp,
    )
    np.testing.assert_allclose(
        old_row.reference_rmse_pp - old_row.vs_cap3_same_grid_pp
        + old_row.cap_difference_shift_pp,
        cap3["final"]["rmse_pp"],
    )
    cap_gap = baseline - old["final"]["rmse_pp"]
    matched_gap = value - old_row.rmse_pp
    unchanged = np.sign(value - h) == np.sign(baseline - h)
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
        "heston_ranking_unchanged": unchanged,
        "cap3_same_grid_rmse_pp": old_row.cap3_same_grid_rmse_pp,
        "vs_cap3_same_grid_pp": value - old_row.cap3_same_grid_rmse_pp,
        "cap8_same_grid_rmse_pp": old_row.rmse_pp,
        "vs_cap8_same_grid_pp": matched_gap,
        "cap8_difference_shift_pp": matched_gap - cap_gap,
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
    jobs = [(label, test) for test in GRIDS for label in LABELS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(check_one, jobs))
    pd.DataFrame(rows).to_csv(HERE / "grid_checks.csv", index=False)


if __name__ == '__main__':
    run_local(local=Locals.GRID_CHECKS)
