"""Refine the candidates closest to the moment floor at exact equality."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from ..spx_three_halves_margin_20261221 import boundary as prior
from .fit import HERE, DELTA, RECORD, spx, location, hf, check, write, study
from .compare import frame, audit, save


def refine(label):
    with patch.object(prior, "location", location):
        return prior.test_case((DELTA, label))


def run_local(workers=10):
    t = perf_counter()
    audit.verify_hashes(HERE / "comparison_checks.json")
    audit.verify_hashes(spx.HERE / "boundary_checks.json")
    q = frame(HERE / "options_comparison.csv")
    q = q[q.new_alpha <= 2 + DELTA + 0.00005].copy()
    path = spx.HERE / "option_boundary.csv"
    spxrows = frame(path)
    spxrows = spxrows[(spxrows.margin == DELTA) & spxrows.market.isin(q.market)]
    labels = q.loc[q.asset != "SPX", "market"].tolist()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pd.DataFrame(pool.map(refine, labels))
    controls = q[["market", "date", "asset", "new_alpha", "new_rmse_pp"]].merge(
        pd.concat([spxrows, rows]), on="market", validate="one_to_one"
    )
    check(len(controls) == len(q), "Exact-floor coverage")
    np.testing.assert_allclose(controls.new_alpha, controls.fit_alpha, rtol=0, atol=1e-12)
    np.testing.assert_allclose(controls.new_rmse_pp, controls.rmse_pp, rtol=0, atol=1e-10)
    np.testing.assert_allclose(2 + 2 * controls.c / controls.nu**2, 2 + DELTA, rtol=0, atol=1e-12)
    check(controls.grid_gap_pp.max() < study.TOL, "Refined price check")
    print(
        controls.groupby("asset").agg(
            {"change": ["size", "min", "max"], "d_rmse_dc": "min", "grid_gap_pp": "max"}
        )
    )
    print(
        controls.nlargest(5, "new_alpha")[["market", "new_alpha", "change", "d_rmse_dc"]].to_string(
            index=False
        )
    )
    output = save(controls, "boundary")
    inputs = [
        Path(__file__),
        Path(prior.__file__),
        RECORD,
        HERE / "comparison_checks.json",
        path,
        *[location(DELTA, k, "options") for k in q.market],
    ]
    write(
        HERE / "boundary_checks.json",
        dict(inputs=hf.digests(inputs), outputs=hf.digests([output]), seconds=perf_counter() - t),
    )


if __name__ == "__main__":
    run_local()
