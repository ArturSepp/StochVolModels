"""Reprice the old surface along a specified path to the new constrained fit."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd

from .fit import (
    HERE,
    NAME,
    BASE,
    REPO,
    h,
    hf,
    core,
    study,
    check,
    lower_c,
    location,
    spx,
    read,
    write,
    INPUTS as SOURCE,
    DELTA,
)

MARGINS = (DELTA,)


def prices(item):
    label, base = item
    surface = core.surface(study.HERE, label)
    old = base["parameters"]
    x = [np.sqrt(old["v0"]), old["c"], old["rho"], old["volvol"]]

    def value(a, c):
        par = spx.parameters(NAME, dict(kappa=a), [x[0], c, x[2], x[3]])
        iv, _ = study.price(
            surface, par, [base["degree"], base["width_used"]], base["order"], shape=True
        )
        return iv, study.score(surface, iv)["rmse_pp"]

    iv, rmse = value(old["a"], old["c"])
    check(abs(rmse - base["rmse_pp"]) < 1e-7, label)
    replay = 100 * abs(iv - np.array(base["iv"])).max()
    check(replay < 1e-6, label)
    rows = []
    for delta in MARGINS:
        a = read(location(delta, label, "history"))["speed"]
        floor = lower_c(x[3], delta, x[2])
        c = max(old["c"], floor)
        _, speed = value(a, old["c"])
        _, projected = value(a, c) if c > old["c"] else (iv, speed)
        rows.append(
            dict(
                market=label,
                date=base["date"],
                margin=delta,
                replay_max_pp=replay,
                old_a=old["a"],
                updated_a=a,
                old_c=old["c"],
                projected_c=c,
                original=rmse,
                speed_only=speed,
                apply_floor=projected,
                speed_change=speed - rmse,
                floor_change=projected - speed,
            )
        )
    return rows


def run_local(workers=4):
    start = perf_counter()
    old = read(BASE / "fits.json")["fits"]
    signed = read(SOURCE)
    for p in (BASE / "fits.json", study.HERE / "quotes.csv"):
        check(signed[p.relative_to(REPO).as_posix()] == core.digest(p), p.name)
    labels = list(h.old.roster())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(prices, [(label, old[label + "/" + NAME]) for label in labels]))
    frame = pd.DataFrame([r for rows in batches for r in rows])
    frame["asset"] = frame.market.map({k: v["asset"] for k, v in h.old.roster().items()})
    saved = pd.read_csv(spx.HERE / "fixed_prices.csv", float_precision="round_trip")
    saved = saved[saved.margin == DELTA].sort_values("market").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        frame.loc[frame.asset == "SPX", saved.columns].sort_values("market").reset_index(drop=True),
        saved,
        rtol=1e-10,
        atol=1e-10,
    )
    print(
        frame.groupby("asset")[
            ["original", "speed_only", "apply_floor", "speed_change", "floor_change"]
        ].mean()
    )
    path = HERE / "fixed_prices.csv"
    frame.to_csv(path, index=False)
    sources = [
        Path(__file__),
        SOURCE,
        spx.HERE / "fixed_prices.csv",
        *[location(delta, label, "history") for delta in MARGINS for label in labels],
    ]
    write(
        HERE / "price_checks.json",
        dict(
            seconds=perf_counter() - start, inputs=hf.digests(sources), outputs=hf.digests([path])
        ),
    )


if __name__ == "__main__":
    run_local()
