"""Independently invert American mids on the fine grid for near-threshold K2 dates."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from scipy.optimize import brentq
from papers.risk_premia_gmm.replication import tlt_exercise
from .inputs import HERE, require


def invert(item):
    pair, slab, events = item
    times = events.time.to_numpy()
    amounts = events["drop"].to_numpy()

    def diff(spot):
        def implied(sign, midpoint):
            return tlt_exercise.conversion(
                spot, pair.strike, slab.ttm, slab.r, sign, midpoint, times, amounts, fine=True
            )["american_iv"]

        return implied(1, pair.call) - implied(-1, pair.put)

    val = brentq(diff, pair.spot - 0.03, pair.spot + 0.03, xtol=1e-9)
    residual = diff(val)
    require(abs(residual) < 1e-8, "Fine IV mismatch")
    return dict(
        date=slab.date,
        expiry=pair.expiry,
        strike=pair.strike,
        default_spot=pair.spot,
        fine_spot=val,
        iv_difference=residual,
        call_mid=pair.call,
        put_mid=pair.put,
        no_exercise_spot=pair.call - pair.put + pair.strike * slab.D + slab.pv,
    )


def main():
    tasks = []
    for folder in sorted((HERE / "conversion/treasury").iterdir()):
        slices = pd.read_csv(folder / "expiries.csv").query("selected")
        if slices.S.max() / slices.S.min() < 1.0019:
            continue
        events = pd.read_csv(folder / "events.csv")
        pairs = pd.read_csv(folder / "pairs.csv")
        for slab in slices.itertuples(index=False):
            for p in pairs[pairs.expiry == slab.expiry].itertuples(index=False):
                tasks.append(
                    (
                        pd.Series(p._asdict()),
                        pd.Series(slab._asdict()),
                        events[events.expiry == p.expiry],
                    )
                )
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=8) as pool:
        data = pd.DataFrame(pool.map(invert, tasks))
    data.to_csv(HERE / "k2_fine_pairs.csv", index=False)
    med = data.groupby(["date", "expiry"])[
        ["default_spot", "fine_spot", "no_exercise_spot"]
    ].median()
    print(med)
    for date, g in med.groupby(level=0):
        print(date, 100 * (g.max() / g.min() - 1))
    print("Max IV residual", data.iv_difference.abs().max())


if __name__ == "__main__":
    main()
