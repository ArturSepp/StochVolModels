"""Replay the prior monthly analysis and check the converted contract-level classifications."""

import numpy as np
import pandas as pd

from .monthly_scan import OUT, SYMBOLS, scan
from .inputs import require


def compare():
    checks = []
    dates = []
    meta = pd.read_csv(OUT / "slices.csv", float_precision="round_trip")
    for asset, index in SYMBOLS.items():
        old = scan.observations(asset, index, scan.dates(index), 0.03)
        saved = pd.read_csv(scan.OUT / (asset + "_3pp.csv"), float_precision="round_trip")
        new = pd.read_csv(OUT / (asset + "_3pp.csv"), float_precision="round_trip")
        columns = ["date", "slope_label", "class", "slope_class", "skew_class", "reason"]
        numbers = ["beta", "low", "high", "quotes", "spread_cap"]
        for i in range(1, 5):
            numbers.extend([f"days{i}", f"skew{i}_pp", f"delta{i}_P", f"delta{i}_C"])
        require(len(old) == len(new) == len(saved) == 130, asset)
        for k in columns:
            require(
                old[k].fillna("").astype(str).equals(saved[k].fillna("").astype(str)), (asset, k)
            )
        np.testing.assert_allclose(old[numbers], saved[numbers], rtol=0, atol=1e-10, equal_nan=True)
        require(new.date.equals(old.date) and (new.spread_cap == 0.03).all(), asset)
        np.testing.assert_allclose(
            new[["beta", "low", "high"]],
            old[["beta", "low", "high"]],
            rtol=0,
            atol=1e-13,
            equal_nan=True,
        )
        for i, r in new.iterrows():
            previous = old.iloc[i]
            day = r.date
            sl = meta[(meta.asset == asset) & (meta.date == day) & meta.selected].sort_values("ttm")
            available = r["class"] != "unavailable"
            require(len(sl) == (4 if available else 0), day)
            if available:
                directory = OUT / "treasury" / (asset + "_" + day)
                q = pd.read_parquet(directory / "selected.parquet")
                require(r.quotes == len(q) and q.contract.is_unique and q.ttm.nunique() == 4, day)
                require((sl.rate_date < day).all() and (sl.valid_pairs > 0).all(), day)
                np.testing.assert_allclose(sl.D, np.exp(-sl.r * sl.ttm), rtol=1.0e-12)
                np.testing.assert_allclose(sl.F, (sl.S - sl.pv) / sl.D, rtol=1.0e-12)
                require(((q.ask_iv - q.bid_iv) <= 0.0300000001).all(), day)
                rebuilt = scan.measure(
                    pd.concat([pd.read_parquet(directory / (s + ".parquet")) for s in sl.expiry]),
                    0.03,
                )
                for k, v in rebuilt.items():
                    if k == "skew_class":
                        require(v == r[k], day)
                    else:
                        np.testing.assert_allclose(v, r[k], atol=1.0e-10, rtol=0.0)
                signs = np.sign([r[f"skew{j}_pp"] for j in range(1, 5)])
                joint = (
                    "positive"
                    if min(signs) > 0 and r.low > 0
                    else "negative"
                    if max(signs) < 0 and r.high < 0
                    else "mixed"
                )
                require(joint == r["class"], (day, joint, r["class"]))
            dates.append(
                dict(
                    asset=asset,
                    date=day,
                    available=available,
                    original=previous["class"],
                    converted=r["class"],
                    original_skew=previous.skew_class,
                    converted_skew=r.skew_class,
                    band_changed=(previous["class"] == "positive") != (r["class"] == "positive"),
                    low=r.low,
                    high=r.high,
                    beta=r.beta,
                    reason=r.get("reason"),
                )
            )
        sl = meta.loc[meta.asset == asset]
        checks.append(
            dict(
                asset=asset,
                n=len(new),
                original_reproduced=len(old),
                usable=int(new["class"].ne("unavailable").sum()),
                checked=int(sl.selected.sum()),
                attempted=sl.n_attempted.sum(),
                failed_spot=int(sl.S.isna().sum()),
                failed_black=int(sl.failed_black.sum()),
                failed_exercise=int(sl.dropped_quotes.sum()),
            )
        )
    summary = pd.DataFrame(checks)
    print(summary.to_string(index=False))
    pd.DataFrame(dates).to_csv(OUT / "classifications.csv", index=False)
    summary.to_csv(OUT / "audit.csv", index=False)


if __name__ == "__main__":
    compare()
