"""Compare saved OCA histories with the four-expiry screen without changing the original panel.

From the repository root run the skew panel's scan, normalize, delta_check and report first,
then run this module. This step uses local data only. The option-only extensions do not borrow
a volatility index or a return series from another stock.
"""

from __future__ import annotations

from enum import Enum
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import scan
from .atm30 import DIRECT, EXTRA
from .delta_check import interpolated_skews, precise

DEST = scan.OUT / "oca_history"
SPX = scan.DATA / "continuous/spxw_continuous_eod"


def daily(path, date: pd.Timestamp) -> pd.DataFrame:
    start = date.tz_localize("America/New_York")
    finish = start + pd.DateOffset(days=1)
    frame = pd.read_parquet(
        path / f"{date:%Y-%m}.parquet",
        columns=scan.COLUMNS,
        filters=[
            ("exchange_time", ">=", start.tz_convert("UTC")),
            ("exchange_time", "<", finish.tz_convert("UTC")),
        ],
    )
    assert not frame.duplicated(["exchange_time", "contract"]).any()
    return frame


def additional_stock(symbol: str) -> pd.DataFrame:
    """Only price the skew. A matched historical slope is unavailable for these names."""
    path = scan.source(symbol)
    rows = []
    for date in scan.dates("VXAPL").index:
        frame = daily(path, date)
        row = dict(symbol=symbol, date=str(date.date()), reason=None, timestamp=None)
        if frame.exchange_time.nunique() != 1:
            row["reason"] = "No quote on date" if frame.empty else "Multiple timestamps"
        else:
            row["timestamp"] = str(frame.exchange_time.iloc[0])
            try:
                row.update(scan.measure(frame))
            except ValueError as exc:
                row["reason"] = str(exc)
            else:
                values = interpolated_skews(frame, row)
                row["interpolated_skew"] = (
                    scan.skew_class(values) if np.isfinite(values).all() else "unavailable"
                )
                row.update({f"interpolated_{i}_pp": value for i, value in enumerate(values, 1)})
        rows.append(row)
    print(symbol, "eligible", sum("skew_class" in row for row in rows), flush=True)
    return pd.DataFrame(rows)


def spx_history() -> None:
    """Evaluate the continuous Cboe/ThetaData cache using its preset source switch."""
    original = pd.read_csv(scan.OUT / "SPXW_3pp.csv", float_precision="round_trip").set_index(
        "date"
    )
    cutover = pd.Timestamp(json.loads((SPX / "manifest.json").read_text())["cutover_date"])
    assert cutover == pd.Timestamp("2023-06-01")
    slopes = pd.read_csv(
        scan.beta_path("VIX"), parse_dates=["date"], index_col="date", float_precision="round_trip"
    )
    slopes["slope_label"] = slopes.index
    slopes = slopes.loc["2015-01-01" : scan.END]
    calendar = slopes.groupby(slopes.index.to_period("M")).tail(1)
    assert len(calendar) == 142
    rows = []
    for date, slope in calendar.iterrows():
        quotes = daily(SPX / "options", date)
        assert quotes.contract.str.startswith("SPXW-").all()
        row = scan.observe("SPXW", "VIX", date, slope, quotes, 0.03)
        row["provider"] = "Cboe" if date < cutover else "ThetaData"
        if row["class"] != "unavailable":
            check = precise(quotes, pd.Series(row))
            row["interpolated"] = check["interpolated"]
        rows.append(row)
    cont = pd.DataFrame(rows).set_index("date")
    assert original.index.equals(cont.loc["2016":].index)
    for col in ["beta", "low", "high"]:
        np.testing.assert_allclose(original[col], cont.loc[original.index, col], atol=1e-12)
    both = cont.join(original[["class", "skew_class", "reason"]].add_prefix("original_"))
    both["added"] = both.original_class.eq("unavailable") & both["class"].ne("unavailable")
    both["lost"] = both.original_class.isin(["positive", "negative", "mixed"]) & both["class"].eq(
        "unavailable"
    )
    both["pre_panel"] = both.index < "2016-01-01"
    both.to_csv(DEST / "spxw_continuous.csv")
    # Keep every qualifying ThetaData observation. Fill gaps only, without selecting by sign.
    full = original.copy()
    full["provider"] = "ThetaData"
    fill = both.index[both.added]
    assert both.loc[fill, "provider"].eq("Cboe").all()
    full.loc[fill] = both.loc[fill, full.columns]
    full["added"] = full.index.isin(fill)
    full.to_csv(DEST / "spxw_theta_first.csv")
    monthly = pd.read_csv(scan.OUT / "common_months.csv", index_col="date")
    assert monthly.index.equals(full.index)
    monthly["SPXW"] = full["class"]
    four = monthly[["GLD", "TLT", "USO", "SPXW"]].replace("unavailable", np.nan).dropna()
    four.to_csv(DEST / "matched_four_dates.csv")
    print("Matched four assets", len(four), flush=True)
    print(
        "SPXW continuous",
        pd.crosstab(both.original_class.fillna("2015"), both["class"]).to_string(),
        flush=True,
    )


def stocks(extra: list[pd.DataFrame]) -> None:
    original = pd.read_csv(scan.OUT / "monthly_panel.csv", float_precision="round_trip")
    native = original.loc[original.symbol.isin(DIRECT)].copy()
    native["sample"] = "Cboe stock"
    archive = pd.concat(extra, ignore_index=True)
    archive["sample"] = "Options only"
    allrows = pd.concat([native, archive], ignore_index=True)
    assert not allrows.duplicated(["symbol", "date"]).any()
    assert allrows.groupby("symbol").size().eq(130).all()
    allrows["source"] = "OCA 400-day archive"
    existing = [
        pd.read_csv(scan.OUT / "delta_check" / f"{s}.csv", float_precision="round_trip")
        for s in DIRECT
    ]
    checks = pd.concat(existing, ignore_index=True).rename(
        columns={f"skew{i}_pp": f"interpolated_{i}_pp" for i in range(1, 5)}
    )
    checks = checks.set_index(["symbol", "date"])
    labels = ["interpolated_skew", *[f"interpolated_{i}_pp" for i in range(1, 5)]]
    keyed = allrows.set_index(["symbol", "date"])
    for k in labels:
        keyed[k] = keyed[k].combine_first(checks[k])
    allrows = keyed.reset_index()
    assert allrows.skew_class.notna().equals(allrows.interpolated_skew.notna())
    allrows.to_csv(DEST / "stock_months.csv", index=False)
    valid = allrows.dropna(subset=["skew_class"])
    same = valid.loc[valid.symbol.isin(DIRECT)].groupby("date").size()
    same = same[same == len(DIRECT)].index
    common = valid.loc[valid.date.isin(same) & valid.symbol.isin(DIRECT)]
    common.pivot(index="date", columns="symbol", values="class").to_csv(
        DEST / "stock_common_dates.csv"
    )
    universe = DIRECT + EXTRA
    complete = (
        valid.loc[valid.symbol.isin(universe)]
        .pivot(index="date", columns="symbol", values="skew_class")
        .dropna()
    )
    complete.to_csv(DEST / "seven_stock_dates.csv")
    aligned = valid.loc[valid.date.isin(complete.index)]
    summary = []
    for sample, dates, names in [
        ("full", allrows, DIRECT + EXTRA),
        ("common", common, DIRECT),
        ("seven_stocks", aligned, universe),
    ]:
        for symbol in names:
            frame = dates.loc[dates.symbol.eq(symbol)]
            z = frame.dropna(subset=["skew_class"])
            matched = z.loc[z.interpolated_skew.ne("unavailable")]
            record = dict(
                sample=sample,
                symbol=symbol,
                snapshots=frame.timestamp.notna().sum(),
                first=z.date.min(),
                last=z.date.max(),
                N=len(z),
                skew_pos=z.skew_class.eq("positive").sum(),
                skew_neg=z.skew_class.eq("negative").sum(),
                skew_mixed=z.skew_class.eq("mixed").sum(),
                bracketed=len(matched),
                paired_listed_pos=matched.skew_class.eq("positive").sum(),
                paired_interpolated_pos=matched.interpolated_skew.eq("positive").sum(),
                paired_listed_neg=matched.skew_class.eq("negative").sum(),
                paired_interpolated_neg=matched.interpolated_skew.eq("negative").sum(),
            )
            if symbol in DIRECT:
                record.update(
                    index=z["index"].iloc[0],
                    beta_pos=z.beta.gt(0).sum(),
                    band_pos=z.low.gt(0).sum(),
                    joint_pos=z["class"].eq("positive").sum(),
                    joint_neg=z["class"].eq("negative").sum(),
                )
            summary.append(record)
    table = pd.DataFrame(summary).convert_dtypes()
    table.to_csv(DEST / "stock_summary.csv", index=False)
    print(table.groupby("sample").N.agg(["min", "max", "size"]).to_string(), flush=True)


def later_dates() -> None:
    """The paper freezes 28 October. Inspect later complete months separately."""
    rows = []
    for s in DIRECT + EXTRA:
        for date in pd.to_datetime(["2026-10-30", "2026-11-30"]):
            q = daily(scan.source(s), date)
            row = dict(symbol=s, date=str(date.date()), rows=len(q))
            try:
                row.update(scan.measure(q))
            except ValueError as exc:
                row["reason"] = str(exc)
            rows.append(row)
    pd.DataFrame(rows).to_csv(DEST / "outside_cutoff.csv", index=False)


class Locals(Enum):
    OCA_HISTORY = 1


def run_local(local: Locals) -> None:
    if local is not Locals.OCA_HISTORY:
        raise ValueError(f'Unknown local case: {local}')
    DEST.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        check = pool.submit(spx_history)
        stocks(list(pool.map(additional_stock, EXTRA)))
        check.result()
    later_dates()


if __name__ == '__main__':
    run_local(local=Locals.OCA_HISTORY)
