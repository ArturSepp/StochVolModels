"""W1. Classify GLD using a frozen slope band, lagged correlation and four listed skews."""

from __future__ import annotations

from enum import Enum, auto
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..cross_asset_physical_pricing_20261124.oca_inputs import OPTIONS, select
from ..cross_asset_physical_pricing_20261124.panel_inputs import COLUMNS
from .design import HERE, ROOT, core, skew_class, skews, write_json

HISTORY = ROOT / "empirical_bloomberg_20261029"
CHAIN = OPTIONS / "cache/thetadata_eod_20261211/thetadata_options/gld/options"
EXPECTED = {
    "2022-06-30": ("mixed", [-.91, -1.21, -.15, .73]),
    "2022-09-30": ("mixed", [-.73, -.63, -.10, .65]),
    "2022-12-30": ("mixed", [.32, .15, .56, .82]),
    "2023-03-31": ("positive", [2.41, 2.72, 3.17, 3.58]),
    "2023-06-30": ("positive", [.38, .61, 1., 1.96]),
    "2023-09-29": ("mixed", [-.99, -.23, -.05, .37]),
    "2023-12-29": ("positive", [1.46, 2.68, 3.05, 3.20]),
    "2024-03-28": ("positive", [3.12, 3.10, 3.92, 3.27]),
}


def history() -> tuple[pd.DataFrame, dict]:
    beta = HISTORY / "tables/GVZ_panel_beta_65.csv"
    ref = HISTORY / "inputs/bloomberg_reference_cash_adjusted.csv"
    vols = HISTORY / "inputs/bloomberg_volatility.csv"

    def load(path: Path) -> pd.DataFrame:
        return pd.read_csv(
            path,
            index_col="date",
            parse_dates=True,
            float_precision="round_trip",
        )

    close = load(ref)["GLD US Equity"].dropna()
    gvz = load(vols)["GVZ Index"].reindex(close.index)
    ret = np.log(close).diff()
    change = gvz.diff()
    frame = load(beta).reindex(close.index)
    frame["prior_65"] = ret.rolling(65).corr(change).shift()
    frame["window_start"] = frame.index.to_series().shift(65)
    frame["window_end"] = frame.index.to_series().shift()
    use = frame.loc["2016-01":"2026-10"]
    core.require(use.notna().all().all(), "Incomplete history or slope")
    return use, {p.name: core.digest(p) for p in (beta, ref, vols)}


def observe(date: pd.Timestamp, figures: dict) -> dict:
    """Start with the actual date only. Never replace it with an easier chain."""
    ymd = str(date.date())
    path = CHAIN / f"{date:%Y-%m}.parquet"
    local = date.tz_localize("America/New_York")
    start = local.tz_convert("UTC")
    end = (local + pd.DateOffset(days=1)).tz_convert("UTC")
    quotes = pd.read_parquet(
        path,
        columns=COLUMNS,
        filters=[("exchange_time", ">=", start), ("exchange_time", "<", end)],
    )
    money = np.log(quotes.strike/quotes.forward_price)
    mid = (quotes.ask_iv+quotes.bid_iv)/2
    keep = (quotes.discount > 0) & (money.abs() <= 2.25*mid*np.sqrt(quotes.ttm.clip(lower=0)))
    row = dict(
        date=ymd,
        year=date.year,
        panel=ymd in EXPECTED,
        **figures,
        source_sha256=core.digest(path),
        exchange_time_utc=str(quotes.exchange_time.iloc[0]) if len(quotes) else None,
    )
    try:
        chosen = select(quotes.loc[keep], spread=.03).copy()
    except ValueError as exc:
        return {**row, "class": "unavailable", "reason": str(exc)}
    chosen["mid_iv"] = (chosen.bid_iv+chosen.ask_iv)/2
    sd = chosen.mid_iv*np.sqrt(chosen.ttm)
    chosen["delta"] = ndtr(-np.log(chosen.strike/chosen.forward_price)/sd+sd/2) - (
        chosen.optiontype == "P").astype(float)
    skew = skews(chosen)
    cls = skew_class(skew)
    days = 365*np.sort(chosen.ttm.unique())
    row.update(
        quotes=len(chosen),
        skew_class=cls,
        **{f"days{i+1}": t for i, t in enumerate(days)},
        **{f"skew{i+1}_pp": v for i, v in enumerate(skew)},
    )
    if not figures:
        row.update({"class": "unavailable", "reason": "Beyond the frozen Bloomberg cutoff"})
        return row
    row["class"] = classify(cls, row["low"], row["high"])
    if ymd in EXPECTED:
        category, target = EXPECTED[ymd]
        row["max_gap_pp"] = max(abs(np.array(skew)-target))
        row["C1"] = row["class"] == category and row["max_gap_pp"] <= .05
    return row


def classify(cls: str, low: float, high: float) -> str:
    if cls == "positive" and low > 0:
        return "positive"
    if cls == "negative" and high < 0:
        return "negative"
    return "mixed"


def monthly() -> None:
    h, lineage = history()
    design = core.read(HERE / "design.json")
    dates = h.groupby(h.index.to_period("M")).tail(1).index
    core.require(len(dates) == 130 and set(EXPECTED) <= set(map(str, dates.date)), "GLD dates")
    rows = []
    for day in dates:
        row = observe(day, h.loc[day].to_dict())
        row["partial_month"] = day == pd.Timestamp("2026-10-28")
        if row["panel"] and "C1" in row:
            vs = design["GLD "+row["date"]]["skew_pp"]
            row["panel_gap_pp"] = max(abs(v-row[f"skew{i+1}_pp"]) for i, v in enumerate(vs))
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "gld_dependence.csv", index=False)
    counts = pd.crosstab(table.year, table["class"]).reindex(
        columns=["positive", "negative", "mixed", "unavailable"],
        fill_value=0,
    )
    counts["total"] = counts.sum(axis=1)
    counts["partial_months"] = table.groupby("year").partial_month.sum()
    counts.to_csv(HERE / "gld_dependence_summary.csv")
    # Supply the actual October skew as well, never carry the band forward.
    extra = [observe(pd.Timestamp("2026-10-30"), {})]
    label = design["GLD"]
    july = h.loc[label["date"]].to_dict()
    extra.append({
        "date": label["date"],
        "class": classify(label["skew_class"], july["low"], july["high"]),
        "skew_class": label["skew_class"],
        **july,
        **{f"skew{i+1}_pp": v for i, v in enumerate(label["skew_pp"])},
    })
    pd.DataFrame(extra).to_csv(HERE / "gld_other_dates.csv", index=False)
    write_json(HERE / "gld_inputs.json", lineage)
    print(counts)
    print(table.loc[table.panel, ["date", "class", "C1", "max_gap_pp", "panel_gap_pp"]])
    print(table.loc[table["class"] == "unavailable", "date"].tolist())


class Locals(Enum):
    DEPENDENCE = auto()


def run_local(local: Locals = Locals.DEPENDENCE) -> None:
    if local != Locals.DEPENDENCE:
        raise ValueError(local)
    monthly()


if __name__ == '__main__':
    run_local(local=Locals.DEPENDENCE)
