"""Read-only OCA snapshots, contemporaneous funding inputs and published panel controls."""

from __future__ import annotations
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REP = HERE.parent
GMM = HERE.parents[2] / "risk_premia_gmm" / "agents"
OLD = REP / "calibration_panel_20261217"
OPTIONS = Path(os.environ["ANALYTICS_RESOURCES"]) / "options_data"
CACHE = OPTIONS / "cache" / "thetadata_eod_20261211"
CURVE = OPTIONS / "thetadata_synchronized_eod/v1/carry_inputs/treasury/treasury_par.csv"
CASH = GMM / "short_expiry_20261123/sources/TLT_distributions.csv"
CLOSE = REP / "empirical_bloomberg_20261029/inputs/bloomberg_reference_split_adjusted.csv"
DESIGN = json.loads((OLD / "design.json").read_text(encoding="utf8"))
ORIGINAL = pd.read_csv(OLD / "quotes.csv", float_precision="round_trip")
FUNDS = {m: r for m, r in DESIGN.items() if r["asset"] in ("GLD", "TLT")}
COLUMNS = "exchange_time contract expiry strike ttm optiontype forward_price discount bid_price ask_price bid_iv ask_iv".split()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(maxsize=2)
def file_data(path):
    return pd.read_csv(path)


def closing(asset, date):
    return float(file_data(CLOSE).set_index("date").at[date, asset + " US Equity"])


def snapshot(asset, date, example=False, monthly=False):
    root = CACHE if monthly or asset == "TLT" else OPTIONS
    source = (
        "thetadata_options_backtest/tlt_400d"
        if asset == "TLT"
        else ("thetadata_options_backtest/gld_400d_pilot" if example else "thetadata_options/gld")
    )
    day = pd.Timestamp(date, tz="America/New_York").tz_convert("UTC")
    for i, path in enumerate(
        [
            root / source / "options" / (date[:7] + ".parquet"),
            OPTIONS / "thetadata_options/tlt/options" / (date[:7] + ".parquet"),
        ]
    ):
        if i and (monthly or asset != "TLT"):
            break
        if not path.exists():
            continue
        df = pd.read_parquet(
            path,
            columns=COLUMNS,
            filters=[
                ("exchange_time", ">=", day),
                ("exchange_time", "<", day + pd.Timedelta(days=1)),
            ],
        )
        if df.empty:
            continue
        require(
            df.exchange_time.nunique() == 1 and df.contract.is_unique, "Duplicate snapshot " + date
        )
        return (
            df.loc[(365 * df.ttm >= 7) & (365 * df.ttm <= 120)].copy(),
            path.relative_to(OPTIONS).as_posix(),
            bool(i),
        )
    raise FileNotFoundError(f"{asset} {date}")


def spx_rate(date, t):
    market = next(k for k, r in DESIGN.items() if r["date"] == date and r["asset"] == "SPX")
    x = ORIGINAL[ORIGINAL.market == market].groupby("ttm").discount.first()
    return float(np.interp(t, x.index, -np.log(x) / x.index))


def inspect():
    from papers.risk_premia_gmm.replication import tlt_exercise, tlt_pilot, gld_treasury

    print(tlt_exercise.__file__, tlt_pilot.__file__, gld_treasury.__file__)
    for m, r in FUNDS.items():
        a = r["asset"]
        df, p, f = snapshot(a, r["date"], r["sample"] != "panel")
        if m in ["GLD", "TLT+"]:
            print(p, df.head(1).to_string(index=False))
        old = ORIGINAL[ORIGINAL.market == m]
        matched = df.set_index("contract").reindex(old.contract)
        error = np.nanmax(abs(matched.forward_price.values - old.forward_price.values))
        print(
            m,
            len(df),
            df.ttm.nunique(),
            "fallback",
            f,
            "close",
            closing(a, r["date"]),
            "overlap",
            matched.ttm.count(),
            len(old),
            "F diff",
            round(error, 6),
            "rate",
            round(
                gld_treasury.funding(file_data(CURVE), r["date"], df.expiry.min().date())["rate"], 5
            ),
        )
    from papers.risk_premia_gmm.replication.short_expiry_inputs import ivs

    print(ivs.__module__)


if __name__ == "__main__":
    inspect()
