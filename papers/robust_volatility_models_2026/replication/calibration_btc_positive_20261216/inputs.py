"""Point-in-time Deribit BTC data for the extra positive spot/volatility case."""

import argparse
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..calibration_seven_chebyshev_20261216.fit import pilot, save
from ..cross_asset_physical_pricing_20261124 import physical
from ..cross_asset_physical_pricing_20261124.oca_inputs import OPTIONS, select

HERE = Path(__file__).resolve().parent
ORIGINAL = "2023-11-29"
CASES = {ORIGINAL: (54, [9, 30, 58, 86]), "2024-03-04": (62, [11, 25, 53, 88])}
SOURCE = "tardis/btc_options_oca.parquet"
ARCHIVE = "60e83023ba0235468cc4943a7521ca2646993a162ca415c03b2361027429f4c9"


def destination(date):
    """Preserve the November baseline and isolate the March results."""
    if date not in CASES:
        raise ValueError(date)
    folder = HERE if date == ORIGINAL else HERE / date
    return folder / "results.json"


def snapshot(stamp):
    """Reuse the quarterly panel eligibility filters and each contract's OCA forward."""
    path = OPTIONS / SOURCE
    if pilot.digest(path) != ARCHIVE:
        raise ValueError("OCA BTC file changed. Check the snapshot before rerunning.")
    meta = pq.read_schema(path).metadata
    assert meta[b"oca_observation_policy"] == b"exact_0800_utc"
    assert meta[b"oca_provider"] == b"tardis_deribit"
    assert meta[b"oca_price_convention"].startswith(b"inverse_underlying")
    df = pd.read_parquet(path, filters=[("exchange_time", "=", stamp)])
    m = np.log(df.strike / df.forward_price)
    mid = (df.bid_iv + df.ask_iv) / 2
    keep = (df.discount > 0) & (m.abs() <= 2.25 * mid * np.sqrt(df.ttm.clip(lower=0)))
    quotes = select(df.loc[keep], .03).reset_index(drop=True)
    count, days = CASES[str(stamp.date())]
    assert len(quotes) == count and quotes.contract.is_unique and quotes.spot_price.nunique() == 1
    assert quotes.exchange_time.eq(stamp).all()
    np.testing.assert_allclose(quotes.usd_multiplier, quotes.forward_price)
    np.testing.assert_equal(quotes.discount.to_numpy(), np.ones(len(quotes)))
    groups = [g.copy() for _, g in quotes.groupby("ttm", sort=True)]
    np.testing.assert_allclose([365*g.ttm.iloc[0] for g in groups], days)
    return groups


def observations(stamp):
    """Use the spot index and the DVOL hourly candle ending at the same 08:00 UTC."""
    frame, hashes = physical.source("btc")
    h = frame.loc[:stamp].copy()
    assert h.index[-1] == stamp and h.index.is_unique
    assert (h.index[1:] - h.index[:-1] == pd.Timedelta(days=1)).all()
    assert h.notna().all().all()
    dv = h.iv_index.diff()
    corr = {str(n): h.ret.tail(n).corr(dv.tail(n)) for n in (14, 30, 65, 90, 260)}
    prior = h.ret.iloc[-66:-1].corr(dv.iloc[-66:-1])
    assert min(*corr.values(), prior) > 0 and h.ret.iloc[-1] > 0 and dv.iloc[-1] > 0
    stats = dict(correlation=corr, prior_65=prior, spot_log_return=h.ret.iloc[-1],
                 dvol=h.iv_index.iloc[-1], dvol_change=dv.iloc[-1],
                 definition="Pearson correlation of log BTC index returns and daily DVOL "
                            "changes ending at 08:00 UTC. Trailing calendar days including "
                            "the valuation observation. prior_65 excludes that observation.")
    return h, hashes, stats


def surface(record):
    """Construct the unit-forward, unit-discount Black chain for inverse premia."""
    stamp = pd.Timestamp(record["timestamp"])
    groups = snapshot(stamp)
    hist = record["history"]
    h, hashes, stats = observations(stamp)
    assert hist["end"] == str(h.index[-2].date()) and hist["date"] == str(stamp.date())
    assert hashes == hist["hashes"] and record["source_sha256"] == ARCHIVE
    np.testing.assert_allclose(stats["correlation"]["65"], record["correlation"]["65"])
    p = {key: hist["parameters"][key] for key in ("kappa1", "kappa2", "theta", "beta", "epsilon")}
    p["kappa"] = p["kappa1"] + p["kappa2"]*p["theta"]
    c = pilot.OptionChain(
        ttms=np.array([g.ttm.iloc[0] for g in groups]), forwards=np.ones(4),
        strikes_ttms=[(g.strike/g.forward_price).to_numpy(float) for g in groups],
        optiontypes_ttms=[g.optiontype.to_numpy(dtype="U1") for g in groups],
        ids=np.array([g.mat_id.iloc[0] for g in groups]), ticker="BTC", discfactors=np.ones(4),
        bid_ivs=[g.bid_iv.to_numpy(float) for g in groups],
        ask_ivs=[g.ask_iv.to_numpy(float) for g in groups])
    weights = pilot.flat(np.full(len(g), .25/len(g)) for g in groups)
    case = SimpleNamespace(label="BTC", date=hist["date"], beta_start=1.)
    return pilot.Surface(case, c, groups, p, {**hashes, SOURCE: ARCHIVE}, {}, {},
                         weights, pilot.flat(c.get_mid_vols()))


class Locals(Enum):
    PREPARE = auto()


def run_local(local=Locals.PREPARE, date=ORIGINAL):
    if local != Locals.PREPARE:
        raise ValueError(local)
    dest = destination(date)
    stamp = pd.Timestamp(date+" 08:00", tz="UTC")
    if dest.is_file():
        print("Checking existing frozen data", surface(pilot.read(dest)).hist)
        return
    groups = snapshot(stamp)
    h, hashes, stats = observations(stamp)
    print(stamp, stats, flush=True)
    history = physical.fit_history("btc", h, hashes)
    assert history["end"] == str(h.index[-2].date()) and history["n"] == len(h)-1
    record = dict(source=SOURCE, source_sha256=ARCHIVE, timestamp=stamp.isoformat(),
                  spot=groups[0].spot_price.iloc[0], history=history, **stats,
                  environment=pilot.environment(), models={})
    print(surface(record).hist, flush=True)
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    save(dest, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date", choices=CASES, default=ORIGINAL)
    run_local(date=cli.parse_args().date)
