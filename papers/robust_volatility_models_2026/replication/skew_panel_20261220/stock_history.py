"""Pre-surface historical quadratic LogSV estimation for two positive stock skews."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..calibration_panel_20261217 import design
from ..cross_asset_physical_pricing_20261124 import physical
from . import atm30
from .stock_bars import DATES

HERE = Path(__file__).resolve().parent
OUT = atm30.OUT / "quadratic"


def estimate(symbol, with_rv=False, theta=False):
    assert not (with_rv and theta)
    path = atm30.OUT / "daily_detail.csv"
    d = pd.read_csv(path, parse_dates=["date"], index_col="date", float_precision="round_trip")
    d = d[d.symbol == symbol].loc[: DATES[symbol]].copy()
    # Keep the daily trading grid, including dates on which ATM is missing.
    data = pd.DataFrame({"ret": np.log(d.spot).diff(), "iv_index": d.atm30, "rv": np.nan}).iloc[1:]
    assert data.index.is_unique and data.index.is_monotonic_increasing
    assert data.ret.notna().all() and data.index[-1] == pd.Timestamp(DATES[symbol])
    assert data.iv_index.iloc[-1] > 0
    hashes = {path.name: physical.sha(path)}
    if theta:
        from . import stock_realized

        data["rv"], rvpath = stock_realized.build(symbol, data.index)
        hashes[rvpath.name] = physical.sha(rvpath)
        source = rvpath.with_name(f"{symbol}_sources.csv")
        hashes[source.name] = physical.sha(source)
    elif with_rv:
        rvpath = HERE / "inputs" / (symbol.lower() + "_risklab.txt")
        hdr = rvpath.read_text().splitlines()[:6]
        raw = pd.read_csv(rvpath, sep=r"\s+", skiprows=6, header=None)
        assert hdr[0].strip() == symbol and raw[0].eq(int(hdr[1])).all()
        assert len(raw) == int(hdr[3]) and raw.shape[1] == 12
        idx = pd.DatetimeIndex(pd.to_datetime(raw[1].astype(str), format="%Y%m%d"))
        assert idx.is_monotonic_increasing and idx.is_unique
        vol = pd.Series(raw[5].to_numpy(), index=idx)
        data["rv"] = vol.where(vol > 1e-6) ** 2 * physical.DT
        assert data.rv.count() > 0.9 * len(data)
        hashes[rvpath.name] = physical.sha(rvpath)
    info = physical.fit_history(symbol.lower(), data, hashes)
    p = info["parameters"]
    p["kappa"] = p["kappa1"] + p["theta"] * p["kappa2"]
    info["half_life_sessions"] = np.log(2) * 252 / p["kappa"]
    info["rv_used"] = with_rv or theta
    if theta:
        info["rv_measure"] = "ThetaData utp_cta, five-minute regular-session squared log returns."
        info["rv_annualized"] = False
        assert info["rv_n"] == data.rv.iloc[:-1].count()
    info["index_measure"] = (
        "OCA 30-day ATM IV, used as a noisy proxy for the 30-day variance swap volatility."
    )
    assert info["end"] < DATES[symbol] and info["date"] == DATES[symbol]
    if not (with_rv or theta):
        p.pop("log_RV_offset")
        p.pop("log_RV_noise")
    folder = OUT / ("thetadata_5m" if theta else "risklab" if with_rv else "returns_atm")
    folder.mkdir(parents=True, exist_ok=True)
    design.write_json(folder / f"{symbol}_history.json", info)
    print(symbol, info["end"], info["n"], info["index_n"], info["rv_n"], p, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--rv", action="store_true", help="Load existing Risk Lab text files.")
    group.add_argument(
        "--theta", action="store_true", help="Build RV from cached five-minute bars."
    )
    cli.add_argument("--symbol", choices=list(DATES))
    args = cli.parse_args()
    if args.symbol:
        estimate(args.symbol, args.rv, args.theta)
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            list(pool.map(estimate, DATES, [args.rv] * len(DATES), [args.theta] * len(DATES)))
