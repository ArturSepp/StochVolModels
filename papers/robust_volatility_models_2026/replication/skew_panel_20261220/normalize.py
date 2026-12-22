"""Map the new month-end records into the same OCA fields as the GLD reference.

Use OCA's parity-only estimator on each expiry. No underlying quote is required
for a forward-delta risk reversal. DJX settles on the opening print. Use only
PM-settled roots for Russell 2000 (RUTW) and Nasdaq-100 (NDXP).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import time
from importlib.metadata import version

import pandas as pd

from . import fetch, scan

DEST = fetch.RAW.parent / "normalized"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(symbol: str, day: str, path, target) -> dict:
    from option_chain_analytics.data.thetadata import map_thetadata_eod_options_data

    q = pd.read_parquet(path)
    assert set(q.symbol) == {symbol}
    assert q.created.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").eq(day).all()
    # ThetaData's created field is a report timestamp. Some EOD batches
    # write all calls and all puts separately for the same completed session.
    # Keep the later timestamp. Never merge intraday or unmatched observations.
    split = q.created.nunique() > 1
    if split:
        assert q.created.nunique() == 2 and set(q.right) == {"CALL", "PUT"}
        assert q.groupby("right").created.nunique().eq(1).all()
        assert q.created.dt.tz_convert("America/New_York").dt.hour.ge(17).all()
        assert not q.duplicated(["expiration", "strike", "right"]).any()
        assert q.groupby(["expiration", "strike"]).right.nunique().eq(2).all()
        q["created"] = q.created.max()
    clock = dt.time(9, 30) if symbol == "DJX" else dt.time(16, 0)
    dates = pd.to_datetime(q.expiration)
    dte = (dates - pd.Timestamp(day)).dt.days
    # Only retain potentially eligible maturities, with a day of buffer for timestamps.
    subset = q.loc[dte.between(7, 121)].copy()
    base = dict(
        symbol=symbol,
        date=day,
        raw_rows=len(q),
        paired_eod_reports=split,
        raw_sha256=digest(path),
        source_expiries=subset.expiration.nunique(),
        settlement=clock.isoformat(),
        oca=version("option-chain-analytics"),
    )
    if subset.empty:
        return dict(base, normalized=0, reason="No listed expiration in range")
    norm = map_thetadata_eod_options_data(
        subset,
        pd.DataFrame(),
        ticker=symbol,
        rate_source=None,
        liquidity_threshold=2.1,
        expiry_time=clock,
        expiry_timezone="America/New_York",
    )["chain_ts"]
    if norm.empty:
        return dict(base, normalized=0, reason="No slice with a parity fit")
    assert not norm.duplicated(["exchange_time", "contract"]).any()
    assert (norm.forward_price > 0).all() and (norm.discount > 0).all()
    if symbol == "GLD":
        obs = scan.measure(norm)
        record = pd.read_csv(scan.gld.HERE / "gld_dependence.csv").set_index("date").loc[day]
        gap = max(abs(obs[f"skew{j}_pp"] - record[f"skew{j}_pp"]) for j in range(1, 5))
        assert gap < 1e-9 and obs["quotes"] == record.quotes
        base["control_gap_pp"] = gap
        print("GLD live/archive max error", gap, flush=True)
    dest = target.with_suffix(".tmp")
    norm[scan.COLUMNS].to_parquet(dest, compression="zstd", index=False)
    dest.replace(target)
    return dict(
        base,
        normalized=len(norm),
        normalized_sha256=digest(target),
        normalized_expiries=norm.ttm.nunique(),
    )


def run(follow: bool = False) -> None:
    pairs = fetch.requests()
    expected = set(pairs)
    manifest = DEST / "inputs.csv"
    for symbol in (*fetch.NAMES, "GLD"):
        (DEST / symbol).mkdir(parents=True, exist_ok=True)
    done = {}
    if manifest.is_file():
        for row in pd.read_csv(manifest).to_dict("records"):
            sym, date = row["symbol"], row["date"]
            if (sym, date) not in expected:
                continue
            raw = fetch.RAW / sym / f"{date}.parquet"
            norm = DEST / sym / f"{date}.parquet"
            if (
                raw.is_file()
                and row["normalized"] > 0
                and digest(raw) == row["raw_sha256"]
                and norm.is_file()
                and digest(norm) == row["normalized_sha256"]
            ):
                done[(sym, date)] = row

    def save():
        df = pd.DataFrame(list(done.values())).sort_values(["symbol", "date"])
        df.to_csv(manifest, index=False)
        print("Processed", len(df), "of", len(pairs), "requests", flush=True)

    last = len(done)
    while True:
        for symbol, day in pairs:
            if (symbol, day) in done:
                continue
            raw = fetch.RAW / symbol / f"{day}.parquet"
            target = DEST / symbol / f"{day}.parquet"
            if raw.is_file():
                entry = convert(symbol, day, raw, target)
            elif raw.with_suffix(".absent").is_file():
                entry = dict(symbol=symbol, date=day, normalized=0, reason="No ThetaData rows")
            else:
                continue
            done[(symbol, day)] = entry
            if len(done) % 25 == 0:
                save()
        if len(done) != last:
            save()
            last = len(done)
        if len(done) == len(pairs) or not follow:
            break
        time.sleep(25)
    if len(done) != len(pairs):
        raise SystemExit("Download incomplete. Re-run after fetch finishes.")
    for symbol in fetch.NAMES:
        files = sorted(
            DEST / symbol / f"{d}.parquet"
            for s, d in pairs
            if s == symbol and done[(s, d)]["normalized"] > 0
        )
        if not files:
            raise ValueError(f"No normalized data for {symbol}")
        frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
        assert frame.exchange_time.nunique() <= len(files)
        frame.to_parquet(scan.source(symbol), index=False, compression="zstd")
        scan.scan_symbol(symbol)
    print("All new histories scanned", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--follow", action="store_true", help="Process new files while fetch runs")
    run(cli.parse_args().follow)
