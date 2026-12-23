"""Get monthly US regular-hours stock trades aggregated into five-minute OHLC bars.

Use the OCA interpreter with the official ThetaData library. Keep all inputs local.
See https://thetadata.net/docs/operations/stock_history_ohlc.html for bar semantics.
"""

from __future__ import annotations

from enum import Enum
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import logging
from pathlib import Path
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE / "inputs" / "stock5m"
DATES = {"AMD": "2023-07-31", "TSLA": "2025-01-31"}
START = "2016-01-05"
ZONE = "America/New_York"
VENUE = "utp_cta"


def months(symbol):
    for month in pd.period_range(START, DATES[symbol], freq="M"):
        start = max(month.start_time, pd.Timestamp(START)).date()
        end = min(month.end_time, pd.Timestamp(DATES[symbol])).date()
        yield start, end, ROOT / symbol / f"{month}.parquet"


def download(client, symbol, start, end, path):
    if path.is_file():
        return "cached"
    for attempt in range(4):
        try:
            q = client.stock_history_ohlc(
                symbol=symbol,
                interval="5m",
                start_date=start,
                end_date=end,
                start_time="09:30:00",
                end_time="16:00:00",
                venue=VENUE,
            )
            if q.empty:
                return "empty"
            q = q[["timestamp", "open", "high", "low", "close", "volume", "count"]].copy()
            t = q.timestamp.dt.tz_convert(ZONE)
            assert t.dt.date.between(start, end).all() and not t.duplicated().any()
            assert t.dt.minute.mod(5).eq(0).all() and t.dt.second.eq(0).all()
            q["symbol"] = symbol
            q["venue"] = VENUE
            q["timestamp"] = t
            tmp = path.with_suffix(".tmp")
            q.sort_values("timestamp").to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(path)
            return "downloaded"
        except Exception as exc:
            code = getattr(getattr(exc, "code", lambda: None)(), "name", None)
            if code in {"PERMISSION_DENIED", "UNAUTHENTICATED", "INVALID_ARGUMENT"}:
                return code
            if attempt == 3:
                return type(exc).__name__
            time.sleep(2**attempt)


def _cli_prompt():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", action="store_true")
    return parser.parse_args().prompt


class Locals(Enum):
    STOCK_BARS = 1


def run_local(local: Locals, *, prompt=False):
    if local is not Locals.STOCK_BARS:
        raise ValueError(local)
    if __name__ == '__main__' and len(sys.argv) > 1:
        prompt = _cli_prompt()
    from thetadata import ThetaClient

    jobs = []
    for symbol in DATES:
        (ROOT / symbol).mkdir(exist_ok=True, parents=True)
        jobs.extend((symbol, a, b, p) for a, b, p in months(symbol) if not p.is_file())
    if not jobs:
        print("All stock months are cached.")
        return
    logging.disable(logging.CRITICAL)
    if prompt and not sys.stdin.isatty():
        raise SystemExit("Use a terminal for the hidden prompt.")
    try:
        client = ThetaClient(
            api_key=getpass.getpass("ThetaData key (hidden) ").strip() if prompt else None,
            dataframe_type="pandas",
        )
    except Exception as e:
        raise SystemExit(f"ThetaData sign-in failed ({type(e).__name__})") from None
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {pool.submit(download, client, *job): job for job in jobs}
        for i, future in enumerate(as_completed(tasks), 1):
            symbol, start, _, path = tasks[future]
            result = future.result()
            if result not in {"downloaded", "cached"}:
                failures.append((symbol, str(start), result))
                print(failures[-1], flush=True)
                if result in {"PERMISSION_DENIED", "UNAUTHENTICATED", "INVALID_ARGUMENT"}:
                    for task in tasks:
                        task.cancel()
                    break
            if i % 20 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} months processed, {len(failures)} failed", flush=True)
    if failures:
        raise SystemExit("Incomplete months. Retry to fill only missing data.")


if __name__ == '__main__':
    run_local(local=Locals.STOCK_BARS)
