"""Download missing month-end option histories using ThetaData's official Python client.

Run as a standalone script with the OCA research environment. The default sign-in
uses the SDK's existing configuration. Use --prompt for session-only hidden input.
The raw Parquet files, absence markers and request ledger remain local.
"""

from __future__ import annotations

from enum import Enum
import argparse
import getpass
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "inputs" / "raw"
# First month available for this extraction under the active subscription.
HISTORY_START = "2020-01-01"
NAMES = ("EFA", "RUTW", "NDXP", "DJX", "DIA")
FIELDS = [
    "symbol",
    "created",
    "expiration",
    "strike",
    "right",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "volume",
]


def requests() -> list[tuple[str, str]]:
    sample = pd.read_csv(HERE / "results/GLD_3pp.csv", dtype={"date": str})
    assert len(sample) == 130 and sample.date.is_unique
    # Check OCA parity and IV conventions on an independently retrieved gold control.
    return [("GLD", "2024-03-28")] + [
        (sym, d) for d in reversed(sample.date.tolist()) if d >= HISTORY_START for sym in NAMES
    ]


def fetch(client, symbol: str, day: str) -> str:
    data = RAW / symbol / f"{day}.parquet"
    absent = data.with_suffix(".absent")
    if data.is_file():
        return "cached"
    if absent.is_file():
        return "absent"
    date = pd.Timestamp(day).date()
    from thetadata.errors import NoDataFoundError

    for attempt in range(3):
        try:
            frame = client.option_history_eod(
                symbol=symbol, start_date=date, end_date=date, expiration="*", max_dte=121
            )
            if len(frame) == 0:
                raise NoDataFoundError("No rows")
            q = frame[FIELDS].copy()
            if set(q.symbol) != {symbol}:
                raise ValueError("Unexpected option root")
            q["created"] = pd.to_datetime(q.created, utc=True)
            if not q.created.dt.tz_convert("America/New_York").dt.date.eq(date).all():
                raise ValueError("Report outside requested trading day")
            temp = data.with_suffix(".tmp")
            q.to_parquet(temp, index=False, compression="zstd")
            temp.replace(data)
            return "downloaded"
        except NoDataFoundError:
            absent.write_text(
                "No data returned by ThetaData for this root and date.\n", encoding="utf-8"
            )
            return "absent"
        except Exception as exc:
            code = getattr(exc, "code", lambda: None)()
            if getattr(code, "name", None) in {"PERMISSION_DENIED", "UNAUTHENTICATED"}:
                return code.name
            if attempt == 2:
                return type(exc).__name__
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def _cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prompt", action="store_true")
    return parser


class Locals(Enum):
    FETCH = 1


def run_local(local: Locals, *, options=None):
    if local is not Locals.FETCH:
        raise ValueError(f'Unknown local case: {local}')
    if options is not None:
        args = options
    elif __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_parser().parse_args()
    else:
        args = argparse.Namespace(
            workers=2,
            prompt=False,
        )
    if args.workers < 1:
        _cli_parser().error("Specify at least one worker")
    logging.disable(logging.CRITICAL)
    from thetadata import ThetaClient

    if args.prompt and not sys.stdin.isatty():
        raise RuntimeError("A terminal is needed for the hidden key prompt")
    try:
        client = ThetaClient(
            api_key=getpass.getpass("Theta Data API key (hidden): ").strip()
            if args.prompt
            else None,
            dataframe_type="pandas",
        )
    except Exception as exc:
        raise SystemExit(f"Sign-in failed ({type(exc).__name__})") from None
    print("Authenticated with ThetaData.", flush=True)
    jobs = requests()
    for name in (*NAMES, "GLD"):
        (RAW / name).mkdir(exist_ok=True, parents=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(fetch, client, s, d): (s, d) for s, d in jobs}
        for future in as_completed(tasks):
            symbol, day = tasks[future]
            status = future.result()
            rows.append(dict(symbol=symbol, date=day, status=status))
            if status not in ("absent", "cached", "downloaded"):
                print(symbol, day, status, flush=True)
                if status in {"PERMISSION_DENIED", "UNAUTHENTICATED"}:
                    for pending in tasks:
                        pending.cancel()
                    raise SystemExit(
                        "Check subscription and date range. Completed files are cached."
                    )
            if len(rows) % 50 == 0 or len(rows) == len(jobs):
                df = pd.DataFrame(rows)
                df.sort_values(["symbol", "date"]).to_csv(RAW.parent / "requests.csv", index=False)
                print(len(rows), "/", len(jobs), df.status.value_counts().to_dict(), flush=True)
    print(pd.crosstab(df.symbol, df.status).to_string(), flush=True)
    if not df.status.isin(["cached", "downloaded", "absent"]).all():
        raise SystemExit("Some dates failed. Check inputs/requests.csv and retry.")


if __name__ == '__main__':
    run_local(local=Locals.FETCH)
