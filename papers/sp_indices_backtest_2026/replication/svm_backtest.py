"""Run the SVM four-sleeve historical BRC proxy from a bbg-fetch cache."""

import argparse
from pathlib import Path

import pandas as pd

from svm_brc_fits import calibrate, calibration_key
from svm_brc_inputs import load_market, read_panel, file_hash
from svm_brc_pricing import mark_dates, pricing_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "price", "report", "all"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--work", type=Path, default=Path(".svm_work"))
    parser.add_argument("--output", type=Path, default=Path("svm_results"))
    parser.add_argument("--start", help="Earliest allowed issue date, ISO date")
    parser.add_argument("--end", help="Last reporting date")
    parser.add_argument(
        "--price-from", help="Checkpoint only this suffix, preserving existing issues"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--paths", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=481)
    parser.add_argument("--noise-seed", type=int, default=482)
    parser.add_argument("--carry-days", type=int, default=5)
    parser.add_argument(
        "--payment-lag",
        type=int,
        default=0,
        help="Joint sessions from fixing to roll/payment",
    )
    parser.add_argument(
        "--follow-fits",
        action="store_true",
        help="Wait for a concurrent calibration run",
    )
    parser.add_argument(
        "--dealer-quotes", type=Path, help="Optional matched-term dealer comparison CSV"
    )
    args = parser.parse_args()
    if args.carry_days < 0 or args.workers < 1 or args.payment_lag < 0:
        parser.error("Invalid carry, worker count or settlement lag")
    market = load_market(args.cache, args.carry_days)
    start = max(
        market.first_smile,
        pd.Timestamp(args.start) if args.start else market.first_smile,
    )
    end = min(
        market.panel.index[-1],
        pd.Timestamp(args.end) if args.end else market.panel.index[-1],
    )
    candidates = market.rolls[(market.rolls >= start) & (market.rolls <= end)]
    if candidates.empty:
        parser.error("No eligible issue month in date range")
    start = candidates.iloc[0]
    dates = market.panel.loc[start:end].index
    selection = (
        dates if not args.price_from else dates[dates >= pd.Timestamp(args.price_from)]
    )
    if not len(selection):
        parser.error("No selected historical dates")
    fit_key = calibration_key(market, args.carry_days)
    if args.stage in ("fit", "all"):
        calibrate(market, args.work, selection, args.workers, args.carry_days)
    if args.stage == "fit":
        return
    path = args.cache / "local_closes_lows.csv"
    lows = read_panel(path)
    low_hash = file_hash(path)
    key = pricing_key(fit_key, low_hash, start, args.payment_lag, args.paths, args.seed)
    if args.stage in ("price", "all"):
        mark_dates(
            market,
            lows,
            low_hash,
            args.work,
            fit_key,
            start,
            selection,
            args.payment_lag,
            args.paths,
            args.seed,
            args.workers,
            args.follow_fits,
        )
    if args.stage in ("report", "all"):
        from svm_brc_reports import publish
        from svm_brc_inputs import SSPA_START

        noise_key = pricing_key(
            fit_key, low_hash, start, args.payment_lag, args.paths, args.noise_seed
        )
        if args.stage == "all" and end >= SSPA_START:
            mark_dates(
                market,
                lows,
                low_hash,
                args.work,
                fit_key,
                start,
                dates[dates >= SSPA_START],
                args.payment_lag,
                args.paths,
                args.noise_seed,
                args.workers,
            )
        publish(market, lows, low_hash, dates, args, fit_key, key, noise_key)


if __name__ == "__main__":
    main()
