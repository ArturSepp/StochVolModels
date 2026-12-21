"""Replay the four BRC sleeves from frozen valuation checkpoints and compare the published books."""

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from svm_brc_inputs import file_hash, load_market, read_panel
from svm_brc_ledger import run_ledger
from svm_brc_settlements import audit_settlements


def compare(path: Path, actual: pd.DataFrame, keys: list[str]) -> None:
    # The archive CSVs use Python's shortest round-trip decimal representation.
    parse = {k: lambda s: float(s) if s else np.nan for k in actual.select_dtypes("float").columns}
    expected = pd.read_csv(path, converters=parse).set_index(keys).sort_index()
    actual = actual.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(
        actual, expected[actual.columns], check_exact=True, check_dtype=False
    )


def verify(cache: Path, archive: Path) -> None:
    source = json.loads((archive / "run_manifest.json").read_text())
    market = load_market(cache, carry_days=5)
    low_file = cache / "local_closes_lows.csv"
    if market.cache_hash != source["market_sha256"] or file_hash(low_file) != source["lows_sha256"]:
        raise ValueError("Bloomberg source differs from frozen BRC inputs")
    dates = market.panel.loc[source["first_eligible_issue"] : source["asof_end"]].index
    db_file = archive.resolve().parent / ".svm_work" / "replay.sqlite3"
    with sqlite3.connect(db_file.as_uri() + "?mode=ro", uri=True) as db:
        daily, holdings, issues = run_ledger(db, source["price_key"], dates, set(market.rolls))
    paid, _ = audit_settlements(market, read_panel(low_file), holdings, issues)
    compare(archive / "daily_attribution.csv", daily, ["day", "label"])
    compare(archive / "issuance_coupons.csv", issues, ["day", "label"])
    compare(archive / "realized_settlements.csv", paid, ["day", "label", "issue"])
    wide = daily.pivot(index="day", columns="label", values=["nav", "daily_return"])
    wide.columns = [f"{label}_{field}" for field, label in wide.columns]
    compare(archive / "daily_indices.csv", wide.reset_index(), ["day"])
    print(
        f"Exact match on {len(dates)} sessions, {len(daily)} sleeve observations, "
        f"{len(issues)} issue decisions and {len(paid)} settlements."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--archive", type=Path, default=Path(__file__).resolve().parent / "svm_results"
    )
    args = parser.parse_args()
    verify(args.cache, args.archive)
