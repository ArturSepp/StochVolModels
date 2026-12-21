"""Check a published Stage 4 event ledger from its locked terms and original native closes."""

import argparse
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_events import EVENT_COLUMNS, make_schedule, reconcile, replay
from stochvolmodels.products.accumulator import AccumulatorDirection
from svm_brc_inputs import file_hash, joint_days, read_panel, sessions


def verify(output: Path, cache: Path) -> None:
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["outputs"].items():
        if file_hash(output / name) != digest:
            raise ValueError(f"Published file differs from the manifest: {name}")
    path = cache / "local_closes_lows.csv"
    if file_hash(path) != manifest["closes_sha256"]:
        raise ValueError("Native closing history differs from the input manifest")
    closes = read_panel(path)

    # Preserve the binary64 values used to lock each trade, even if the CSV reader changes.
    def decimal(value: str) -> float:
        return float(value) if value else np.nan

    issues = pd.read_csv(
        output / "issues.csv",
        converters=dict.fromkeys(["spot", "notional", "strike_ratio"], decimal),
    )
    cutoff = pd.Timestamp(manifest["cutoff"])
    native = sessions(
        pd.Timestamp(issues.issue.min()), pd.Timestamp(issues.maturity.max()) + pd.Timedelta(days=7)
    )
    joint = joint_days(native)
    replayed = []
    for leg in issues.loc[issues.issued].itertuples():
        schedule = make_schedule(
            pd.Timestamp(leg.issue), pd.Timestamp(leg.maturity), native[leg.name], joint
        )
        terms = schedule.terms(leg.name, AccumulatorDirection(leg.side), leg.spot, leg.notional)
        x = closes[leg.name + "_PX_LAST"]
        events, _ = replay(schedule, terms, leg.strike_ratio, x, cutoff)
        reconcile(schedule, terms, leg.strike_ratio, x, cutoff, events)
        dates = {schedule.issue, schedule.fixings[0], schedule.payments[0], schedule.fixings[-1]}
        for stop in events.loc[events.status.eq("knock_out"), "date"]:
            dates.update([stop - pd.Timedelta(days=1), stop])
        for date in sorted(d for d in dates if d <= cutoff):
            truncated = x.loc[:date]
            prefix, _ = replay(schedule, terms, leg.strike_ratio, truncated, date)
            pd.testing.assert_frame_equal(
                prefix, events.loc[events.date <= date].reset_index(drop=True), check_dtype=False
            )
            reconcile(schedule, terms, leg.strike_ratio, truncated, date, prefix)
        replayed.append(events)

    frame = (
        pd.concat(replayed, ignore_index=True) if replayed else pd.DataFrame(columns=EVENT_COLUMNS)
    )
    rebuilt = pd.read_csv(StringIO(frame.to_csv(index=False, date_format="%Y-%m-%d")))
    published = pd.read_csv(output / "events.csv")
    pd.testing.assert_frame_equal(rebuilt, published, check_exact=False, atol=1e-12, rtol=1e-12)
    print(
        f"Verified {len(manifest['outputs'])} file hashes, {len(replayed)} trades "
        f"and {len(published)} fixing and settlement rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    verify(args.output, args.cache)
