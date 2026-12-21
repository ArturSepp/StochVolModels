"""Run six funded indices and their composition sensitivity on the Stage 4 pilot vintages."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_funding import LEVERAGE, funded_indices
from run_accumulator_events import publish
from svm_brc_inputs import file_hash, load_market


def run(source: Path, cache: Path, output: Path) -> None:
    provenance = source / "run_manifest.json"
    manifest = json.loads(provenance.read_text())
    for name in ("issues.csv", "events.csv", "marks.csv"):
        if file_hash(source / name) != manifest["outputs"][name]:
            raise ValueError(f"Stage 4 input has changed: {name}")
    market = load_market(cache, carry_days=manifest["carry_days"])
    if market.cache_hash != manifest["market_sha256"]:
        raise ValueError("USD discount history differs from the issue archive")
    quotes = pd.read_csv(source / "issues.csv", parse_dates=["issue", "maturity"])
    events = pd.read_csv(source / "events.csv", parse_dates=["date", "payment_date"])
    marks = pd.read_csv(source / "marks.csv", parse_dates=["date"])
    tables = {}
    for day, candidates in quotes.groupby("issue"):
        # Independent pilots each start at 100. Other monthly vintages were never quoted.
        end = min(pd.Timestamp(manifest["cutoff"]), candidates.maturity.max())
        dates = market.panel.loc[day:end].index
        ids = candidates.trade_id
        outputs = funded_indices(
            candidates,
            events.loc[events.trade_id.isin(ids)],
            marks.loc[marks.trade_id.isin(ids)],
            dates,
            market.panel.rate,
        )
        for name, frame in outputs.items():
            tables.setdefault(name, []).append(frame.assign(pilot=day))
    combined = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    publish(
        output,
        combined,
        dict(
            stage4_manifest_sha256=file_hash(provenance),
            market_sha256=market.cache_hash,
            issues=manifest["issues"],
            leverage=LEVERAGE,
            feature_wheel=manifest["feature_wheel"],
            valuation="Stage 4 live marks and dated USD fixed cash",
            sample="Isolated vintages, each starts at 100 with eleven idle slots",
        ),
    )
    print(f"Published {len(combined['daily'])} joint-session portfolio observations to {output}")


def verify(source: Path, output: Path) -> None:
    """Rebuild isolated-vintage balances from the independent Stage 4 monthly cash calculation."""
    published = json.loads((output / "run_manifest.json").read_text())
    original = json.loads((source / "run_manifest.json").read_text())
    if file_hash(source / "run_manifest.json") != published["stage4_manifest_sha256"]:
        raise ValueError("Funding archive refers to a different issue ledger")
    for directory, hashes in ((output, published["outputs"]), (source, original["outputs"])):
        for name, digest in hashes.items():
            if file_hash(directory / name) != digest:
                raise ValueError(f"Changed input or output {directory / name}")
    daily = pd.read_csv(output / "daily.csv")
    quotes = pd.read_csv(source / "issues.csv")
    payments = pd.read_csv(source / "payments.csv")
    marks = pd.read_csv(source / "marks.csv")
    n_marked = 0
    for (pilot, side, tier, policy), history in daily.groupby(
        ["pilot", "side", "tier", "composition"]
    ):
        quotes_day = quotes.loc[quotes.issue.eq(pilot) & quotes.side.eq(side)]
        eligible = quotes_day[quotes_day.issued]
        if policy == "all_three" and len(eligible) != 3:
            eligible = eligible.iloc[:0]
        size = (100 / 12) * LEVERAGE[tier] / 3
        scale = size / eligible.set_index("trade_id").notional
        amounts = payments.loc[payments.trade_id.isin(scale.index)].copy()
        amounts["cash"] = amounts.expected * amounts.trade_id.map(scale)
        cash = amounts.groupby("payment_date").cash.agg(lambda v: v.sum(skipna=False))
        history = history.set_index("date").sort_index()
        paid = cash.reindex(history.index, fill_value=0.0).astype(float)
        expected = 100 + paid.cumsum(skipna=False)
        np.testing.assert_allclose(history.paid, paid, atol=1e-12, rtol=1e-13, equal_nan=True)
        np.testing.assert_allclose(history.cash, expected, atol=1e-12, rtol=1e-13, equal_nan=True)
        for date in original["mark_dates"]:
            if date not in history.index:
                continue
            valued = marks[marks.date.eq(date)].set_index("trade_id").reindex(scale.index)
            direct = expected.loc[date] + (valued.value * scale).sum(skipna=False)
            np.testing.assert_allclose(
                history.at[date, "nav"], direct, atol=1e-12, rtol=1e-13, equal_nan=True
            )
            n_marked += 1
    print(f"Verified all {len(daily)} daily cash balances and {n_marked} marked portfolio NAVs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parent / "accumulator_stage4"
    )
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--verify", action="store_true", help="Verify the published funded pilots")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "accumulator_stage5"
    )
    args = parser.parse_args()
    if args.verify:
        verify(args.source, args.output)
    elif args.cache is None:
        parser.error("--cache is required to build the funded accounts")
    else:
        run(args.source, args.cache, args.output)
        verify(args.source, args.output)
