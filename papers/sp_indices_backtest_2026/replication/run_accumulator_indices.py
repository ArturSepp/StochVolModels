"""Build and verify the six funded rolling accumulator and decumulator USD indices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from enum import StrEnum
from pathlib import Path

from accumulator_funding import funded_indices, LEVERAGE
from accumulator_history_inputs import load_inputs
from accumulator_history_pricing import Checkpoints, historical_trades, issue_book
from run_accumulator_events import HERE, publish
from stochvolmodels.pricers.accumulator import AccumulatorPdeConfig

WHEEL = HERE / "wheels/stochvolmodels-2.21.0.dev6+stage6.1-py3-none-any.whl"


class Locals(StrEnum):
    SMOKE = "smoke"
    HISTORY = "history"
    VERIFY = "verify"


def run_local(
    local=Locals.SMOKE,
    *,
    cache=None,
    fit_source_manifest=None,
    feature_wheel=WHEEL,
    end=None,
    workers=6,
    work=HERE / ".accumulator_work",
    output=None,
):
    """Quote and fund the selected history, or independently verify a published run."""
    local = Locals(local)
    output = output or HERE / (
        "accumulator_smoke" if local == Locals.SMOKE else "accumulator_results"
    )
    if local == Locals.VERIFY:
        from accumulator_history_report import verify

        verify(output)
        return
    if cache is None or fit_source_manifest is None:
        raise ValueError("Supply the Bloomberg cache and originating fit manifest")
    end = end or ("2010-11-04" if local == Locals.SMOKE else None)
    h = load_inputs(cache, fit_source_manifest, feature_wheel, end=end)
    print(
        f"{len(h.dates)} joint closes, {len(h.rolls)} rolls, {workers} pricing workers",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        store = Checkpoints(work / "valuations.sqlite3", h.identity, pool)
        try:
            quotes, contracts = issue_book(h, store)
            print(f"{int(quotes.issued.sum())}/{len(quotes)} issue quotes accepted", flush=True)
            events, paid, marks = historical_trades(h, store, quotes, contracts)
        finally:
            store.db.close()
    from accumulator_history_report import reporting_tables, verify

    funds = funded_indices(quotes, events, marks, h.dates, h.market.panel.rate)
    tables = dict(
        **funds,
        issues=quotes,
        events=events,
        payments=paid,
        marks=marks,
        coverage=h.coverage.loc[h.dates].reset_index(),
    )
    tables.update(reporting_tables(tables))
    manifest = dict(
        **h.identity,
        first=str(h.dates[0].date()),
        cutoff=str(h.dates[-1].date()),
        joint_sessions=len(h.dates),
        rolls=len(h.rolls),
        accepted_quotes=int(quotes.issued.sum()),
        requested_quotes=len(quotes),
        valuation_config=asdict(AccumulatorPdeConfig()),
        leverage=LEVERAGE,
        scheduled_base_notional_per_leg=100.0,
        cash_rate=0.0,
        dealer_quote_observations=0,
        case=local.value,
    )
    publish(output, tables, manifest)
    verify(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", dest="local", choices=list(Locals), required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--fit-source-manifest", type=Path)
    p.add_argument("--feature-wheel", type=Path, default=WHEEL)
    p.add_argument("--end")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--work", type=Path, default=HERE / ".accumulator_work")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    run_local(**vars(a))
