"""Build verified single-name issue, fixing and monthly payment ledgers for the paper.

Quantities use USD 100 of scheduled base notional per quoted leg by default.
Use --issue for selected joint month ends and --end for a post-close point-in-time replay.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from accumulator_events import (
    EVENT_COLUMNS,
    PAYMENT_COLUMNS,
    make_schedule,
    mark,
    reconcile,
    replay,
)
from accumulator_inputs import (
    IV_BP_TOL,
    PILOTS,
    VOL_TOL,
    audit_fits,
    fresh_fit,
    input_coverage,
    load_archive,
    marginal_model,
)
from svm_brc_inputs import NAMES, file_hash, joint_days, load_market, read_panel
from stochvolmodels.pricers.accumulator import AccumulatorPdeConfig, quote_accumulator_strike
from stochvolmodels.products.accumulator import AccumulatorDirection

HERE = Path(__file__).resolve().parent
FEATURE_WHEEL = HERE / "wheels" / "stochvolmodels-2.21.0.dev6-py3-none-any.whl"
DEMO_ISSUES = (*PILOTS, "2024-01-31")


def quote_leg(task: tuple) -> dict:
    ident, terms, model, discounts = task
    try:
        q = quote_accumulator_strike(
            terms, model, discount_factors=discounts, discount_currency="USD"
        )
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(trade_id=ident, quote_status="quote_error", quote_detail=str(exc))
    d = q.diagnostics
    result = dict(
        trade_id=ident,
        quote_status=str(q.status),
        strike_ratio=q.strike_ratio,
        par_pv=q.par_residual,
        grid_nodes=d.nodes if d else None,
        domain_half_width=d.half_width if d else None,
        peak_boundary_mass=d.peak_boundary_mass if d else None,
    )
    print(f"{ident}: {q.status}, strike {q.strike_ratio:.8f}", flush=True)
    return result


def publish(output: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Publish a complete directory once. A repeat verifies the original output hashes."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        hashes = {}
        for name, frame in tables.items():
            path = bundle / (name + ".csv")
            frame.to_csv(path, index=False, date_format="%Y-%m-%d")
            hashes[path.name] = file_hash(path)
        manifest = {**manifest, "outputs": hashes}
        filename = "run_manifest.json"
        (bundle / filename).write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        try:
            bundle.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            if (
                not (output / filename).is_file()
                or json.loads((output / filename).read_text()) != manifest
                or any(
                    not (output / f).is_file() or file_hash(output / f) != h
                    for f, h in hashes.items()
                )
            ):
                raise ValueError(
                    f"Different existing result in {output}; use a separate output directory"
                )


def run(
    cache: Path,
    source_manifest: Path,
    output: Path,
    *,
    issues: list[str],
    end: str | None,
    mark_dates: list[str],
    workers: int,
    notional: float,
    feature_wheel: Path = FEATURE_WHEEL,
) -> Path:
    if workers < 1 or not np.isfinite(notional) or notional <= 0:
        raise ValueError("Require positive workers and scheduled base notional")
    market = load_market(cache, carry_days=5)
    history = read_panel(cache / "local_closes_lows.csv")
    source, fits, identity = load_archive(source_manifest, market, cache, feature_wheel)
    cutoff = pd.Timestamp(end or source["asof_end"])
    first = pd.Timestamp(source["first_eligible_issue"])
    if not first <= cutoff <= pd.Timestamp(source["asof_end"]):
        raise ValueError(f"Cutoff outside the frozen sample: {cutoff}")
    dates = market.panel.loc[first:cutoff].index
    rolls = sorted(set(pd.to_datetime(issues)))
    if not rolls or any(d not in dates or d not in market.rolls.array for d in rolls):
        raise ValueError(
            "Every selected issue must be an in-sample joint month end on or before cutoff"
        )
    marks = sorted(set(pd.to_datetime(mark_dates)))
    if any(d not in dates for d in marks):
        raise ValueError("Requested marks must be in-sample joint sessions on or before cutoff")

    print("Checking dated marginal fits against the originating archive", flush=True)
    checks = audit_fits(market, fits)
    affected = sorted(checks.loc[~checks.matches, "name"].unique())
    if affected:
        output = output.with_name(output.name + "_fresh_" + "_".join(affected))
        for date in dates:
            entries = fits.setdefault(date, {})
            for name in affected:
                entries[name] = fresh_fit(market.panel.loc[date], name)
    coverage = input_coverage(market, fits, dates)
    cover = coverage.reset_index()
    summary = []
    for selection, frame in (("sessions", cover), ("scheduled_issues", cover.loc[cover["roll"]])):
        table = frame.groupby("name").agg(
            candidates=("date", "size"), inputs_ok=("inputs_ok", "sum")
        )
        table["fit_ok"] = frame.fit_status.eq("ok").groupby(frame.name).sum()
        all_three = frame.groupby("date").inputs_ok.all().sum()
        summary.append(table.assign(sample=selection, all_three_inputs_ok=all_three).reset_index())
    counts = pd.concat(summary, ignore_index=True)
    print(counts.to_string(index=False), flush=True)

    joint = joint_days(market.local)
    tasks, requests, records = [], {}, []
    for day in rolls:
        maturity = market.rolls[day.to_period("M") + 12]
        row = market.panel.loc[day]
        for name in NAMES:
            check = coverage.loc[(day, name)]
            try:
                schedule = make_schedule(day, maturity, market.local[name], joint)
                schedule_error = ""
            except ValueError as exc:
                schedule, schedule_error = None, str(exc)
            model = None
            model_error = ""
            if schedule is not None and check.inputs_ok:
                try:
                    model = marginal_model(market, fits, coverage, day, name, maturity)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    model_error = str(exc)
            for side in AccumulatorDirection:
                ident = f"{day.date()}_{name}_{side.value}"
                rec = dict(
                    trade_id=ident,
                    issue=day,
                    maturity=maturity,
                    name=name,
                    side=side.value,
                    notional=notional,
                    spot=row[name],
                    rate=row.rate,
                    fit_status=check.fit_status,
                    spot_ok=check.spot_ok,
                    forwards_ok=check.forwards_ok,
                    smile_ok=check.smile_ok,
                    discount_ok=check.discount_ok,
                    quanto_ok=check.quanto_ok,
                    risk_week=check.risk_week,
                    fx_vol=check.fx_vol,
                    equity_fx=check.equity_fx,
                    schedule_ok=schedule is not None,
                    schedule_error=schedule_error,
                    scheduled_fixings=len(schedule.fixings) if schedule else 0,
                    model_ok=model is not None,
                    model_error=model_error,
                    quote_detail="",
                    strike_ratio=np.nan,
                    par_pv=np.nan,
                    grid_nodes=None,
                    domain_half_width=np.nan,
                    peak_boundary_mass=np.nan,
                    quote_status=("invalid_model" if model_error else "unavailable_inputs")
                    if schedule
                    else "invalid_schedule",
                )
                records.append(rec)
                if model is None:
                    continue
                terms = schedule.terms(name, side, row[name], notional)
                rec["barrier"] = terms.barrier
                requests[ident] = (schedule, terms)
                tasks.append((ident, terms, model, np.exp(-row.rate * terms.payment_times)))
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        quotes = {
            q["trade_id"]: q
            for q in (pool.map(quote_leg, tasks) if pool else map(quote_leg, tasks))
        }

    ledgers, settlements, positions, valuations = [], [], [], []
    for rec in records:
        ident = rec["trade_id"]
        if ident not in quotes:
            continue
        rec.update(quotes[ident])
        if rec["quote_status"] != "ok":
            continue
        schedule, terms = requests[ident]
        closes = history[f"{terms.asset_id}_PX_LAST"]
        strike = rec["strike_ratio"]
        events, state = replay(schedule, terms, strike, closes, cutoff)
        ledger = reconcile(schedule, terms, strike, closes, cutoff, events)
        # Re-run with the native input history physically truncated during the contract.
        prefix_date = min(cutoff, schedule.issue + pd.Timedelta(days=62))
        partial, _ = replay(schedule, terms, strike, closes.loc[:prefix_date], prefix_date)
        pd.testing.assert_frame_equal(
            events.loc[events.date <= prefix_date].reset_index(drop=True),
            partial,
            check_dtype=False,
        )
        ledgers.append(events)
        settlements.append(ledger)
        bad = events.loc[(events.event == "fixing") & events.fixed_cash.isna()]
        outstanding = terms.payment_times > state.elapsed + 1e-12
        ambiguous = (
            sorted(set(bad.loc[bad.payment_date > cutoff, "payment_date"].dt.strftime("%Y-%m-%d")))
            if len(bad)
            else []
        )
        positions.append(
            dict(
                trade_id=ident,
                asof=cutoff,
                strike_ratio=strike,
                stopped=state.stopped,
                history_complete=state.history_complete,
                known_fixed_unpaid=state.fixed_unpaid.sum(),
                future_fixings=0
                if state.stopped
                else len(schedule.fixings) - state.next_fixing(terms),
                unresolved_unpaid_dates=json.dumps(ambiguous),
                known_cash_by_outstanding_date=json.dumps(
                    {
                        str(d.date()): float(v)
                        for d, v in zip(
                            schedule.payments[outstanding], state.fixed_unpaid[outstanding]
                        )
                        if v != 0
                    }
                ),
            )
        )
        for date in marks:
            if not schedule.issue <= date <= schedule.payments[-1]:
                continue
            _, asof_state = replay(schedule, terms, strike, closes.loc[:date], date)
            valuations.append(
                dict(
                    trade_id=ident,
                    date=date,
                    **mark(schedule, terms, asof_state, strike, market, fits, coverage),
                )
            )

    issues_table = pd.DataFrame(records)
    if "barrier" not in issues_table:
        issues_table["barrier"] = np.nan
    issues_table["issued"] = issues_table.quote_status.eq("ok")
    events_table = (
        pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame(columns=EVENT_COLUMNS)
    )
    paid_table = (
        pd.concat(settlements, ignore_index=True)
        if settlements
        else pd.DataFrame(columns=PAYMENT_COLUMNS)
    )
    if len(events_table) and events_table.duplicated(["trade_id", "date", "event"]).any():
        raise ValueError("Duplicate trade event")
    tables = dict(
        input_coverage=cover,
        coverage_summary=counts,
        fit_validation=checks,
        issues=issues_table,
        events=events_table,
        payments=paid_table,
        positions=pd.DataFrame(
            positions,
            columns=[
                "trade_id",
                "asof",
                "strike_ratio",
                "stopped",
                "history_complete",
                "known_fixed_unpaid",
                "future_fixings",
                "unresolved_unpaid_dates",
                "known_cash_by_outstanding_date",
            ],
        ),
        marks=pd.DataFrame(
            valuations,
            columns=["trade_id", "date", "status", "value", "future_fixings_pv", "fixed_unpaid_pv"],
        ),
    )
    manifest = dict(
        **identity,
        first=str(first.date()),
        cutoff=str(cutoff.date()),
        issues=[str(d.date()) for d in rolls],
        mark_dates=[str(d.date()) for d in marks],
        scheduled_notional_per_leg=notional,
        carry_days=5,
        pde_config=asdict(AccumulatorPdeConfig()),
        fresh_fit_names=affected,
        fit_node_tolerance=1e-12,
        fit_vol_tolerance=VOL_TOL,
        repriced_iv_tolerance_bp=IV_BP_TOL,
        accepted_quotes=int(issues_table.issued.sum()),
        requested_quotes=len(issues_table),
        payment_convention="monthly on next joint session",
        risk_convention="individual equity and FX, joint sessions, completed W-FRI, EWMA span 52",
    )
    publish(output, tables, manifest)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fit-source-manifest", type=Path, required=True)
    parser.add_argument("--feature-wheel", type=Path, default=FEATURE_WHEEL)
    parser.add_argument("--issue", action="append", help="Repeat for each joint month-end issue")
    parser.add_argument("--end", help="Last available observation, inclusive")
    parser.add_argument("--mark-date", action="append", default=[])
    parser.add_argument("--notional", type=float, default=100.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=HERE / "accumulator_events_results")
    args = parser.parse_args()
    print(
        run(
            args.cache,
            args.fit_source_manifest,
            args.output,
            issues=args.issue or list(DEMO_ISSUES),
            end=args.end,
            mark_dates=args.mark_date,
            workers=args.workers,
            notional=args.notional,
            feature_wheel=args.feature_wheel,
        ),
        flush=True,
    )
