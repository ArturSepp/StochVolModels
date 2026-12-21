"""Fund the paper's single-name accumulator trades in twelve annual USD accounts.

Inputs are Stage 4 quotes and native events, post-payment marks per original trade
notional, and all reporting sessions in order. Each account compounds its own cash.
Dollar amounts are signed from the holder's perspective. Unit counts are absolute.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from funded_accounts import annual_slot, consecutive_returns, initial_accounts
from svm_brc_inputs import NAMES

LEVERAGE = {"low": 0.5, "medium": 1.0, "high": 1.5}
SIDES = ("accumulator", "decumulator")
POLICIES = ("individual", "all_three")


@dataclass(frozen=True)
class UnitClose:
    paid: float
    payment_due: bool
    fixed_pv: float
    future_pv: float
    remaining: int
    stopped: bool
    uncertain: bool
    next_date: pd.Timestamp | None
    next_amount: float


def _unit_closes(q, days, events, marks, rates):
    """Apply native observations through each joint close before taking its ex-payment mark."""
    pending = {}
    records = iter(events)
    event = next(records, None)
    remaining = q.scheduled_fixings
    stopped, uncertain = False, False
    for day in days:
        paid, due = 0.0, False
        while event is not None and event.date <= day:
            if event.date <= q.issue or event.date > q.maturity:
                raise ValueError(f"Event outside contract {q.trade_id}")
            if event.event == "fixing":
                remaining -= 1
                if remaining < 0 or event.payment_date < event.date:
                    raise ValueError(f"Invalid fixing schedule for {q.trade_id}")
                if event.fixed_cash != 0.0:
                    pending[event.payment_date] = (
                        pending.get(event.payment_date, 0.0) + event.fixed_cash
                    )
                stopped |= event.status == "knock_out"
                uncertain |= not event.history_complete
            elif event.event == "payment":
                if event.date != day or event.payment_date != day:
                    raise ValueError(f"Payment outside its joint session for {q.trade_id}")
                booked = pending.pop(day, 0.0)
                if not np.isclose(booked, event.payment, rtol=1e-12, atol=1e-11, equal_nan=True):
                    raise ValueError(f"Payment differs from accrued fixings for {q.trade_id}")
                paid, due = event.payment, True
            else:
                raise ValueError(f"Unknown event {event.event}")
            event = next(records, None)
        if day == q.maturity and remaining != 0:
            raise ValueError(f"Incomplete scheduled fixings for {q.trade_id}")
        # At issue both components are zero by the zero-premium terms. A missing live
        # mark never prevents a fixing or cash transfer established from native events.
        unpaid = {d: v for d, v in pending.items() if v != 0.0}
        next_date = min(unpaid, default=None)
        if next_date is not None and (next_date <= day or day == q.maturity):
            raise ValueError(f"Overdue settlement for {q.trade_id}")
        fixed = sum(
            v * np.exp(-rates.get(day, np.nan) * (d - day).days / 365) for d, v in unpaid.items()
        )
        live = remaining > 0 and not stopped
        future = 0.0
        mark = marks.get((q.trade_id, day))
        if live and day != q.issue:
            future = (
                mark.future_fixings_pv
                if not uncertain
                and mark
                and mark.status == "ok"
                and np.isfinite(mark.future_fixings_pv)
                else np.nan
            )
        if mark and mark.status in ("ok", "fixed", "settled") and np.isfinite(fixed):
            if not np.isclose(fixed, mark.fixed_unpaid_pv, atol=1e-10, rtol=1e-12):
                raise ValueError(
                    f"Ex-payment receivable differs from mark for {q.trade_id} on {day}"
                )
        yield (
            day,
            UnitClose(
                paid,
                due,
                fixed,
                future,
                remaining if live else 0,
                stopped,
                uncertain and live,
                next_date,
                unpaid.get(next_date, 0.0),
            ),
        )


def prepare_unit_closes(issues, events, marks, sessions, rates):
    """Replay each quoted trade once and share its cash, risk and PV across all funded books."""
    if sessions.empty or not sessions.is_monotonic_increasing or not sessions.is_unique:
        raise ValueError("Require an ordered, unique joint session calendar")
    if issues.trade_id.duplicated().any() or issues.duplicated(["issue", "name", "side"]).any():
        raise ValueError("Duplicate quote candidate")
    if not issues.issue.isin(sessions).all() or not (issues.maturity > issues.issue).all():
        raise ValueError("Invalid issue or maturity dates")
    if not issues.loc[issues.maturity <= sessions[-1], "maturity"].isin(sessions).all():
        raise ValueError("Contract maturity is missing from the joint calendar")
    if (
        issues.issue.dt.to_period("M").nunique() != issues.issue.nunique()
        or not issues.name.isin(NAMES).all()
        or not issues.side.isin(SIDES).all()
        or not issues.groupby(["issue", "side"]).size().eq(len(NAMES)).all()
        or not issues.groupby("issue").size().eq(len(NAMES) * len(SIDES)).all()
    ):
        raise ValueError("Each roll requires one explicit quote decision per name and direction")
    good = issues.loc[issues.issued]
    if (
        not issues.issued.eq(issues.quote_status.eq("ok")).all()
        or not np.isfinite(good[["spot", "notional", "strike_ratio", "scheduled_fixings"]])
        .all()
        .all()
        or not (good[["spot", "notional", "strike_ratio", "scheduled_fixings"]] > 0).all().all()
    ):
        raise ValueError("Invalid accepted quote terms")
    if (
        events.duplicated(["trade_id", "date", "event"]).any()
        or marks.duplicated(["trade_id", "date"]).any()
    ):
        raise ValueError("Duplicate event or mark")
    if (
        not events.trade_id.isin(good.trade_id).all()
        or not marks.trade_id.isin(good.trade_id).all()
    ):
        raise ValueError("Event or mark has no issued trade")
    # Stable contractual ordering handles a fixing and payment on the same date.
    ordered = events.sort_values(["trade_id", "date", "event"])
    blocks = {k: v for k, v in ordered.groupby("trade_id", sort=False)}
    values = {(r.trade_id, r.date): r for r in marks.itertuples()}
    daily = defaultdict(dict)
    for q in good.itertuples():
        days = sessions[(sessions >= q.issue) & (sessions <= q.maturity)]
        rows = blocks.get(q.trade_id)
        observations = rows.itertuples() if rows is not None else ()
        for day, obs in _unit_closes(q, days, observations, values, rates):
            daily[day][q.trade_id] = obs
    return daily


@dataclass(frozen=True)
class Allocation:
    quote: object
    slot: int
    name_index: int
    status: str
    notional: float
    scale: float


def _allocate(quotes, slot, cash, leverage, policy):
    opening = cash[slot].sum()
    all_ok = all(q.issued for q in quotes)
    if np.isfinite(opening) and opening > 0:
        cash[slot] = opening / len(NAMES)
    elif not np.isfinite(opening):
        cash[slot] = np.nan
    for q in quotes:
        if not np.isfinite(opening):
            status = "unknown_capital"
        elif opening <= 0:
            status = "depleted"
        elif not q.issued:
            status = q.quote_status
        elif policy == "all_three" and not all_ok:
            status = "composition_skip"
        else:
            status = "funded"
        allocation = (
            opening * leverage / len(NAMES) if np.isfinite(opening) and opening > 0 else 0.0
        )
        notional = allocation if status == "funded" else 0.0
        # A viable quote with an unknown funding base has an unresolved allocation.
        if status == "unknown_capital" and q.issued and (policy == "individual" or all_ok):
            notional = np.nan
        scale = notional / q.notional if q.issued else 0.0
        yield Allocation(q, slot, NAMES.index(q.name), status, notional, scale), opening


def _name_row():
    return dict(
        funded_legs=0,
        live_legs=0,
        stopped_legs=0,
        unavailable_legs=0,
        unresolved_legs=0,
        unpriced_legs=0,
        issued_notional=0.0,
        live_notional=0.0,
        remaining_max_units=0.0,
        fixed_unpaid_pv=0.0,
        future_fixings_pv=0.0,
        next_payment_date=None,
        next_payment=0.0,
    )


def _next_payment(row, date, amount):
    if date is None:
        return
    if row["next_payment_date"] is None or date < row["next_payment_date"]:
        row["next_payment_date"], row["next_payment"] = date, amount
    elif date == row["next_payment_date"]:
        row["next_payment"] += amount


def _measure(row, a, obs):
    q = a.quote
    if a.status != "funded":
        row["unavailable_legs"] += 1
        if np.isnan(a.notional):
            row["unresolved_legs"] += 1
            row["issued_notional"] = np.nan
            if obs.remaining:
                row["live_notional"] = row["remaining_max_units"] = np.nan
            if obs.fixed_pv != 0:
                row["fixed_unpaid_pv"] = np.nan
            if obs.future_pv != 0:
                row["future_fixings_pv"] = np.nan
            _next_payment(row, obs.next_date, np.nan)
        return
    row["funded_legs"] += 1
    row["issued_notional"] += a.notional
    row["stopped_legs"] += int(obs.stopped)
    row["live_legs"] += int(obs.remaining > 0 and not obs.uncertain)
    row["unresolved_legs"] += int(obs.uncertain)
    row["live_notional"] += np.nan if obs.uncertain else a.notional * (obs.remaining > 0)
    row["remaining_max_units"] += 2 * obs.remaining * a.notional / (q.spot * q.scheduled_fixings)
    row["fixed_unpaid_pv"] += a.scale * obs.fixed_pv
    row["future_fixings_pv"] += a.scale * obs.future_pv
    row["unpriced_legs"] += int(not np.isfinite(obs.future_pv + obs.fixed_pv))
    _next_payment(row, obs.next_date, a.scale * obs.next_amount)


def _fund_book(sessions, rolls, units, tier, side, policy, tables):
    book = dict(tier=tier, side=side, composition=policy)
    cash = np.repeat(initial_accounts()[:, None] / len(NAMES), len(NAMES), axis=1)
    active = {}
    for day in sessions:
        key = dict(date=day, **book)
        opening = cash.sum(axis=0)
        paid = np.zeros(len(NAMES))
        today = units.get(day, {})
        for tid, a in list(active.items()):
            q = a.quote
            if a.status == "funded" or np.isnan(a.notional):
                obs = today[tid]
                if obs.payment_due:
                    amount = 0.0 if obs.paid == 0 else a.scale * obs.paid
                    cash[a.slot, a.name_index] += amount
                    paid[a.name_index] += amount
                    tables["cash_journal"].append(
                        dict(**key, trade_id=tid, name=q.name, payment=amount)
                    )
            if day >= q.maturity:
                del active[tid]
        if day in rolls:
            slot = annual_slot(day)
            if any(a.slot == slot for a in active.values()):
                raise ValueError("Annual slot rolls before the earlier contract matures")
            for a, capital in _allocate(rolls[day], slot, cash, LEVERAGE[tier], policy):
                q = a.quote
                active[q.trade_id] = a
                tables["allocations"].append(
                    dict(
                        **key,
                        trade_id=q.trade_id,
                        name=q.name,
                        maturity=q.maturity,
                        slot=slot + 1,
                        opening_capital=capital,
                        quote_status=q.quote_status,
                        funding_status=a.status,
                        reserved_capital=max(capital, 0.0) / len(NAMES),
                        issued_notional=a.notional,
                        strike_ratio=q.strike_ratio,
                    )
                )
        metrics = [_name_row() for _ in NAMES]
        for tid, a in active.items():
            _measure(metrics[a.name_index], a, today.get(tid))
        total = _name_row()
        # Index-point quantities in SPX, SX5E and NKY have different units.
        del total["remaining_max_units"]
        for j, (name, row) in enumerate(zip(NAMES, metrics)):
            _next_payment(total, row["next_payment_date"], row["next_payment"])
            for col in total.keys() - {"next_payment_date", "next_payment"}:
                total[col] += row[col]
            balance = cash[:, j].sum()
            row.update(
                **key,
                name=name,
                beginning_cash=opening[j],
                cash=balance,
                paid=paid[j],
                nav=balance + row["fixed_unpaid_pv"] + row["future_fixings_pv"],
            )
            tables["by_name"].append(row)
        nav = cash.sum() + total["fixed_unpaid_pv"] + total["future_fixings_pv"]
        tables["daily"].append(
            dict(
                **key,
                **total,
                beginning_cash=opening.sum(),
                cash=cash.sum(),
                paid=paid.sum(),
                nav=nav,
                valued=np.isfinite(nav),
                depleted_slots=int((cash.sum(axis=1) <= 0).sum()),
                unknown_slots=int(np.isnan(cash.sum(axis=1)).sum()),
            )
        )
        for row in metrics:
            row["live_notional_share"] = (
                row["live_notional"] / total["live_notional"]
                if total["live_notional"] > 0
                else np.nan
            )


def funded_indices(issues, events, marks, sessions, rates):
    """Build six indices and the all-three sensitivity on the supplied joint reporting calendar.

    Issues include rejected quotes. Events and marks have the Stage 4 column names and
    datetime date fields. Rates are dated annual continuously compounded USD rates.
    All accounts start at USD 100 per index divided across twelve calendar months.
    """
    units = prepare_unit_closes(issues, events, marks, sessions, rates)
    tables = {name: [] for name in ("daily", "by_name", "allocations", "cash_journal")}
    for side in SIDES:
        rolls = {
            d: list(df.itertuples()) for d, df in issues[issues.side.eq(side)].groupby("issue")
        }
        for policy in POLICIES:
            for tier in LEVERAGE:
                _fund_book(sessions, rolls, units, tier, side, policy, tables)
    result = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    if result["cash_journal"].empty:
        result["cash_journal"] = pd.DataFrame(
            columns=["date", "tier", "side", "composition", "trade_id", "name", "payment"]
        )
    daily = result["daily"]
    grouped = daily.groupby(["tier", "side", "composition"]).nav
    daily["beginning_nav"] = grouped.shift()
    daily["daily_return"] = grouped.transform(consecutive_returns)
    return result
