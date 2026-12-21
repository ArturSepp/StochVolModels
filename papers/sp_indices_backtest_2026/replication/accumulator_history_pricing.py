"""Checkpoint certified issue quotes and daily post-close marks under full input fingerprints."""

from concurrent.futures import as_completed
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import sqlite3
from time import process_time

import numpy as np
import pandas as pd

from accumulator_events import EVENT_COLUMNS, PAYMENT_COLUMNS, mark, reconcile, replay
from accumulator_inputs import marginal_model
from svm_brc_inputs import NAMES
from stochvolmodels.pricers.accumulator import (
    AccumulatorPdeConfig,
    quote_accumulator_strike,
    value_accumulator,
)
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState


def key_for(task, identity):
    kind, terms, state, model, discounts, strike = task
    surface = model.surfaces[0]
    h = sha256(
        json.dumps(
            [
                identity,
                kind,
                model.asof,
                model.asset_ids,
                model.currencies,
                model.settlement_currency,
                terms.currency,
                terms.direction.value,
                terms.original_spot,
                terms.barrier,
                terms.notional,
                state.asof,
                state.elapsed,
                state.stopped,
                state.history_complete,
                strike,
                asdict(AccumulatorPdeConfig()),
            ],
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
    )
    for a in (
        terms.fixing_times,
        terms.payment_times,
        terms.payment_indices,
        state.fixed_unpaid,
        model.curve_times,
        model.forward_levels,
        model.fx_vols,
        model.equity_fx_correlations,
        model.correlation,
        surface.times,
        surface.grid.nodes,
        surface.values,
        discounts,
    ):
        v = np.ascontiguousarray(a)
        h.update(str((v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def price(task):
    kind, terms, state, model, discounts, strike = task
    kwargs = dict(discount_factors=discounts, discount_currency=terms.currency)
    t = process_time()
    if kind == "quote":
        q = quote_accumulator_strike(terms, model, **kwargs)
        row = dict(quote_status=str(q.status), strike_ratio=q.strike_ratio, par_pv=q.par_residual)
    else:
        q = value_accumulator(terms, state, model, strike_ratio=strike, **kwargs)
        row = dict(
            status=str(q.status),
            value=q.value,
            fixed_unpaid_pv=q.fixed_unpaid_pv,
            future_fixings_pv=q.future_fixings_pv,
        )
    dg = q.diagnostics
    return dict(
        **row,
        grid_nodes=dg.nodes if dg else 0,
        domain_half_width=dg.half_width if dg else 0,
        substeps=dg.substeps if dg else 0,
        peak_boundary_mass=dg.peak_boundary_mass if dg else 0.0,
        pv_change_bp=dg.pv_change_bp if dg else 0.0,
    ), process_time() - t


class Checkpoints:
    def __init__(self, path, identity, pool):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS valuations (key TEXT PRIMARY KEY, kind TEXT, "
            "trade TEXT, day TEXT, result TEXT, cpu_seconds REAL)"
        )
        self.identity = identity
        self.pool = pool
        self.pending = []
        self.hits = self.solved = 0

    def request(self, task, record):
        key = key_for(task, self.identity)
        record["valuation_key"] = key
        row = self.db.execute("SELECT result FROM valuations WHERE key=?", (key,)).fetchone()
        if row:
            record.update(json.loads(row[0]))
            self.hits += 1
        else:
            self.pending.append((key, task, record))
        if len(self.pending) >= 128:
            self.flush()

    def flush(self):
        jobs = {
            self.pool.submit(price, task): (key, task[0], record)
            for key, task, record in self.pending
        }
        for job in as_completed(jobs):
            key, kind, record = jobs[job]
            result, seconds = job.result()
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO valuations VALUES(?,?,?,?,?,?)",
                    (
                        key,
                        kind,
                        record["trade_id"],
                        str(record.get("date", record.get("issue")).date()),
                        json.dumps(result),
                        seconds,
                    ),
                )
            record.update(result)
            self.solved += 1
        self.pending.clear()


@dataclass
class Held:
    terms: object
    schedule: object
    closes: np.ndarray
    state: object
    strike: float


def issue_book(inputs, checkpoint):
    records = []
    contracts = {}
    for issue in inputs.rolls:
        for name in NAMES:
            schedule = inputs.schedule(issue, name)
            maturity = schedule.fixings[-1]
            mkt = inputs.market.panel.loc[issue]
            avail = inputs.coverage.loc[(issue, name)]
            model = (
                marginal_model(inputs.market, inputs.fits, inputs.coverage, issue, name, maturity)
                if avail.inputs_ok
                else None
            )
            for side in AccumulatorDirection:
                tid = f"{issue.date()}_{name}_{side.value}"
                rec = dict(
                    trade_id=tid,
                    issue=issue,
                    maturity=maturity,
                    name=name,
                    side=side.value,
                    spot=mkt[name],
                    notional=100.0,
                    scheduled_fixings=len(schedule.fixings),
                    barrier=mkt[name]
                    * (1.05 if side == AccumulatorDirection.ACCUMULATOR else 0.95),
                    fit_status=avail.fit_status,
                    rate=mkt.rate,
                    fx_vol=avail.fx_vol,
                    equity_fx=avail.equity_fx,
                    quote_status="unavailable_inputs",
                    strike_ratio=np.nan,
                    par_pv=np.nan,
                )
                records.append(rec)
                if model is None:
                    continue
                terms = schedule.terms(name, side, mkt[name], 100.0)
                state = AccumulatorState.at_issue(terms, str(issue.date()))
                contracts[tid] = (terms, schedule)
                checkpoint.request(
                    ("quote", terms, state, model, np.exp(-mkt.rate * terms.payment_times), None),
                    rec,
                )
    checkpoint.flush()
    q = pd.DataFrame(records)
    q["issued"] = q.quote_status.eq("ok")
    return q, contracts


def historical_trades(inputs, checkpoint, quotes, contracts):
    events, paid, valuations = [], [], []
    starts = {}
    end = inputs.dates[-1]
    for q in quotes.loc[quotes.issued].itertuples():
        terms, schedule = contracts[q.trade_id]
        native = inputs.closes[q.name + "_PX_LAST"]
        e, _ = replay(schedule, terms, q.strike_ratio, native, min(end, q.maturity))
        paid.append(reconcile(schedule, terms, q.strike_ratio, native, min(end, q.maturity), e))
        events.append(e)
        closes = native.reindex(schedule.fixings).to_numpy(dtype=float)
        closes = np.where(np.isfinite(closes) & (closes > 0), closes, np.nan)
        starts.setdefault(q.issue, []).append(
            (
                q.trade_id,
                Held(
                    terms,
                    schedule,
                    closes,
                    AccumulatorState.at_issue(terms, str(q.issue.date())),
                    q.strike_ratio,
                ),
            )
        )
    active = {}
    for idx, date in enumerate(inputs.dates):
        for tid, leg in starts.get(date, []):
            active[tid] = leg
        for tid, leg in list(active.items()):
            t, s = leg.terms, leg.schedule
            elapsed = (date - s.issue).days / 365.0
            begin = leg.state.next_fixing(t)
            stop = s.fixings.searchsorted(date, side="right")
            state, _ = leg.state.advance(
                t,
                asof=str(date.date()),
                elapsed=elapsed,
                closes=leg.closes[begin:stop],
                strike_ratio=leg.strike,
            )
            leg.state = state
            row = dict(
                trade_id=tid,
                date=date,
                stopped=state.stopped,
                history_complete=state.history_complete,
                remaining_fixings=0 if state.stopped else len(s.fixings) - stop,
            )
            if date == s.issue:
                row.update(status="ok", value=0.0, future_fixings_pv=0.0, fixed_unpaid_pv=0.0)
            elif (
                not state.history_complete
                or not row["remaining_fixings"]
                or not inputs.coverage.at[(date, t.asset_id), "inputs_ok"]
            ):
                row.update(
                    mark(s, t, state, leg.strike, inputs.market, inputs.fits, inputs.coverage)
                )
            else:
                model = marginal_model(
                    inputs.market, inputs.fits, inputs.coverage, date, t.asset_id, s.fixings[-1]
                )
                if model.curve_times[-1] < t.fixing_times[-1] - elapsed:
                    # ACT/365 subtraction can put the last fixing one ulp beyond its calendar tenor.
                    model = marginal_model(
                        inputs.market,
                        inputs.fits,
                        inputs.coverage,
                        date,
                        t.asset_id,
                        s.fixings[-1] + pd.Timedelta(days=1),
                    )
                ids = state.outstanding_payments(t)
                dfs = np.exp(
                    -inputs.market.panel.at[date, "rate"] * (t.payment_times[ids] - elapsed)
                )
                checkpoint.request(("mark", t, state, model, dfs, leg.strike), row)
            valuations.append(row)
            if date == s.fixings[-1]:
                del active[tid]
        if (idx + 1) % 100 == 0:
            print(
                f"{date.date()}  {idx + 1}/{len(inputs.dates)} sessions  "
                f"{checkpoint.solved} new valuations  {checkpoint.hits} reused",
                flush=True,
            )
    checkpoint.flush()
    return (
        pd.concat(events, ignore_index=True) if events else pd.DataFrame(columns=EVENT_COLUMNS),
        pd.concat(paid, ignore_index=True) if paid else pd.DataFrame(columns=PAYMENT_COLUMNS),
        pd.DataFrame(
            valuations,
            columns=[
                "trade_id",
                "date",
                "status",
                "value",
                "future_fixings_pv",
                "fixed_unpaid_pv",
                "stopped",
                "history_complete",
                "remaining_fixings",
                "valuation_key",
                "grid_nodes",
                "substeps",
                "domain_half_width",
                "peak_boundary_mass",
                "pv_change_bp",
            ],
        ),
    )
