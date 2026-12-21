"""Rebuild fixing cash, payments, funded positions and index histories for the 2% case."""

import argparse
import pickle
import sqlite3
from pathlib import Path

import cash_books as cash
import numpy as np
import pandas as pd

from price_fee import FEE, WINDOW_DATES, roots


def unit_ledgers(rep, work, output):
    with (work / "mapping.pkl").open("rb") as src:
        mapping = pickle.load(src)
    with sqlite3.connect(work / "fee.sqlite") as db:
        quotes = pd.read_sql_query("select * from quotes", db)
    jobs = []
    for case, archive in roots(rep).items():
        dest = output / case
        dest.mkdir(parents=True, exist_ok=True)
        q = pd.read_parquet(archive / "accrual_issues.parquet")
        from svm_brc_inputs import load_market

        market = load_market(
            rep / ".market_cache" if case == "baseline" else archive / "market_cache"
        )
        q["market_id"] = [mapping[case][d, n] for d, n in zip(q.issue, q.name)]
        q = q.merge(quotes, on=["trade_id", "market_id"], how="left", validate="1:1")
        assert q.issued.equals(q.strike.notna())
        q = q.rename(columns={"strike_ratio": "gross_strike", "strike": "fee_strike"})
        q.to_parquet(dest / "accrual_issues.parquet", index=False)
        trade = q.query("issued").set_index("trade_id")
        events = (
            pd.read_parquet(archive / "accrual_events.parquet")
            .query("event=='fixing'")
            .copy()
        )
        assert set(events.status) <= {"cancelled", "fixed", "knock_out"}
        events = events.join(
            trade[["spot", "side", "scheduled_fixings", "gross_strike", "fee_strike"]],
            on="trade_id",
            validate="m:1",
        )
        live = events.status.eq("fixed")
        sign = np.where(events.side.eq("accumulator"), 1.0, -1.0)
        for prefix in ("gross", "fee"):
            intrinsic = sign * (
                events.native_close / events.spot - events[prefix + "_strike"]
            )
            amount = (
                100 / events.scheduled_fixings * (intrinsic + np.minimum(intrinsic, 0))
            )
            events[prefix + "_cash"] = amount.where(live, 0.0)
        np.testing.assert_allclose(
            events.gross_cash, events.fixed_cash, rtol=0, atol=1e-11
        )
        assert (events.fee_cash <= events.gross_cash + 1e-11).all()
        cashflow = events.groupby(["trade_id", "payment_date"])[
            ["gross_cash", "fee_cash"]
        ].sum()
        pay = pd.read_parquet(archive / "accrual_payments.parquet").set_index(
            ["trade_id", "payment_date"]
        )
        pay = pay.join(cashflow, validate="1:1")
        np.testing.assert_allclose(pay.payment, pay.gross_cash, atol=1e-10)
        pay.reset_index().to_parquet(dest / "accrual_payments.parquet", index=False)
        marks = pd.read_parquet(archive / "accrual_unit_values.parquet")
        marks = marks.merge(
            trade[["issue", "maturity", "name", "fee_strike"]],
            on="trade_id",
            validate="m:1",
        )
        marks = (
            marks[marks.date < marks.maturity]
            .sort_values(["trade_id", "date"])
            .reset_index(drop=True)
        )
        marks["market_id"] = [
            mapping[case][d, n] for d, n in zip(marks.date, marks.name)
        ]
        marks["rate"] = market.panel.rate.reindex(marks.date).values
        marks["fee_fixed"] = 0.0
        marks["gross_fixed"] = 0.0
        marks["live"] = (
            (marks.date > marks.issue)
            & (~marks.stopped)
            & marks.remaining_fixings.gt(0)
        )
        active = events[live].sort_values("date")
        groups = marks.groupby("trade_id").indices
        for (tid, payment), fix in active.groupby(["trade_id", "payment_date"]):
            idx = groups[tid]
            days = marks.date.values[idx]
            idx = idx[
                (days >= fix.date.iloc[0].to_datetime64())
                & (days < payment.to_datetime64())
            ]
            if not len(idx):
                continue
            j = fix.date.values.searchsorted(marks.date.values[idx], side="right") - 1
            df = np.exp(
                -marks.rate.values[idx]
                * (payment - marks.date.iloc[idx]).dt.days.to_numpy()
                / 365.0
            )
            for basis in ("gross", "fee"):
                col = basis + "_fixed"
                marks.loc[idx, col] += df * fix[basis + "_cash"].to_numpy().cumsum()[j]
        checked = marks.fixed_unpaid_pv.notna()
        np.testing.assert_allclose(
            marks.loc[checked, "gross_fixed"],
            marks.loc[checked, "fixed_unpaid_pv"],
            atol=1e-10,
        )
        assert marks.history_complete.all()
        tasks = marks.loc[
            marks.live, ["trade_id", "market_id", "fee_strike", "date"]
        ].rename(columns={"fee_strike": "strike"})
        tasks["priority"] = tasks.date.dt.strftime("%Y-%m-%d").isin(WINDOW_DATES)
        jobs.append(tasks.drop(columns="date"))
        marks[
            [
                "trade_id",
                "date",
                "issue",
                "fee_fixed",
                "market_id",
                "fee_strike",
                "unit_reconstructed",
                "live",
                "unit_pv",
                "gross_fixed",
            ]
        ].to_parquet(work / (case + "_units.parquet"), index=False)
        print(case, len(tasks), "live accrual marks", flush=True)
    jobs = pd.concat(jobs).drop_duplicates().sort_values("priority", ascending=False)
    jobs.to_parquet(work / "mark_jobs.parquet", index=False)
    print("Unique marks", len(jobs), "priority", jobs.priority.sum(), flush=True)


def unit_brc(root, dest):
    q = pd.read_parquet(root / "brc_issues.parquet")
    q["fee_coupon"] = q.coupon - FEE / q.discount
    ok = q.issued
    np.testing.assert_allclose(
        (q.initial_redemption + q.discount * q.fee_coupon)[ok], 1 - FEE, atol=1e-12
    )
    assert q.fee_coupon[ok].gt(0).all()
    q.to_parquet(dest / "brc_issues.parquet", index=False)
    terms = q[["day", "label", "coupon", "fee_coupon"]].rename(
        columns={"day": "issue", "label": "series"}
    )
    v = pd.read_parquet(root / "brc_position_values.parquet").merge(
        terms.drop(columns="coupon"), on=["issue", "series"], validate="m:1"
    )
    elapsed = (pd.to_datetime(v.date) - pd.to_datetime(v.issue)) / (
        pd.to_datetime(v.payment) - pd.to_datetime(v.issue)
    )
    v["fee_value"] = v.unit_pv + elapsed * (v.fee_coupon - v.coupon)
    p = (
        pd.read_parquet(root / "brc_payments.parquet")
        .rename(columns={"label": "series"})
        .merge(terms.drop(columns="coupon"), on=["issue", "series"], validate="m:1")
    )
    p["payout"] = p.observed_redemption + p.fee_coupon
    return q, p, v


def build(rep, work, output, partial=False):
    levels = pd.read_csv(
        rep
        / "validation_candidates/20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",
        parse_dates=["date"],
        index_col="date",
    ).BIL_TR
    with sqlite3.connect(work / "fee.sqlite") as db:
        marks = pd.read_sql_query("select * from marks", db).rename(
            columns={"strike": "fee_strike"}
        )
    for case, root in roots(rep).items():
        dest = output / case
        bq, bp, bv = unit_brc(root, dest)
        gross = pd.concat(
            [
                pd.read_csv(
                    root / name,
                    parse_dates=["date"],
                    dtype={
                        "return_uses_recovery": "boolean",
                        "return_endpoint_has_nky_estimate": "boolean",
                    },
                    low_memory=False,
                )
                for name in ("daily_indices.csv", "all_three_daily.csv")
            ],
            ignore_index=True,
        )
        days = pd.DatetimeIndex(sorted(gross.date.unique()))
        targets = days[days.strftime("%Y-%m-%d").isin(WINDOW_DATES)]
        rates = levels.reindex(days).pct_change(fill_method=None).fillna(0)
        assert levels.reindex(days).notna().all()
        av = pd.read_parquet(work / (case + "_units.parquet"))
        if partial:
            av = av[av.date.isin(targets)]
        av = av.merge(
            marks,
            on=["trade_id", "market_id", "fee_strike"],
            how="left",
            validate="m:1",
        )
        assert av.loc[av.live, "future"].notna().all(), (case, "incomplete mark grid")
        av["net_pv"] = (av.fee_fixed + av.future.fillna(0.0)).where(
            av.date.ne(av.issue), -100 * FEE
        )
        av["gross_unit_reconstructed"] = av.unit_reconstructed
        av["unit_reconstructed"] |= av.deep.eq(1)
        if not partial:
            av.to_parquet(dest / "accrual_marks.parquet", index=False)
        pa = pd.read_parquet(dest / "accrual_payments.parquet").rename(
            columns={"trade_id": "contract", "payment_date": "date"}
        )
        pa["payout"] = pa.fee_cash / 100
        alloc = pd.read_parquet(root / "accrual_allocations.parquet")
        stage5root = rep / (
            "validation_candidates/20261128/stage5/estimated_6m_exhibits"
            if case == "estimated_6m"
            else "validation_candidates/20261127/stage5/paired_exhibits"
        )
        stage5 = (
            pd.read_parquet(stage5root / case / "daily.parquet")
            .set_index(["series", "basis", "date"])
            .sort_index()
        )
        ledgers = []
        rolls = []
        for series in cash.SERIES:
            basket = series in list(cash.SERIES)[:4]
            for composition in (
                ["individual"] if basket else ["individual", "all_three"]
            ):
                if basket:
                    q = bq[bq.label == series].rename(columns={"day": "date"}).copy()
                    q["eligible"] = q.issued
                    q["contract"] = q.date
                    q["asset"] = 0
                    p = bp[bp.series == series].rename(
                        columns={"issue": "contract", "day": "date"}
                    )
                    v = bv[bv.series == series].rename(
                        columns={
                            "issue": "contract",
                            "unit_pv": "gross_unit_pv",
                            "fee_value": "unit_pv",
                        }
                    )
                    v = v.copy()
                    v["date"] = pd.to_datetime(v.date)
                    gross_pay = p.assign(payout=p.observed_redemption + p.coupon)
                    lev = None
                else:
                    side, tier = series.split("_")
                    q = (
                        alloc[
                            (alloc.side == side)
                            & (alloc.tier == tier)
                            & (alloc.composition == composition)
                        ]
                        .rename(columns={"trade_id": "contract"})
                        .copy()
                    )
                    q["eligible"] = q.issued_notional.gt(0)
                    q["asset"] = q.name.map(dict(zip(cash.NAMES, range(3))))
                    p = pa[pa.contract.isin(q.contract)]
                    v = (
                        av[av.trade_id.isin(q.contract)]
                        .rename(
                            columns={
                                "trade_id": "contract",
                                "unit_pv": "gross_unit_pv",
                                "net_pv": "unit_pv",
                            }
                        )
                        .copy()
                    )
                    v["unit_pv"] /= 100
                    v["gross_unit_pv"] /= 100
                    gross_pay = p.assign(payout=p.gross_cash / 100)
                    lev = cash.LEVERAGE[tier]
                q["date"] = pd.to_datetime(q.date)
                if partial:
                    v = v[v.date.isin(targets)]
                books = (
                    cash.events_by_day(q),
                    cash.events_by_day(p),
                    v[["date", "contract", "unit_pv", "unit_reconstructed"]],
                    lev,
                )
                gross_values = (
                    v[["date", "contract", "gross_unit_pv", "unit_reconstructed"]]
                    .rename(columns={"gross_unit_pv": "unit_pv"})
                    .copy()
                )
                if not basket:
                    gross_values["unit_reconstructed"] = v.gross_unit_reconstructed
                gross_books = books[0], cash.events_by_day(gross_pay), gross_values, lev
                for basis, r in [
                    ("zero_carry", np.zeros(len(days))),
                    ("cash_backed", rates),
                ]:
                    daily, rolled = cash.replay(days, r, *books)
                    control, _ = cash.replay(days, r, *gross_books)
                    comparison_days = targets if partial else days
                    if composition == "individual":
                        control_archive = stage5.loc[(series, basis)].loc[
                            comparison_days, "nav"
                        ]
                    elif basis == "zero_carry":
                        control_archive = (
                            gross[
                                gross.series.eq(series)
                                & gross.composition.eq(composition)
                            ]
                            .set_index("date")
                            .loc[comparison_days, "nav"]
                        )
                    else:
                        control_archive = None
                    if control_archive is not None:
                        np.testing.assert_allclose(
                            control.nav.loc[comparison_days],
                            control_archive,
                            rtol=0,
                            atol=3e-10,
                        )
                    daily["gross_nav"] = control.nav
                    daily["gross_cash"] = control.cash
                    if partial:
                        daily = daily.loc[targets].drop(
                            columns=["daily_return", "return_uses_recovery"]
                        )
                    daily = daily.reset_index().assign(
                        series=series, composition=composition, basis=basis
                    )
                    if not partial:
                        # The first roll can have negative initial derivative PV. Investors supplied USD 100.
                        daily["inception_return"] = np.where(
                            daily.date == days[0], daily.nav / 100 - 1, np.nan
                        )
                    reference = gross[
                        gross.series.eq(series) & gross.composition.eq(composition)
                    ].set_index("date")
                    daily["gross_nav_reconstructed"] = daily.date.map(
                        reference.nav_reconstructed
                    )
                    daily["gross_return_uses_recovery"] = daily.date.map(
                        reference.return_uses_recovery
                    )
                    for col in (
                        "nky_input_basis",
                        "nky_estimated",
                        "quote_status",
                        "anchor_date",
                        "anchor_age_days",
                        "nky_fit_status",
                        "qualified_nky_date",
                        "return_endpoint_has_nky_estimate",
                    ):
                        if col in reference:
                            daily[col] = daily.date.map(reference[col])
                    if "nky_estimated" not in daily:
                        daily["nky_estimated"] = False
                        daily["return_endpoint_has_nky_estimate"] = pd.array(
                            [
                                False if date != days[0] else pd.NA
                                for date in daily.date
                            ],
                            dtype="boolean",
                        )
                    if "funded_contracts_issued_on_estimate" in reference:
                        assert np.array_equal(
                            rolled.issued_size.gt(0),
                            rolled.contract.map(q.set_index("contract").eligible),
                        )
                        daily["funded_contracts_issued_on_estimate"] = daily.date.map(
                            reference.funded_contracts_issued_on_estimate
                        )
                    else:
                        daily["funded_contracts_issued_on_estimate"] = 0
                    ledgers.append(daily)
                    rolls.append(
                        rolled.assign(
                            series=series, composition=composition, basis=basis
                        )
                    )
        ledger = pd.concat(ledgers, ignore_index=True)
        assert (
            ledger.nav.gt(0).all()
            and not ledger.duplicated(["date", "series", "composition", "basis"]).any()
        )
        fname = "endpoints" if partial else "daily"
        ledger.to_parquet(dest / (fname + ".parquet"), index=False)
        pd.concat(rolls, ignore_index=True).to_parquet(
            dest / "rolls.parquet", index=False
        )
        print(case, fname, len(ledger), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["units", "endpoints", "daily"])
    p.add_argument("rep", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.step == "units":
        unit_ledgers(a.rep, a.work, a.output)
    else:
        build(a.rep, a.work, a.output, partial=a.step == "endpoints")
