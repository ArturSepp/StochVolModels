"""Reconcile portfolio NAVs to cash, original notionals and archived or recovered unit marks."""

import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def reconcile(daily, mark_file):
    recovered = pd.read_csv(mark_file)
    accrual_marks = recovered["product"].isin(("accumulator", "decumulator"))
    if not recovered.loc[accrual_marks, "pv_change_bp"].between(0.0, 0.25).all():
        raise ValueError("Uncertified accrued-product mark in delivered values")
    if not recovered.loc[~accrual_marks, "width_bp"].between(0.0, 1.0).all():
        raise ValueError("Uncertified BRC dependence width in delivered values")
    days = set(daily.loc[daily.nav_reconstructed, "date"])
    brc = HERE / "svm_results"
    issue = (
        pd.read_csv(brc / "issuance_coupons.csv").query("issued").rename(columns={"day": "issue"})
    )
    key = json.loads((brc / "run_manifest.json").read_text())["price_key"]
    records = []
    with sqlite3.connect((HERE / ".svm_work/replay.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        for day in sorted(days):
            payload = db.execute(
                "SELECT data FROM marks WHERE key=? AND day=?", (key, day)
            ).fetchone()[0]
            for r in json.loads(payload)["rows"]:
                if r["issue"] <= day < r["payment"]:
                    records.append((day, r["issue"], r["label"], r["redemption"], r["status"]))
    b = pd.DataFrame(
        records, columns=["date", "issue", "label", "original_redemption", "old_status"]
    ).merge(
        issue[["issue", "label", "payment", "units", "coupon", "initial_redemption"]],
        on=["issue", "label"],
        validate="m:1",
    )
    changes = recovered[recovered["product"].isin(issue.label)].rename(columns={"product": "label"})
    b = b.merge(
        changes[["date", "issue", "label", "mark"]],
        how="left",
        on=["date", "issue", "label"],
        validate="1:1",
    )
    np.testing.assert_array_equal(b.old_status.ne("ok"), b.mark.notna())
    redemption = b.mark.fillna(b.original_redemption)
    elapsed = (pd.to_datetime(b.date) - pd.to_datetime(b.issue)) / (
        pd.to_datetime(b.payment) - pd.to_datetime(b.issue)
    )
    b["position"] = b.units * (
        redemption + elapsed * b.coupon + (1 - elapsed) * (1 - b.initial_redemption)
    )
    if not np.isfinite(b.position).all():
        raise ValueError("Missing funded BRC value in cash reconstruction")
    bnav = b.groupby(["date", "label"]).position.sum()
    cash = pd.read_csv(brc / "daily_attribution.csv").rename(columns={"day": "date"})
    cash = cash[cash.date.isin(days)].set_index(["date", "label"]).cash
    bnav = cash + bnav.reindex(cash.index, fill_value=0.0)

    accrual = HERE / "accumulator_results"
    units = pd.read_csv(accrual / "allocations.csv").query(
        "composition=='individual' and issued_notional>0"
    )
    marks = pd.read_csv(accrual / "marks.csv", usecols=["trade_id", "date", "value"])
    marks = marks[marks.date.isin(days)]
    changes = recovered[recovered["product"].isin(("accumulator", "decumulator"))].rename(
        columns={"issue": "trade_id"}
    )
    marks = marks.merge(
        changes[["date", "trade_id", "mark"]], on=["date", "trade_id"], how="left", validate="1:1"
    )
    a = marks.merge(
        units[["trade_id", "side", "tier", "maturity", "issued_notional"]],
        on="trade_id",
        validate="m:m",
    )
    a = a[a.date < a.maturity]
    if a.duplicated(["date", "trade_id", "tier"]).any():
        raise ValueError("Repeated funded accrual position")
    np.testing.assert_array_equal(a.value.isna(), a.mark.notna())
    a["position"] = a.value.fillna(a.mark) * a.issued_notional / 100
    if not np.isfinite(a.position).all():
        raise ValueError("Missing funded accrual value in cash reconstruction")
    a["series"] = a.side + "_" + a.tier
    anav = a.groupby(["date", "series"]).position.sum()
    cash = pd.read_csv(accrual / "daily.csv").query("composition=='individual'")
    cash = (
        cash[cash.date.isin(days)]
        .assign(series=lambda v: v.side + "_" + v.tier)
        .set_index(["date", "series"])
        .cash
    )
    anav = cash + anav.reindex(cash.index, fill_value=0.0)
    check = pd.concat([bnav.rename_axis(["date", "series"]), anav]).sort_index()
    expected = daily[daily.date.isin(days)].set_index(["date", "series"]).nav.sort_index()
    if not check.index.equals(expected.index):
        raise ValueError("Cash reconstruction does not cover the same books")
    np.testing.assert_allclose(check, expected, rtol=1e-11, atol=1e-10)
    return dict(
        dates=len(days),
        portfolio_closes=len(check),
        max_abs_nav_difference=float((check - expected).abs().max()),
    )
