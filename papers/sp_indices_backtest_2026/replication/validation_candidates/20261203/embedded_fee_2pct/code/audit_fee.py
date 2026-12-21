"""Independent checks on source hashes, fee quote PVs and daily reinvestment."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import price_fee as price


def receipts(rep, out):
    roots = price.roots(rep)
    paired = roots["baseline"].parent
    two = json.loads((paired / "manifest.json").read_text())
    three = json.loads((roots["estimated_6m"].parent / "audit.json").read_text())
    five = rep / "validation_candidates/20261128/stage5/estimated_6m_exhibits"
    frozen = json.loads((five / "manifest.json").read_text())
    files = {}
    for case, source in roots.items():
        est = case == "estimated_6m"
        hashes = {
            k.replace("\\", "/"): v
            for k, v in (three["outputs"] if est else two["files"]).items()
        }
        for name in (
            "accrual_issues.parquet",
            "accrual_events.parquet",
            "accrual_unit_values.parquet",
            "accrual_payments.parquet",
            "accrual_allocations.parquet",
            "brc_issues.parquet",
            "brc_position_values.parquet",
            "brc_payments.parquet",
            "daily_indices.csv",
            "all_three_daily.csv",
        ):
            rel = case + "/" + name
            actual = price.file_hash(source / name)
            if rel in hashes:
                assert actual == hashes[rel], rel
            if est and Path(name).stem in frozen["sources"]["replay_ledger_sha256"]:
                assert (
                    actual == frozen["sources"]["replay_ledger_sha256"][Path(name).stem]
                ), name
            files[str((source / name).relative_to(rep))] = actual
    for path, expected in {
        **two["frozen"],
        **frozen["sources"]["replication_inputs"],
    }.items():
        assert price.file_hash(rep / path) == expected, path
        files[path] = expected
    path = out / "input_hashes.json"
    if path.exists():
        assert json.loads(path.read_text()) == files, (
            "Frozen inputs changed during the fee replay"
        )
    else:
        path.write_text(json.dumps(files, indent=2))


def mc_checks(rep, work, out):
    sys.path.insert(
        0, str(rep / "validation_candidates/20261127/stage3/baseline_90d_pilot/code")
    )
    import check_stage3_mc as mc
    from run_accumulator_vintage import fixing_pnl, surviving_fixings
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig

    price.init_worker(work)
    quotes = pd.read_parquet(out / "estimated_6m/accrual_issues.parquet").set_index(
        "trade_id"
    )
    rows = []
    for date in ("2010-10-29", "2020-03-31"):
        a = date + "_NKY_accumulator"
        t, start, end = price.TERMS[a]
        market = int(quotes.at[a, "market_id"])
        model = price.model_for(market, (end - start).days)
        df = np.exp(-price.SNAPSHOTS[market][5] * t.payment_times[t.payment_indices])
        for seed in mc.SEEDS:
            cfg = LSVMonteCarloConfig(
                seed=seed, paths=mc.PATHS, steps_per_year=252, antithetic=True
            )
            paths, groups = mc.sample(t, model, cfg, 1)
            for side, sgn, barrier in (
                ("accumulator", 1, 1.05),
                ("decumulator", -1, 0.95),
            ):
                strike = quotes.at[date + "_NKY_" + side, "fee_strike"]
                eligible = surviving_fixings(paths, sgn, barrier)
                pv = (
                    mc.group_mean(
                        (eligible * df * fixing_pnl(paths, strike, sgn)).mean(axis=1),
                        groups,
                    )
                    * 100
                )
                se = mc.stderr(pv)
                estimate = pv.mean()
                assert abs(estimate + 2) <= 3 * se + 0.0025, (
                    date,
                    side,
                    seed,
                    estimate,
                    se,
                )
                rows.append(
                    {
                        "date": date,
                        "side": side,
                        "seed": seed,
                        "paths": mc.PATHS,
                        "fee_strike": strike,
                        "pde_target": -2.0,
                        "mc_pv": estimate,
                        "mc_se": se,
                    }
                )
    pd.DataFrame(rows).to_csv(out / "independent_mc.csv", index=False)
    print("Independent fee-strike simulations:", len(rows), "passed", flush=True)


def midlife_checks(rep, work, out):
    """Rebuild native state, fitted marginals and signed full PV for a mixed sample."""
    from accumulator_events import make_schedule
    from accumulator_inputs import marginal_model
    from audit_stress_marks import repaired_fit
    from stochvolmodels.pricers.accumulator import (
        AccumulatorPdeConfig,
        value_accumulator,
    )
    from stochvolmodels.products.accumulator import (
        AccumulatorDirection,
        AccumulatorState,
    )
    from svm_brc_inputs import joint_days, load_market, read_panel

    market_cache = rep / ".market_cache"
    native = read_panel(market_cache / "local_closes_lows.csv")
    coverage = pd.read_csv(
        rep / "accumulator_stage4/input_coverage.csv", parse_dates=["date"]
    ).set_index(["date", "name"])
    rows = []
    with sqlite3.connect(work / "fee.sqlite") as db:
        prices = pd.read_sql_query("select * from marks", db)
    for case, source in price.roots(rep).items():
        market = load_market(
            market_cache if case == "baseline" else source / "market_cache"
        )
        mfile = (
            rep / "svm_results/run_manifest.json"
            if case == "baseline"
            else source / "fit_manifest.json"
        )
        fitkey = json.loads(mfile.read_text())["fit_key"]
        database = (
            rep / ".svm_work/replay.sqlite3"
            if case == "baseline"
            else source / "checkpoints/replay.sqlite3"
        )
        with sqlite3.connect(
            database.as_uri() + "?mode=ro&immutable=1", uri=True
        ) as db:
            fits = {
                pd.Timestamp(d): json.loads(data)
                for d, data in db.execute(
                    "select day,data from fits where key=?", (fitkey,)
                )
            }
        q = pd.read_parquet(out / case / "accrual_issues.parquet").set_index("trade_id")
        u = (
            pd.read_parquet(work / (case + "_units.parquet"))
            .query("live")
            .merge(
                prices,
                left_on=["trade_id", "market_id", "fee_strike"],
                right_on=["trade_id", "market_id", "strike"],
            )
        )
        u["asset"] = u.trade_id.str.split("_").str[1]
        u["side"] = u.trade_id.str.split("_").str[-1]
        sampled = pd.concat(
            [
                u.groupby(["asset", "side", "unit_reconstructed"]).tail(1),
                u[u.deep.eq(1)].head(1),
                u[
                    u.date.isin(
                        pd.to_datetime(["2020-03-31", "2024-01-31", "2026-09-10"])
                    )
                ]
                .groupby("date")
                .head(1),
            ]
        ).drop_duplicates(["date", "trade_id"])
        assert len(sampled) >= 6
        for item in sampled.itertuples():
            date = item.date
            name = item.asset
            leg = q.loc[item.trade_id]
            entry = fits[date][name]
            if entry["status"] != "ok":
                entry, _ = repaired_fit(market.panel.loc[date], name, "three_anchors")
            cov = coverage.loc[[(date, name)]].copy()
            cov["inputs_ok"] = True
            schedule = make_schedule(
                leg.issue, leg.maturity, market.local[name], joint_days(market.local)
            )
            terms = schedule.terms(
                name, AccumulatorDirection(item.side), leg.spot, 100.0
            )
            end = schedule.fixings[-1]
            model = marginal_model(market, {date: {name: entry}}, cov, date, name, end)
            elapsed = (date - leg.issue).days / 365
            if (
                model.curve_times[-1] < terms.fixing_times[-1] - elapsed
                or fits[date][name]["status"] != "ok"
            ):
                model = marginal_model(
                    market,
                    {date: {name: entry}},
                    cov,
                    date,
                    name,
                    end + pd.Timedelta(days=1),
                )
            observed = schedule.fixings[schedule.fixings <= date]
            for basis, strike, expected in (
                ("gross", leg.gross_strike, item.unit_pv),
                ("fee", leg.fee_strike, item.fee_fixed + item.future),
            ):
                state, _ = AccumulatorState.at_issue(
                    terms, str(leg.issue.date())
                ).advance(
                    terms,
                    asof=str(date.date()),
                    elapsed=elapsed,
                    closes=native[name + "_PX_LAST"].reindex(observed).to_numpy(),
                    strike_ratio=strike,
                )
                df = np.exp(
                    -market.panel.at[date, "rate"]
                    * (terms.payment_times[state.outstanding_payments(terms)] - elapsed)
                )
                val = value_accumulator(
                    terms,
                    state,
                    model,
                    strike_ratio=strike,
                    discount_factors=df,
                    discount_currency="USD",
                    config=AccumulatorPdeConfig(max_refinements=4),
                )
                assert val.status == "ok"
                error = abs(val.value - expected) * 100
                assert error <= 0.25 if basis == "gross" else error < 1e-7, (
                    case,
                    date,
                    name,
                    basis,
                    error,
                )
                rows.append(
                    {
                        "scenario": case,
                        "date": date,
                        "trade": item.trade_id,
                        "basis": basis,
                        "expected": expected,
                        "independent": val.value,
                        "recovered": item.unit_reconstructed,
                        "difference_bp": error,
                    }
                )
    pd.DataFrame(rows).to_csv(out / "midlife_checks.csv", index=False)
    print("Native-state post-close price checks:", len(rows), flush=True)


def book_checks(rep, out, partial):
    bil = pd.read_csv(
        rep
        / "validation_candidates/20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",
        index_col="date",
        parse_dates=True,
    ).BIL_TR
    receipts = []
    for case, source in price.roots(rep).items():
        dest = out / case
        x = pd.read_parquet(
            dest / ("endpoints.parquet" if partial else "daily.parquet")
        )
        rolls = pd.read_parquet(dest / "rolls.parquet")
        bq = pd.read_parquet(dest / "brc_issues.parquet").query("issued")
        bp = pd.read_parquet(source / "brc_payments.parquet")
        bp = bp.merge(
            bq[["day", "label", "fee_coupon"]].rename(columns={"day": "issue"}),
            on=["issue", "label"],
            validate="m:1",
        )
        bp["payout"] = bp.fee_coupon + bp.observed_redemption
        av = pd.read_parquet(dest / "accrual_payments.parquet")
        all_days = pd.DatetimeIndex(
            sorted(
                pd.read_csv(
                    source / "daily_indices.csv", usecols=["date"], parse_dates=["date"]
                ).date.unique()
            )
        )
        zero = np.ones(len(all_days))
        scale = (bil.reindex(all_days) / bil.at[all_days[0]]).to_numpy()
        assert np.isfinite(scale).all()
        if not partial:
            previous = pd.read_parquet(dest / "endpoints.parquet")
            keys = ["date", "series", "basis", "composition"]
            match = previous.merge(
                x, on=keys, validate="1:1", suffixes=("_endpoint", "_daily")
            )
            np.testing.assert_allclose(
                match.nav_endpoint, match.nav_daily, atol=2e-10, rtol=0
            )
        worst = 0.0
        for (series, comp, basis), g in x.groupby(["series", "composition", "basis"]):
            sel = rolls[
                (rolls.series == series)
                & (rolls.composition == comp)
                & (rolls.basis == basis)
            ].copy()
            is_brc = series in ("low_60", "medium_70", "high_80", "maturity_70")
            sel["slot"] = sel.date.dt.month
            receive = (
                bp[bp.label == series].rename(
                    columns={"issue": "contract", "day": "date"}
                )
                if is_brc
                else av.assign(payout=av.fee_cash / 100).rename(
                    columns={"trade_id": "contract", "payment_date": "date"}
                )
            )
            receive = receive.merge(
                sel[["contract", "slot", "issued_size"]], on="contract", validate="m:1"
            )
            receive["dollars"] = receive.issued_size * receive.payout
            payments = receive.pivot_table(
                index="date", columns="slot", values="dollars", aggfunc="sum"
            )
            payments.index = pd.to_datetime(payments.index)
            scheduled = sel.pivot_table(
                index="date", columns="slot", values="issued_size", aggfunc="sum"
            )
            reindex = lambda a, dates=all_days: (
                a.reindex(index=dates, columns=range(1, 13), fill_value=0)
                .fillna(0)
                .to_numpy()
            )
            pays, spent = (
                reindex(payments),
                reindex(scheduled) if is_brc else np.zeros((len(all_days), 12)),
            )
            factors = scale if basis == "cash_backed" else zero
            # All three cash sub-accounts can compound together only while non-negative.
            assert g.opening_deficit.abs().max() < 1e-10
            per_slot = (
                100 / 12 + np.cumsum((pays - spent) / factors[:, None], axis=0)
            ) * factors[:, None]
            holding = per_slot.sum(axis=1)[all_days.get_indexer(g.date)]
            worst = max(worst, float(np.max(abs(holding - g.cash))))
            np.testing.assert_allclose(holding, g.cash, rtol=0, atol=2e-9)
            capital = (per_slot + spent)[
                all_days.get_indexer(sel.date), sel.slot.to_numpy() - 1
            ]
            np.testing.assert_allclose(
                capital, sel.opening_slot_capital, rtol=0, atol=2e-9
            )
            np.testing.assert_allclose(
                holding + g.position_value, g.nav, rtol=0, atol=2e-9
            )
            if not partial:
                nav = g.set_index("date").nav
                np.testing.assert_allclose(
                    nav.pct_change().iloc[1:], g.daily_return.iloc[1:], atol=1e-13
                )
                expected = g.nav_reconstructed | g.nav_reconstructed.shift(
                    fill_value=False
                )
                assert np.array_equal(
                    expected.iloc[1:], g.return_uses_recovery.iloc[1:]
                )
                assert g.return_uses_recovery.isna().sum() == 1
        receipts.append(
            {
                "scenario": case,
                "histories": x.groupby(["series", "basis", "composition"]).ngroups,
                "rows": len(x),
                "max_independent_cash_error": worst,
                "missing_navs": int(x.nav.isna().sum()),
            }
        )
    (out / ("endpoint_checks.json" if partial else "replay_checks.json")).write_text(
        json.dumps(receipts, indent=2)
    )
    print(
        "Reconciled independent cash and roll capital for",
        sum(r["histories"] for r in receipts),
        "books",
        flush=True,
    )


def manifest(work, out):
    with sqlite3.connect(
        (work / "fee.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        quotes, residual, quote_bp, strike_bp = db.execute(
            "select count(*),max(abs(residual)),max(change_bp),max(strike_change_bp) from quotes"
        ).fetchone()
        marks, deep, mark_bp = db.execute(
            "select count(*),sum(deep),max(change_bp) from marks"
        ).fetchone()
    assert quotes == len(pd.read_parquet(work / "quote_jobs.parquet"))
    assert marks == len(pd.read_parquet(work / "mark_jobs.parquet"))
    cfg = price.engine.AccumulatorPdeConfig()
    assert max(quote_bp, mark_bp) <= cfg.pv_tolerance_bp
    assert strike_bp <= cfg.strike_tolerance_bp and residual < 1e-8
    books = json.loads((out / "replay_checks.json").read_text())
    assert all(
        c["histories"] == 32 and c["rows"] == 3749 * 32 and c["missing_navs"] == 0
        for c in books
    )
    code = Path(__file__).resolve().parent
    receipt = {
        "embedded_issue_margin": price.FEE,
        "wheel": json.loads((work / "wheel.json").read_text()),
        "certified_quotes": quotes,
        "max_quote_residual_usd_per_100_base": residual,
        "max_quote_pv_refinement_bp": quote_bp,
        "max_quote_strike_refinement_bp": strike_bp,
        "certified_live_marks": marks,
        "additional_mark_refinements": deep,
        "max_mark_pv_refinement_bp": mark_bp,
        "histories": sum(c["histories"] for c in books),
        "portfolio_closes": sum(c["rows"] for c in books),
        "output_sha256": {
            p.relative_to(out).as_posix(): price.file_hash(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
            and p != out / "manifest.json"
            and "code" not in p.relative_to(out).parts
        },
        "code_sha256": {
            name: price.file_hash(code / name)
            for name in (
                "price_fee.py",
                "replay_fee.py",
                "audit_fee.py",
                "report_fee.py",
                "reproduce.ps1",
            )
        },
    }
    (out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["sources", "mc", "midlife", "endpoints", "daily", "manifest"]
    )
    parser.add_argument("rep", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.step == "manifest":
        manifest(args.work, args.out)
    elif args.step == "sources":
        receipts(args.rep, args.out)
    elif args.step == "mc":
        mc_checks(args.rep, args.work, args.out)
    elif args.step == "midlife":
        midlife_checks(args.rep, args.work, args.out)
    else:
        book_checks(args.rep, args.out, args.step == "endpoints")
