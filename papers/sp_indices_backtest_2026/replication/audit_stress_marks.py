"""Recover stress marks on the original holdings using the paper's pinned SVM runtime."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd

from accumulator_history_inputs import load_inputs
from accumulator_inputs import marginal_model
from run_accumulator_indices import WHEEL
from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pricers.accumulator import AccumulatorPdeConfig, value_accumulator
from stochvolmodels.pricers.barrier_reverse_convertible import (
    BrcConfig,
    BrcRequest,
    value_brc_batch,
)
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState
from stochvolmodels.products.barrier_reverse_convertible import (
    BrcState,
    BrcTerms,
    Monitoring,
    TouchState,
)
from svm_brc_fits import fit_one, surfaces
from svm_brc_inputs import NAMES, STRIKES, TIERS, forward_curve
from svm_brc_ledger import Holding, reporting_mark
from svm_brc_risk import cached_risk

HERE = Path(__file__).resolve().parent
WINDOWS = {"selloff": ("2020-01-31", "2020-03-31"), "rally": ("2024-01-31", "2025-01-31")}


def repaired_fit(row, name, policy):
    iv = np.array([row[f"{name}_180_{k}"] for k in STRIKES]) / 100
    if not np.isfinite(iv).all() or np.min(iv) <= 0:
        raise ValueError(f"Missing IV on {row.name} for {name}")
    anchors = np.interp(STRIKES, (80, 100, 120), iv[[0, 2, 4]])
    candidates = [
        ("three_anchors", anchors),
        ("flat_atm", np.full(5, iv[2])),
        ("two_wings", np.interp(STRIKES, (80, 120), iv[[0, 4]])),
        ("flat_wing_mean", np.full(5, np.mean(iv[[0, 4]]))),
    ]
    for method, target in candidates:
        if policy == "flat_atm" and method != policy:
            continue
        try:
            fit = fit_one(row[name], row[f"{name}_180_F"], target)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        if fit["status"] == "ok":
            return fit, dict(
                name=name,
                method=method,
                max_adjustment_iv_bp=max(abs(target - iv)) * 1e4,
                refined_error_iv_bp=fit["fine_iv_bp"],
            )
    raise ValueError(f"No certified fallback for {name} on {row.name}")


def brc_values(date, row, fits, risk, snapshot, holdings, original, cash):
    day = date.date().isoformat()
    active = {(v.issue, v.label): v for v in holdings.itertuples()}
    live = [r for r in snapshot if r["fixing"] > day]
    needs = {
        (r["issue"], r["label"])
        for r in live
        if (r["issue"], r["label"]) in active and r["status"] != "ok"
    }
    replacements = {}
    detail = []
    if needs:
        horizon = max((pd.Timestamp(r["fixing"]) - date).days for r in live)
        times, levels = forward_curve(row, horizon)
        corr, fx, eqfx = risk
        model = CorrelatedLocalVolModel(
            asof=day,
            asset_ids=NAMES,
            currencies=("USD", "EUR", "JPY"),
            settlement_currency="USD",
            surfaces=surfaces(fits),
            curve_times=times,
            forward_levels=levels,
            correlation=corr,
            fx_vols=fx,
            equity_fx_correlations=eqfx,
        )
        # Include a maturity-only request for every candidate expiry to reproduce the archived
        # shared-path clock, even for a skipped issue. Only funded positions contribute to NAV.
        selected = [
            r for r in live if (r["issue"], r["label"]) in needs or r["label"] == "maturity_70"
        ]
        requests = []
        for r in selected:
            fixing = original[r["issue"]]
            barrier, continuous = TIERS[r["label"]]
            terms = BrcTerms(
                asset_ids=NAMES,
                fixings=fixing,
                barriers=barrier * fixing,
                fixing_time=(pd.Timestamp(r["fixing"]) - date).days / 365,
                payment_time=(pd.Timestamp(r["payment"]) - date).days / 365,
                currency="USD",
                face=1.0,
                monitoring=Monitoring.SYNCHRONIZED if continuous else Monitoring.MATURITY,
            )
            requests.append(
                BrcRequest(
                    terms=terms,
                    state=BrcState(asof=day, touch=TouchState(r["touch"])),
                    coupon=0.0,
                    discount_factor=r["df"],
                    discount_currency="USD",
                )
            )
        config = BrcConfig(
            mc=LSVMonteCarloConfig(paths=4096, seed=481, steps_per_year=252),
            groups_per_block=2048,
            max_refinement=3,
        )
        values = list(value_brc_batch(requests, model, config=config))
        failed = [
            i
            for i, (r, v) in enumerate(zip(selected, values, strict=True))
            if (r["issue"], r["label"]) in needs and v.status != "ok"
        ]
        if failed:
            # A smaller path block bounds memory for deep intraday refinement.
            # Include the maturity-only anchors to preserve the original time grid.
            retry = [
                i for i, r in enumerate(selected) if i in failed or r["label"] == "maturity_70"
            ]
            fine = replace(config, initial_refinement=4, max_refinement=6, groups_per_block=128)
            for i, v in zip(
                retry,
                value_brc_batch([requests[j] for j in retry], model, config=fine),
                strict=True,
            ):
                if i in failed:
                    values[i] = v
        for i, (r, v) in enumerate(zip(selected, values, strict=True)):
            key = (r["issue"], r["label"])
            if key in needs:
                if v.status != "ok":
                    raise ValueError(f"Uncertified {key} on {day}: {v.width_upper_bp}")
                replacements[key] = v.redemption_pv
                detail.append(
                    dict(
                        product=r["label"],
                        issue=r["issue"],
                        status=r["status"],
                        level=v.refinement,
                        groups_per_block=128 if i in failed else 2048,
                        width_bp=v.width_upper_bp,
                        mark=v.redemption_pv,
                    )
                )
    nav = cash.copy()
    for r in snapshot:
        key = (r["issue"], r["label"])
        if key not in active:
            continue
        q = active.pop(key)
        h = Holding(q.issue, q.fixing, q.payment, q.units, q.coupon, q.initial_redemption)
        red = replacements[key] if key in needs else r["redemption"]
        if key not in needs and r["status"] != "ok":
            raise ValueError(f"Unexpected held status {r['status']}")
        nav[q.label] += h.units * reporting_mark(h, day, red, r["df"])["value"]
    if active:
        raise ValueError("Funded BRC missing from checkpoint")
    return nav, detail


def solve(job):
    (
        date,
        row,
        fits,
        coverage,
        risk,
        snapshot,
        holdings,
        original,
        cash,
        marks,
        weights,
        acash,
        tasks,
        baseline,
        policy,
    ) = job
    adjustments = []
    for name in NAMES:
        if fits[name]["status"] != "ok":
            prior = fits[name]["status"]
            fits[name], log = repaired_fit(row, name, policy)
            adjustments.append(dict(original_status=prior, **log))
            checks = coverage.loc[
                (date, name), ["spot_ok", "forwards_ok", "smile_ok", "discount_ok", "quanto_ok"]
            ]
            if not checks.all():
                raise ValueError(f"Missing non-smile input for {name} on {date}")
            coverage.at[(date, name), "inputs_ok"] = True
    nav, detail = brc_values(date, row, fits, risk, snapshot, holdings, original, cash)
    for tid, (terms, state, strike, maturity) in tasks.items():
        market = SimpleNamespace(panel=row.to_frame().T)
        # Extend the same terminal log-forward slope by a day to cover ACT/365 roundoff.
        model = marginal_model(
            market, {date: fits}, coverage, date, terms.asset_id, maturity + pd.Timedelta(days=1)
        )
        ids = state.outstanding_payments(terms)
        dfs = np.exp(-row.rate * (terms.payment_times[ids] - state.elapsed))
        v = value_accumulator(
            terms, state, model, strike_ratio=strike, discount_factors=dfs, discount_currency="USD"
        )
        if v.status == "uncertified":
            v = value_accumulator(
                terms,
                state,
                model,
                strike_ratio=strike,
                discount_factors=dfs,
                discount_currency="USD",
                config=AccumulatorPdeConfig(max_refinements=4),
            )
        if v.status != "ok":
            raise ValueError(f"Uncertified {tid} on {date}: {v.status}")
        if np.isfinite(marks.at[tid, "fixed_unpaid_pv"]):
            np.testing.assert_allclose(
                v.fixed_unpaid_pv, marks.at[tid, "fixed_unpaid_pv"], atol=1e-11
            )
        detail.append(
            dict(
                product=tid.split("_")[-1],
                issue=tid,
                status=marks.at[tid, "status"],
                mark=v.value,
                pv_change_bp=v.diagnostics.pv_change_bp,
                pde_nodes=v.diagnostics.nodes,
            )
        )
        marks.at[tid, "value"] = v.value
    for (side, tier), amount in acash.items():
        group = weights[(weights.side == side) & (weights.tier == tier)]
        values = marks.loc[group.trade_id, "value"].to_numpy()
        nav[f"{side}_{tier}"] = amount + np.dot(group.issued_notional.to_numpy() / 100, values)
    np.testing.assert_allclose(
        [nav[k] for k, v in baseline.items() if np.isfinite(v)],
        [v for v in baseline.values() if np.isfinite(v)],
        rtol=1e-11,
        atol=1e-10,
    )
    if not np.isfinite(list(nav.values())).all() or len(nav) != 10:
        raise ValueError(f"Incomplete recovery for {date}")
    return str(date.date()), nav, baseline, detail, adjustments


def jobs(cache, scope, policy, requested_dates=None):
    source = HERE / "svm_results/run_manifest.json"
    spec = json.loads(source.read_text())
    h = load_inputs(cache, source, WHEEL)
    risk = cached_risk(h.market, HERE / ".svm_work")
    dates = (
        pd.DatetimeIndex(requested_dates).sort_values()
        if requested_dates is not None
        else sorted(
            {
                d
                for start, end in WINDOWS.values()
                for d in h.dates
                if (
                    start <= str(d.date()) <= end
                    if scope == "daily"
                    else str(d.date()) in (start, end)
                )
            }
        )
    )

    def csv(folder, name, **kwargs):
        return pd.read_csv(HERE / folder / (name + ".csv"), **kwargs)

    b = csv("svm_results", "daily_attribution").set_index("day")
    issued = csv("svm_results", "issuance_coupons").query("issued").rename(columns={"day": "issue"})
    a = csv("accumulator_results", "daily").query("composition=='individual'").set_index("date")
    q = csv("accumulator_results", "issues").query("issued").set_index("trade_id")
    allocations = csv("accumulator_results", "allocations").query(
        "composition=='individual' and issued_notional>0"
    )
    allmarks = csv("accumulator_results", "marks", low_memory=False).set_index("date")
    with sqlite3.connect((HERE / ".svm_work/replay.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        for date in dates:
            day = str(date.date())
            baseline = b.loc[day].set_index("label").nav.to_dict()
            ad = a.loc[day].set_index(["side", "tier"])
            baseline.update({f"{s}_{t}": v for (s, t), v in ad.nav.items()})
            # For certified dates book reconstruction is cheap, and checks the portfolio mapping.
            snapshot = json.loads(
                db.execute(
                    "SELECT data FROM marks WHERE key=? AND day=?", (spec["price_key"], day)
                ).fetchone()[0]
            )["rows"]
            holdings = issued[(issued.issue <= day) & (day < issued.payment)]
            original = {
                r["issue"]: h.market.raw.loc[r["issue"], list(NAMES)].to_numpy(float)
                for r in snapshot
            }
            weights = allocations[(allocations.date <= day) & (day < allocations.maturity)]
            marks = allmarks.loc[day].set_index("trade_id").copy()
            tasks = {}
            for tid in weights.trade_id.unique():
                if np.isfinite(marks.at[tid, "value"]):
                    continue
                leg = q.loc[tid]
                issue = pd.Timestamp(leg.issue)
                schedule = h.schedule(issue, leg["name"])
                terms = schedule.terms(
                    leg["name"], AccumulatorDirection(leg.side), leg.spot, leg.notional
                )
                native = schedule.fixings[schedule.fixings <= date]
                closes = h.closes[leg["name"] + "_PX_LAST"].reindex(native)
                state, _ = AccumulatorState.at_issue(terms, leg.issue).advance(
                    terms,
                    asof=day,
                    elapsed=(date - issue).days / 365,
                    closes=closes.to_numpy(),
                    strike_ratio=leg.strike_ratio,
                )
                if state.stopped or not state.history_complete:
                    raise ValueError(f"Unexpected historical state for {tid} on {day}")
                tasks[tid] = (terms, state, leg.strike_ratio, schedule.fixings[-1])
            yield (
                date,
                h.market.panel.loc[date].copy(),
                dict(h.fits[date]),
                h.coverage.loc[[date]].copy(),
                risk[max(d for d in risk if d <= date)],
                snapshot,
                holdings,
                original,
                b.loc[day].set_index("label").cash.to_dict(),
                marks,
                weights,
                ad.cash.to_dict(),
                tasks,
                baseline,
                policy,
            )


def run(cache, output, scope, policy, workers):
    output.mkdir(parents=True, exist_ok=True)
    levels, details, adjustments = [], [], []
    identity = sha256(
        Path(__file__).read_bytes()
        + (HERE / "svm_results/run_manifest.json").read_bytes()
        + (HERE / "accumulator_results/run_manifest.json").read_bytes()
    ).hexdigest()
    checkpoint = output / ".checkpoints" / identity / policy
    checkpoint.mkdir(parents=True, exist_ok=True)
    records = {}
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for job in jobs(cache, scope, policy):
            day = str(job[0].date())
            dest = checkpoint / (day + ".json")
            if dest.exists():
                records[day] = json.loads(dest.read_text())
            else:
                pending[pool.submit(solve, job)] = day
        for future in as_completed(pending):
            day = pending[future]
            try:
                result = future.result()
            except Exception as e:
                errors.append((day, str(e)))
                print(f"{day}: {e}", flush=True)
                continue
            dest = checkpoint / (day + ".json")
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result))
            tmp.replace(dest)
            records[day] = result
            print(f"{day}: {len(result[3])} recovered positions", flush=True)
    if errors:
        raise ValueError(f"Unresolved dates: {errors}")
    for day, nav, baseline, legs, fits in (records[d] for d in sorted(records)):
        levels += [
            dict(date=day, series=k, nav=v, published_nav=baseline[k]) for k, v in nav.items()
        ]
        details += [dict(date=day, **v) for v in legs]
        adjustments += [dict(date=day, **v) for v in fits]
    frame = pd.DataFrame(levels)
    summary = []
    for window, (start, end) in WINDOWS.items():
        group = frame[frame.date.between(start, end)]
        for series, g in group.groupby("series"):
            x = g.set_index("date").nav.sort_index()
            ret = x.at[end] / x.at[start] - 1
            if scope == "daily":
                np.testing.assert_allclose(
                    (1 + x.pct_change(fill_method=None).dropna()).prod() - 1, ret, atol=1e-12
                )
            summary.append(
                dict(
                    window=window,
                    series=series,
                    start_nav=x.at[start],
                    end_nav=x.at[end],
                    endpoint_return=ret,
                    sessions=len(x),
                    published_marks=g.published_nav.count(),
                    drawdown=(x / x.cummax() - 1).min() if scope == "daily" else np.nan,
                )
            )
    for name, table in [
        ("levels", frame),
        ("returns", pd.DataFrame(summary)),
        ("marks", pd.DataFrame(details)),
        ("fits", pd.DataFrame(adjustments)),
    ]:
        table.to_csv(output / f"{scope}_{policy}_{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "diagnostics/stress_marks")
    parser.add_argument("--scope", choices=("endpoints", "daily"), default="endpoints")
    parser.add_argument("--policy", choices=("three_anchors", "flat_atm"), default="three_anchors")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--window", choices=tuple(WINDOWS))
    args = parser.parse_args()
    if args.window:
        WINDOWS = {args.window: WINDOWS[args.window]}
    run(args.cache, args.output, args.scope, args.policy, args.workers)
