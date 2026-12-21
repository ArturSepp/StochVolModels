"""Requote and revalue accruals with an embedded margin on scheduled base notional."""

import argparse
import hashlib
import json
import pickle
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from stochvolmodels.pricers import accumulator as engine
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState

FEE = 0.02
CASES = ("baseline", "substitution_90d", "estimated_6m")
WINDOW_DATES = {
    "2010-10-29",
    "2020-01-31",
    "2020-03-31",
    "2024-01-31",
    "2025-01-31",
    "2024-08-30",
    "2026-09-10",
    "2026-11-20",
    "2026-11-24",
}


def roots(rep):
    vc = rep / "validation_candidates"
    old = vc / "20261127/stage4/paired_history"
    return {
        **{c: old / c for c in CASES[:2]},
        CASES[-1]: vc / "20261128/estimated_6m_replay" / CASES[-1],
    }


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(rep, work):
    from accumulator_events import make_schedule
    from accumulator_inputs import verify_wheel
    from svm_brc_inputs import STRIKES, TENORS, joint_days, load_market

    wheel = rep / "wheels/stochvolmodels-2.21.0.dev6+stage6.1-py3-none-any.whl"
    receipt = verify_wheel(wheel, installed=True)
    sources = roots(rep)
    cov = pd.read_csv(
        rep / "accumulator_stage4/input_coverage.csv", parse_dates=["date"]
    ).set_index(["date", "name"])
    snapshots, ids, mapping, terms, tasks = [], {}, {}, {}, {}
    for case, source in sources.items():
        base = case == "baseline"
        cache = rep / ".market_cache" if base else source / "market_cache"
        market = load_market(cache)
        manifest = json.loads(
            (
                rep / "svm_results/run_manifest.json"
                if base
                else source / "fit_manifest.json"
            ).read_text()
        )
        spec = (
            manifest if base else json.loads((source.parent / "spec.json").read_text())
        )
        assert (
            market.cache_hash
            == spec["market_sha256" if base else "candidate_market_sha256"]
        )
        archive = (
            rep / ".svm_work/replay.sqlite3"
            if base
            else source / "checkpoints/replay.sqlite3"
        )
        with sqlite3.connect(archive.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            fits = {
                pd.Timestamp(d): json.loads(v)
                for d, v in db.execute(
                    "select day,data from fits where key=?", (manifest["fit_key"],)
                )
            }
        joint = joint_days(market.local)
        q = (
            pd.read_parquet(source / "accrual_issues.parquet")
            .query("issued")
            .set_index("trade_id")
        )
        market_ids = {}
        for name in ("SPX", "SX5E", "NKY"):
            checks = cov.xs(name, level="name")
            columns = [
                name,
                *[f"{name}_{n}_F" for n in TENORS],
                "rate",
                *[f"{name}_180_{k}" for k in STRIKES],
            ]
            for date, row in zip(
                checks.index,
                market.panel.loc[checks.index, columns].to_numpy(),
                strict=True,
            ):
                if date not in fits:
                    continue
                fit = fits[date][name]
                fx = checks.at[date, "fx_vol"], checks.at[date, "equity_fx"]
                good = fit["status"] == "ok"
                surface = (
                    (tuple(fit["x"]), tuple(fit["vol"]))
                    if good
                    else ((), tuple(row[7:]))
                )
                snap = (
                    date.date().isoformat(),
                    name,
                    tuple(row[:6]),
                    *fx,
                    row[6],
                    good,
                    *surface,
                )
                i = ids.get(snap)
                if i is None:
                    i = len(snapshots)
                    snapshots.append(snap)
                    ids[snap] = i
                market_ids[(date, name)] = i
        for tid, t in q.iterrows():
            schedule = make_schedule(
                t.issue, t.maturity, market.local[t["name"]], joint
            )
            if tid not in terms:
                terms[tid] = (
                    schedule.terms(
                        t["name"], AccumulatorDirection(t.side), t.spot, 100.0
                    ),
                    t.issue,
                    t.maturity,
                )
            key = (tid, market_ids[t.issue, t["name"]])
            if key in tasks:
                assert abs(tasks[key] - t.strike_ratio) < 1e-10
            tasks[key] = t.strike_ratio
        mapping[case] = market_ids
        print(case, len(q), "eligible contracts", flush=True)
    with (work / "market.pkl").open("wb") as out:
        pickle.dump((snapshots, terms), out)
    with (work / "mapping.pkl").open("wb") as out:
        pickle.dump(mapping, out)
    pd.DataFrame(
        [(t, i, s) for (t, i), s in tasks.items()],
        columns=["trade_id", "market_id", "gross_strike"],
    ).to_parquet(work / "quote_jobs.parquet", index=False)
    (work / "wheel.json").write_text(json.dumps(receipt, indent=2))


def init_worker(work):
    global SNAPSHOTS, TERMS
    with (work / "market.pkl").open("rb") as src:
        SNAPSHOTS, TERMS = pickle.load(src)


@lru_cache(maxsize=512)
def fitted(i):
    from accumulator_inputs import surface
    from audit_stress_marks import repaired_fit
    from svm_brc_inputs import STRIKES

    day, name, levels, _, _, _, good, x, v = SNAPSHOTS[i]
    if good:
        return surface({"x": x, "vol": v})
    row = pd.Series(
        dict(zip([f"{name}_180_{k}" for k in STRIKES], v)), name=pd.Timestamp(day)
    )
    row[name], row[f"{name}_180_F"] = levels[0], levels[4]
    fit, _ = repaired_fit(row, name, "three_anchors")
    return surface(fit)


def model_for(i, horizon):
    from accumulator_inputs import CURRENCIES
    from stochvolmodels.models.basket import CorrelatedLocalVolModel
    from svm_brc_inputs import TENORS

    day, name, levels, fx, corr, _, _, _, _ = SNAPSHOTS[i]
    days = np.array([0, *TENORS], dtype=float)
    levels = np.array(levels)
    if horizon > days[-1]:
        slope = np.log(levels[-1] / levels[-2]) / (days[-1] - days[-2])
        levels = np.r_[levels, levels[-1] * np.exp(slope * (horizon - days[-1]))]
        days = np.r_[days, horizon]
    return CorrelatedLocalVolModel(
        asof=day,
        asset_ids=(name,),
        currencies=(CURRENCIES[name],),
        settlement_currency="USD",
        surfaces=(fitted(i),),
        curve_times=days / 365.0,
        forward_levels=levels[:, None],
        correlation=[[1.0]],
        fx_vols=[fx],
        equity_fx_correlations=[corr],
    )


def quote_job(job):
    tid, i, gross = job
    t, issue, maturity = TERMS[tid]
    day = SNAPSHOTS[i][0]
    model = model_for(i, (maturity - issue).days)
    state = AccumulatorState.at_issue(t, day)
    discounts = np.exp(-SNAPSHOTS[i][5] * t.payment_times)
    cfg = engine.AccumulatorPdeConfig()
    nodes, width, steps = cfg.nodes, cfg.half_width, cfg.substeps
    previous, old_strike = None, None
    for level in range(5):
        pv, bounds, _, negative, boundary, mass = engine._surviving_law(
            t, state, model, discounts, nodes, width, steps, prepare=True
        )
        target = -FEE * t.notional
        k = brentq(
            lambda k, value=pv, goal=target: value(k) - goal,
            *(np.array(bounds) / t.original_spot),
            xtol=1e-13,
        )
        residual = pv(k) - target
        if previous:
            change = abs(pv(k) - previous(k)) * 1e4 / t.notional
            delta = abs(k - old_strike) * 1e4
            if (
                negative <= cfg.mass_tolerance
                and mass <= cfg.mass_tolerance
                and boundary <= cfg.boundary_tolerance
                and change <= cfg.pv_tolerance_bp
                and delta <= cfg.strike_tolerance_bp
                and abs(residual) < 1e-8
            ):
                assert (k - gross) * (
                    1 if t.direction.value == "accumulator" else -1
                ) > 0
                return tid, i, k, residual, change, delta, nodes, float(pv(gross))
        previous, old_strike = pv, k
        growth = 1.0
        if boundary > cfg.boundary_tolerance:
            sigma = float(model.surfaces[0].values.max())
            h = t.fixing_times[-1]
            growth = float(
                np.clip(
                    (
                        7 * sigma * np.sqrt(h)
                        + h
                        * sigma
                        * (
                            0.5 * sigma
                            + abs(model.fx_vols[0] * model.equity_fx_correlations[0])
                        )
                    )
                    / width,
                    1.5,
                    3.5,
                )
            )
        nodes = 2 * int(np.ceil((nodes - 1) / 2 * np.sqrt(2) * growth)) + 1
        width *= growth
        steps *= 2
    raise ValueError(f"Fee quote failed: {job}")


def mark_job(job):
    tid, i, k = job
    t, issue, maturity = TERMS[tid]
    day = SNAPSHOTS[i][0]
    date = pd.Timestamp(day)
    elapsed = (date - issue).days / 365
    horizon = (maturity - date).days
    if max(360, horizon) / 365 < t.fixing_times[-1] - elapsed or not SNAPSHOTS[i][6]:
        horizon += 1
    model = model_for(i, horizon)
    state = AccumulatorState(
        asof=day, elapsed=elapsed, fixed_unpaid=np.zeros(len(t.payment_times))
    )
    idx = state.outstanding_payments(t)
    df = np.exp(-SNAPSHOTS[i][5] * (t.payment_times[idx] - elapsed))
    kw = {"strike_ratio": k, "discount_factors": df, "discount_currency": "USD"}
    v = engine.value_accumulator(t, state, model, **kw)
    extra = v.status != "ok"
    if extra:
        v = engine.value_accumulator(
            t, state, model, config=engine.AccumulatorPdeConfig(max_refinements=4), **kw
        )
    if v.status != "ok":
        raise ValueError(f"Uncertified fee mark: {job} {v.diagnostics}")
    return tid, i, k, v.future_fixings_pv, v.diagnostics.pv_change_bp, extra


def run_jobs(work, step, workers):
    db = sqlite3.connect(work / "fee.sqlite")
    db.execute("pragma journal_mode=wal")
    db.execute("pragma synchronous=normal")
    db.execute(
        "create table if not exists identity (id integer primary key check(id=1), signature text not null)"
    )
    signature = json.dumps(
        {
            "fee": FEE,
            "algorithm": "locked-strike-v1",
            "wheel": json.loads((work / "wheel.json").read_text()),
            "terms_and_surfaces": file_hash(work / "market.pkl"),
            "quotes": file_hash(work / "quote_jobs.parquet"),
        },
        sort_keys=True,
    )
    existing = db.execute("select signature from identity where id=1").fetchone()
    if existing and existing[0] != signature:
        raise ValueError("Fee checkpoint inputs differ. Use a new work directory.")
    db.execute("insert or ignore into identity values(1,?)", (signature,))
    db.commit()
    db.execute(
        "create table if not exists quotes (trade_id text,market_id integer,strike real,residual real,change_bp real,strike_change_bp real,nodes integer,gross_pv real,primary key(trade_id,market_id))"
    )
    db.execute(
        "create table if not exists marks (trade_id text,market_id integer,strike real,future real,change_bp real,deep integer,primary key(trade_id,market_id,strike))"
    )
    quote = step == "quotes"
    jobs = pd.read_parquet(
        work / ("quote_jobs.parquet" if quote else "mark_jobs.parquet")
    )
    if step == "endpoints":
        jobs = jobs[jobs.priority]
    keys = ["trade_id", "market_id"] if quote else ["trade_id", "market_id", "strike"]
    table = "quotes" if quote else "marks"
    done = pd.read_sql_query("select " + ",".join(keys) + " from " + table, db)
    jobs = jobs.merge(done, how="left", on=keys, indicator=True).query(
        "_merge=='left_only'"
    )
    jobs = list(
        jobs[keys + (["gross_strike"] if quote else [])].itertuples(
            index=False, name=None
        )
    )
    print(step, len(jobs), "pending", flush=True)
    if not jobs:
        return
    from concurrent.futures import FIRST_COMPLETED, wait
    from itertools import islice

    with ProcessPoolExecutor(
        max_workers=workers, initializer=init_worker, initargs=(work,)
    ) as executor:
        it = iter(jobs)
        process = quote_job if quote else mark_job
        pending = {executor.submit(process, j) for j in islice(it, workers * 3)}
        n = 0
        while pending:
            complete, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in complete:
                row = f.result()
                db.execute(
                    "insert into "
                    + table
                    + " values("
                    + ",".join("?" for _ in row)
                    + ")",
                    row,
                )
                n += 1
            if n // 50 != (n - len(complete)) // 50:
                db.commit()
            pending.update(
                executor.submit(process, j) for j in islice(it, len(complete))
            )
            if n // 100 != (n - len(complete)) // 100:
                print(step, n, "/", len(jobs), flush=True)
    db.commit()
    db.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["prepare", "quotes", "endpoints", "marks"])
    cli.add_argument("rep", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--workers", type=int, default=8)
    a = cli.parse_args()
    a.work.mkdir(exist_ok=True, parents=True)
    if a.step == "prepare":
        prepare(a.rep.resolve(), a.work)
    else:
        run_jobs(a.work, a.step, a.workers)
