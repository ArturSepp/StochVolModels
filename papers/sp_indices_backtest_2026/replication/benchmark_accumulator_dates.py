"""Time all live contracts on three joint reporting closes after the issue-quote checkpoint."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import pandas as pd

from accumulator_events import replay, trade_id
from accumulator_history_inputs import load_inputs
from accumulator_history_pricing import key_for, price
from accumulator_inputs import marginal_model
from benchmark_accumulator_history import peak_rss_mib
from run_accumulator_indices import WHEEL
from svm_brc_inputs import NAMES
from stochvolmodels.products.accumulator import AccumulatorDirection, AccumulatorState

import json


def timed(task):
    result, cpu = price(task)
    return result, cpu, peak_rss_mib()


def run(args):
    h = load_inputs(args.cache, args.fit_source_manifest, WHEEL)
    rows = []
    details = []
    new_quotes = []
    with (
        sqlite3.connect(
            (args.work / "valuations.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        ) as db,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for regime, day in [
            ("calm", "2010-12-01"),
            ("stress", "2020-02-28"),
            ("poor_coverage", "2024-02-01"),
        ]:
            day = pd.Timestamp(day)
            date_start = perf_counter()
            tasks = []
            trade_ids = []
            held = blocked = rolling = 0
            for issue in h.rolls[(h.rolls <= day) & (h.rolls >= day - pd.Timedelta(days=375))]:
                for name in NAMES:
                    if not h.coverage.at[(issue, name), "inputs_ok"]:
                        continue
                    schedule = h.schedule(issue, name)
                    if schedule.fixings[-1] < day:
                        continue
                    original = marginal_model(
                        h.market, h.fits, h.coverage, issue, name, schedule.fixings[-1]
                    )
                    for side in AccumulatorDirection:
                        terms = schedule.terms(name, side, h.market.panel.at[issue, name], 100.0)
                        at_issue = AccumulatorState.at_issue(terms, str(issue.date()))
                        dfs = np.exp(-h.market.panel.at[issue, "rate"] * terms.payment_times)
                        quote_task = ("quote", terms, at_issue, original, dfs, None)
                        if issue == day:
                            tasks.append(quote_task)
                            trade_ids.append(trade_id(schedule, terms))
                            rolling += 1
                            continue
                        key = key_for(quote_task, h.identity)
                        rec = db.execute(
                            "SELECT result FROM valuations WHERE key=?", (key,)
                        ).fetchone()
                        if rec is None:
                            raise ValueError(f"Missing issue checkpoint for {issue} {name}")
                        quote = json.loads(rec[0])
                        if quote["quote_status"] != "ok":
                            continue
                        k = quote["strike_ratio"]
                        _, state = replay(
                            schedule, terms, k, h.closes[name + "_PX_LAST"].loc[:day], day
                        )
                        held += 1
                        if state.stopped or state.next_fixing(terms) == len(schedule.fixings):
                            continue
                        if (
                            not state.history_complete
                            or not h.coverage.at[(day, name), "inputs_ok"]
                        ):
                            blocked += 1
                            continue
                        model = marginal_model(
                            h.market, h.fits, h.coverage, day, name, schedule.fixings[-1]
                        )
                        if model.curve_times[-1] < terms.fixing_times[-1] - state.elapsed:
                            model = marginal_model(
                                h.market,
                                h.fits,
                                h.coverage,
                                day,
                                name,
                                schedule.fixings[-1] + pd.Timedelta(days=1),
                            )
                        ids = state.outstanding_payments(terms)
                        factors = np.exp(
                            -h.market.panel.at[day, "rate"]
                            * (terms.payment_times[ids] - state.elapsed)
                        )
                        tasks.append(("mark", terms, state, model, factors, k))
                        trade_ids.append(trade_id(schedule, terms))
            t = perf_counter()
            results = list(pool.map(timed, tasks))
            rows.append(
                dict(
                    regime=regime,
                    day=day,
                    issued_contracts_in_tenor=held,
                    stochastic_legs=len(tasks) - rolling,
                    roll_quotes=rolling,
                    unmarkable_live=blocked,
                    workers=args.workers,
                    wall_seconds=perf_counter() - t,
                    date_wall_seconds=perf_counter() - date_start,
                    worker_pricing_cpu_seconds=sum(r[1] for r in results),
                    max_worker_peak_rss_mib=max(r[2] for r in results),
                )
            )
            for identifier, task, (v, cpu, _) in zip(trade_ids, tasks, results, strict=True):
                kind, terms, state, _, _, k = task
                if kind == "quote":
                    new_quotes.append(dict(day=day, trade_id=identifier, cpu_seconds=cpu, **v))
                    continue
                details.append(
                    dict(
                        day=day,
                        trade_id=identifier,
                        name=terms.asset_id,
                        side=terms.direction.value,
                        locked_strike=k,
                        remaining_fixings=len(terms.fixing_times) - state.next_fixing(terms),
                        grid_nodes=v["grid_nodes"],
                        substeps=v["substeps"],
                        status=v["status"],
                        pv=v["value"],
                        fixed_unpaid_pv=v["fixed_unpaid_pv"],
                        future_fixings_pv=v["future_fixings_pv"],
                        cpu_seconds=cpu,
                    )
                )
            print(rows[-1], flush=True)
            args.output.mkdir(exist_ok=True, parents=True)
            pd.DataFrame(rows).to_csv(args.output / "dates.csv", index=False)
            pd.DataFrame(details).to_csv(args.output / "date_legs.csv", index=False)
            if new_quotes:
                pd.DataFrame(new_quotes).to_csv(args.output / "date_quotes.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fit-source-manifest", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--work", type=Path, default=Path(".accumulator_work"))
    p.add_argument("--output", type=Path, default=Path("diagnostics/stage6_prepared"))
    run(p.parse_args())
