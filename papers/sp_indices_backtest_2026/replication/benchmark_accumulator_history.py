"""Measure certified public-wheel issue and mark costs on dated historical contracts."""

import argparse
import cProfile
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from accumulator_events import replay
from accumulator_history_inputs import load_inputs, workload
from accumulator_inputs import marginal_model
from run_accumulator_events import FEATURE_WHEEL, HERE
from stochvolmodels.pricers.accumulator import quote_accumulator_strike, value_accumulator
from stochvolmodels.products.accumulator import AccumulatorDirection


def peak_rss_mib():
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [
                ("cb", c.c_uint32),
                ("faults", c.c_uint32),
                ("peak", c.c_size_t),
                ("other", c.c_size_t * 7),
            ]

        counters = Counters()
        counters.cb = c.sizeof(counters)
        if not c.windll.kernel32.K32GetProcessMemoryInfo(
            c.c_void_p(-1), c.byref(counters), counters.cb
        ):
            raise c.WinError()
        return counters.peak / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def benchmark(cache, source, wheel, out):
    inputs = load_inputs(cache, source, wheel)
    out.mkdir(exist_ok=True, parents=True)
    census = workload(inputs)
    census.to_csv(out / "workload.csv", index=False)
    print(census[["scheduled", "marks", "fixings", "missing_market"]].sum().to_string(), flush=True)
    cases = [
        ("calm", "2010-10-29", "2010-12-01", "SPX", "decumulator"),
        ("stress", "2020-01-31", "2020-02-28", "NKY", "accumulator"),
        ("poor_coverage", "2024-01-31", "2024-02-01", "SX5E", "decumulator"),
        ("issue", "2020-01-31", "2020-01-31", "SPX", "accumulator"),
    ]
    terms_table = pd.read_csv(HERE / "accumulator_stage4/issues.csv").set_index("trade_id")
    rows = []
    for label, start, asof, name, side in cases:
        day, issue = pd.Timestamp(asof), pd.Timestamp(start)
        ident = f"{start}_{name}_{side}"
        archived = terms_table.loc[ident]
        schedule = inputs.schedule(issue, name)
        terms = schedule.terms(name, AccumulatorDirection(side), archived.spot, archived.notional)
        _, state = replay(
            schedule, terms, archived.strike_ratio, inputs.closes[name + "_PX_LAST"], day
        )
        model = marginal_model(
            inputs.market, inputs.fits, inputs.coverage, day, name, schedule.fixings[-1]
        )
        ids = state.outstanding_payments(terms)
        discounts = np.exp(
            -inputs.market.panel.at[day, "rate"] * (terms.payment_times[ids] - state.elapsed)
        )
        profiler = cProfile.Profile() if label == "calm" else None
        if profiler:
            profiler.enable()
        start_cpu, start_wall = process_time(), perf_counter()
        if issue == day:
            result = quote_accumulator_strike(
                terms, model, discount_factors=discounts, discount_currency="USD"
            )
            value = result.strike_ratio
        else:
            result = value_accumulator(
                terms,
                state,
                model,
                strike_ratio=archived.strike_ratio,
                discount_factors=discounts,
                discount_currency="USD",
            )
            value = result.value
        cpu, wall = process_time() - start_cpu, perf_counter() - start_wall
        if profiler:
            profiler.disable()
            profiler.dump_stats(out / "calm.prof")
        diag = result.diagnostics
        rows.append(
            dict(
                regime=label,
                asof=day,
                trade=ident,
                kind="quote" if issue == day else "mark",
                remaining=len(schedule.fixings) - state.next_fixing(terms),
                status=str(result.status),
                value=value,
                workers=1,
                nodes=diag.nodes,
                substeps=diag.substeps,
                refinements=diag.refinements,
                cpu_seconds=cpu,
                wall_seconds=wall,
                peak_rss_mib=peak_rss_mib(),
                available_names=int(inputs.coverage.loc[day].inputs_ok.sum()),
                wheel_sha256=inputs.identity["feature_wheel"]["wheel_sha256"],
            )
        )
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "timings.csv", index=False)
    t = pd.DataFrame(rows)
    rates = t[t.kind == "mark"].cpu_seconds / t[t.kind == "mark"].remaining
    projection = (
        census.fixings.sum() * rates.median() / 3600 + len(census) * t.iloc[-1].cpu_seconds / 3600
    )
    print(
        f"Median per-fixing projection {projection:.2f} CPU-hours before failed quotes.", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fit-source-manifest", type=Path, required=True)
    p.add_argument("--feature-wheel", type=Path, default=FEATURE_WHEEL)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    benchmark(args.cache, args.fit_source_manifest, args.feature_wheel, args.output)
