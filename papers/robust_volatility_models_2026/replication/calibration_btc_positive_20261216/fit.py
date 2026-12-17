"""Add the BTC case to the finite-moment comparison without changing the four originals.

Run inputs first, then this module with --stage fit and --stage report.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from time import perf_counter

import numpy as np
import pandas as pd

from ..calibration_finite_variance_moment_20261216 import fit as constrained
from ..calibration_finite_variance_moment_20261216.report import law_moments
from ..calibration_seven_chebyshev_20261216 import fit as base
from ..calibration_seven_chebyshev_20261216.exhibits import TITLE, comparable
from .inputs import CASES, HERE, OPTIONS, ORIGINAL, destination, pilot, save, surface


def setup(s, name, match_initial=False):
    """Same native boxes as the four-case study. Include a positive start where feasible."""
    v, m = s.chain.get_chain_atm_vols()[[0, -1]]
    if name == "Heston":
        fields = pilot.FIELDS[name]
        bounds = np.array(pilot.BOUNDS[name], copy=True)
        if match_initial:
            bounds[1, 0] = .80**2
        starts = [[v*v, m*m, -.2, .7], [v*v, 1.35*m*m, .45, 2.]]
    else:
        fields, bounds, _ = base.design(s, name)
        if name in constrained.ACTIVE:
            cap = constrained.domain(s, name, constrained.MAIN)[1][3]
            starts = [[v, m, -1.15 if name == "GARCH" else 1.15, .95*cap],
                      [1.1*v, 1.2*m, -1.45 if name == "GARCH" else 1.45, .62*cap]]
        elif name == "Quadratic":
            starts = [[v, m, s.hist["beta"], s.hist["epsilon"]], [v, 1.3*m, 1.4, 2.8]]
        else:
            a, b = {"ExpOU": (1.5, 3.5), "Gaussian": (2*v, 4.5*v),
                    "ThreeHalves": (3/v, 7/v)}[name]
            starts = [[v, m, -.18, a], [v, 1.3*m, -.5 if name == "ExpOU" else .45, b]]
    if name not in constrained.ACTIVE:
        starts = [np.clip(x, *bounds) for x in starts]
    return fields, bounds, starts


def search(s, name, margin, start=None, match_initial=False):
    if match_initial and name != "Heston":
        raise ValueError("The common initial-volatility check is for Heston only")
    fields, bounds, starts = setup(s, name, match_initial)
    active = name in constrained.ACTIVE
    runs = []
    width = 6. if name == "GARCH" else 4.

    def step(key, y, n, order, budget):
        if active:
            run = constrained.solve(s, name, margin, key, y, n, order,
                                    width*(.73 if n < 70 else 1.), budget)
        else:
            run = base.stage(s, name, key, y, n, order, budget, bounds=bounds)
        runs.append(run)
        return run

    if start is None:
        for key, y in zip(["A", "B"], starts, strict=True):
            if not step(key, y, 56, 28, 58)["success"]:
                step(key+"-retry", y, 72, 44, 80)
        good = [r for r in runs if r["success"]]
        if len(good) < 2:
            raise ArithmeticError((name, "failed start", runs))
        best = min(good, key=lambda r: r["rmse_pp"])
        y = best["y" if active else "x"]
    else:
        assert active and margin == constrained.SENS
        y = constrained.encode(name, start)
    final = step("refine", y, 84, 44, 62)
    if not final["success"]:
        raise ArithmeticError((name, "failed refinement", final))
    x = np.array(final["x"])
    p = base.params(s, name, x)
    base.factor_width(p)
    lo, hi = bounds
    assert np.all(x >= lo-1e-12) and np.all(x <= hi+1e-12)
    hit = [k+side for k, a, b in zip(fields, (x-lo)/(hi-lo), (hi-x)/(hi-lo), strict=True)
           for side, d in ((" min", a), (" max", b)) if d < 1e-4]
    usage = constrained.usage(p, name)
    if active:
        assert usage <= 1-margin+1e-12
        if 1-margin-usage < 1e-6:
            hit.append("moment")
    ev, ev2 = constrained.moments(p, name)
    assert np.isfinite(ev2) and ev2 >= ev*ev > 0
    np.testing.assert_allclose(law_moments(p, name), [ev, ev2], rtol=1e-8, atol=1e-13)
    return dict(model=name, x=x, fields=fields, bounds=bounds, runs=runs, margin=margin,
                parameters={k: v for k, v in asdict(p).items() if v is not None},
                active=hit, usage=usage, mean_variance=ev, second_moment=ev2,
                moment_ratio=ev2/ev**2, optimizer_s=sum(r["wall_s"] for r in runs),
                cpu_s=sum(r["cpu_s"] for r in runs), calls=sum(r["calls"] for r in runs))


def validate(s, record):
    """Reprice on two larger grids and compare every quote with independent references."""
    t0 = perf_counter()
    name, x = record["model"], record["x"]
    p = base.params(s, name, x)
    last = record["runs"][-1]
    obj = base.Objective(s, name, last["degree"], last["order"], last["width"])
    search_iv = obj.evaluate(x)
    np.testing.assert_allclose(pilot.score(s, search_iv)["rmse_pp"], last["rmse_pp"],
                               atol=1e-8, rtol=0.)
    for key, n, mult in [("check", 100, 1.05), ("final", 128, 1.23)]:
        grid = (base.ChebyshevGrid(n, last["width"]*mult) if last["width"]
                else base.grid_for(p, name, n, mult))
        px = base.ChebyshevPricer(grid, spatial_tol=None).price_chain(s.chain, p)
        base.check_shape(s, px)
        iv = base.invert(s.chain, px)
        record[key] = dict(pilot.score(s, iv), grid=asdict(grid), prices=list(px))
    gap1 = 100*np.max(abs(iv-pilot.flat(record["check"]["ivols"])))
    gap2 = 100*np.max(abs(iv-search_iv))
    if name in ("Heston", "Gaussian", "ThreeHalves"):
        ref = constrained.ref.price(s, p, name)
        method = "Analytical"
    else:
        coarse = constrained.ref.price(s, p, name, (900, 144))
        fine = constrained.ref.price(s, p, name, (1800, 288))
        ref = [(4*y-z)/3 for z, y in zip(coarse, fine, strict=True)]
        method = "PDE"
    base.check_shape(s, ref)
    test = base.invert(s.chain, ref)
    gap3 = 100*np.max(abs(iv-test))
    status = "validated" if max(gap1, gap2, gap3) < constrained.TOL else "review"
    record.update(status=status, max_grid_pp=gap1, max_optimizer_pp=gap2, max_independent_pp=gap3,
                  reference_method=method, reference=pilot.score(s, test),
                  verification_s=perf_counter()-t0)
    print(name, record["margin"], status, record["final"]["rmse_pp"], gap1, gap2, gap3,
          flush=True)
    return record


def job(name, data):
    s = surface(data)
    pilot.invert(s.chain, [np.full(len(g), .05) for g in s.groups])
    result = validate(s, search(s, name, constrained.MAIN))
    if name in constrained.ACTIVE:
        result["sensitivity"] = validate(s, search(s, name, constrained.SENS, result["x"]))
    return result


def fit(workers, only, redo, date):
    dest = destination(date)
    data = pilot.read(dest)
    s = surface(data)
    data.update(physical=s.hist, days=365*s.chain.ttms, solver=base.SOLVER,
                n_quotes=[len(g) for g in s.groups])
    if redo and (not only or only == "Heston"):
        data.pop("heston_common_initial", None)
    fail = []
    jobs = [m for m in base.MODELS if (not only or m == only) and
            (redo or data["models"].get(m, {}).get("status") != "validated")]
    shared = {k: v for k, v in data.items() if k != "models"}
    digest = pilot.digest(dest)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(job, m, shared): m for m in jobs}
        for task in as_completed(tasks):
            name = tasks[task]
            try:
                r = task.result()
            except Exception as exc:
                print(name, repr(exc), flush=True)
                fail.append(name)
                continue
            if r["status"] != "validated" or r.get("sensitivity", r)["status"] != "validated":
                r["status"] = "review"
                fail.append(name)
            data["models"][name] = r
            assert pilot.digest(dest) == digest
            save(dest, data)
            digest = pilot.digest(dest)
    if fail:
        raise ArithmeticError(f"Review BTC cases {fail}")


def hourly(stamp, expiry):
    """24 hourly moves into the snapshot using the same near-month expiry throughout."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    clock = pd.date_range(end=stamp, periods=25, freq="h")
    file = OPTIONS / "tardis/BTC_freq_H.feather"
    with pa.memory_map(str(file), "r") as f:
        data = ipc.open_file(f)
        lo, hi = 0, data.num_record_batches
        while lo < hi:
            m = (lo+hi)//2
            if data.get_batch(m).column("exchange_time")[-1].as_py() < clock[0]:
                lo = m+1
            else:
                hi = m
        batches = []
        for i in range(lo, data.num_record_batches):
            b = data.get_batch(i)
            if b.column("exchange_time")[0].as_py() > stamp:
                break
            batches.append(b.select(["exchange_time", "expiry", "strike",
                                     "underlying_price", "mark_iv"]).to_pandas())
    q = pd.concat(batches, ignore_index=True)
    q = q[q.exchange_time.isin(clock) & q.expiry.eq(expiry)]
    path = OPTIONS.parent / "tardis/BTC_perp_freq_H.feather"
    spot = pd.read_feather(path, columns=["timestamp", "index_price"]).set_index("timestamp")
    x = spot.index_price.reindex(clock).astype(float)
    atm = []
    for t in clock:
        sub = q[q.exchange_time.eq(t)]
        smile = sub.groupby("strike")[["underlying_price", "mark_iv"]].mean().dropna()
        m = np.log(smile.index / smile.underlying_price)
        assert np.all(np.diff(m) > 0) and m.min() < 0 < m.max()
        atm.append(float(np.interp(0., m, smile.mark_iv)))
    r, d = np.diff(np.log(x)), np.diff(atm)
    assert np.isfinite(r).all() and np.isfinite(d).all()
    return dict(label=f"{expiry:%d %b %Y} expiry, log-strike interpolated ATM Deribit mark IV",
                corr_24h=np.corrcoef(r, d)[0, 1], corr_utc_00_08=np.corrcoef(r[-8:], d[-8:])[0, 1],
                start=clock[0].isoformat(), end=clock[-1].isoformat(), spot=x.tolist(), atm=atm)


def draw(s, data, order, folder):
    """Show all seven fitted smiles at the exact retained strikes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    style = {"Heston": ("#075590", "-", 2.2), "Gaussian": ("#d27211", "-", 1.9),
             "Quadratic": ("#00826b", "-", 2.2), "ThreeHalves": ("#974d94", "-.", 1.6),
             "ExpOU": ("#79912c", "--", 1.6), "Linear": ("#c04e51", "--", 1.5),
             "GARCH": ("#586a89", ":", 2.)}
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.1))
    fig.subplots_adjust(left=.073, right=.974, bottom=.175, top=.83, wspace=.15, hspace=.35)
    fig.text(.045, .942, "BTC options in a positive spot–volatility regime",
             fontsize=21, weight="bold", color="#18334c")
    stamp = pd.Timestamp(data["timestamp"])
    fig.text(.045, .899, f"Deribit   /   {stamp:%d %B %Y at %H:%M UTC}   /   "
             f"{len(s.mid)} two-sided quotes   /   65-day BTC return and DVOL change "
             f"correlation {data['correlation']['65']:+.3f}",
             fontsize=11.5, color="#39556e")
    handles = {}
    legend = ["mid", *order]
    if "heston_common_initial" in data:
        legend.append("matched")
        fig.subplots_adjust(bottom=.207)
    for i, ax in enumerate(axes.flat):
        x = 100*np.log(s.chain.strikes_ttms[i])
        lo, hi = s.chain.bid_ivs[i]*100, s.chain.ask_ivs[i]*100
        ax.fill_between(x, lo, hi, color="#ced9e2", alpha=.60, lw=0, zorder=1)
        handles["mid"] = ax.errorbar(x, (lo+hi)/2, yerr=(hi-lo)/2, fmt="o", ms=4,
                                     color="#152e41", ecolor="#6e8797", lw=.95, capsize=2,
                                     zorder=6, label="Mid and bid–ask")
        for name in order[::-1]:
            color, ls, lw = style[name]
            fitted = data["models"][name]["final"]
            iv = 100*np.array(fitted["ivols"][i])
            handles[name], = ax.plot(x, iv, color=color, ls=ls, lw=lw,
                                     label=f"{TITLE[name]}   {fitted['rmse_pp']:.3f}")
        if "matched" in legend:
            alt = data["heston_common_initial"]["final"]
            handles["matched"], = ax.plot(x, 100*np.array(alt["ivols"][i]), ls="--",
                                          lw=2., color="#075590",
                                          label=f"Heston (80% cap)   {alt['rmse_pp']:.3f}")
        ax.set_title(f"{round(365*s.chain.ttms[i])} days    ·    "
                     f"{pd.Timestamp(s.groups[i].expiry.iloc[0]):%d %b %Y}",
                     loc="left", fontsize=12, pad=8, color="#18334c", weight="bold")
        ax.set_xlim(-15.4, 15.4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor="#375165")
        ax.axvline(0, color="#c2cdd3", ls=":", lw=.9)
        ax.grid(axis="y", color="#e4ebf0")
        ax.set_axisbelow(True)
        if i % 2 == 0:
            ax.set_ylabel("Black IV (%)", color="#375165")
        if i >= 2:
            ax.set_xlabel("100 × log(strike / forward)", color="#375165")
    fig.legend(handles=[handles[n] for n in legend], loc="lower center",
               bbox_to_anchor=(.5, .054), ncols=3 if "matched" in legend else 4,
               frameon=False, fontsize=10.2)
    fig.text(.5, .03, "Model labels show IV RMSE in percentage points, equally weighted by "
             "expiry. Each panel uses its own vertical scale.", ha="center",
             fontsize=10.4, color="#39556e")
    fig.savefig(folder / "btc_smiles.png", dpi=155, facecolor="white")
    plt.close(fig)


def skew(iv, x):
    """Call minus put IV at log K/F of plus and minus 0.10. Never extrapolate."""
    if x[0] > -.10 or x[-1] < .10 or np.any(np.diff(x) <= 0):
        raise ValueError("The observed smile must bracket both wings")
    return 100*(np.interp(.10, x, iv)-np.interp(-.10, x, iv))


def report(date):
    dest = destination(date)
    digest = pilot.digest(dest)
    data = pilot.read(dest)
    s = surface(data)
    assert set(data["models"]) == set(base.MODELS) and s.hist == data["physical"]
    expiry = pd.Timestamp(s.groups[1].expiry.iloc[0])
    data["intraday"] = hourly(pd.Timestamp(data["timestamp"]), expiry)
    assert data["intraday"]["corr_24h"] > 0 and data["intraday"]["corr_utc_00_08"] > 0
    np.testing.assert_allclose(data["intraday"]["spot"][-1], data["spot"])
    prior = constrained.HERE / "comparison.csv"
    table = pd.read_csv(prior)
    assert len(table) == 28 and table.quote_count.sum() == 7*393
    panel = table.pivot(index="model", columns="market", values="rmse_pp")
    data["previous_comparison_sha256"] = pilot.digest(prior)
    inside = f"inside_{len(s.mid)}"
    data["reproduce"] = [
        "Run from the StochVolModels checkout using the project interpreter with src on "
        "PYTHONPATH. Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1.",
        f"-B -m {__package__}.inputs --date {date}",
        f"-B -m {__package__}.fit --date {date} --stage fit --workers 7 --redo",
        f"-B -m {__package__}.fit --date {date} --stage report"]
    data["method"] = (
        "Selected for positive trailing correlation, positive skew and expiry coverage. "
        "Historical inference ends on the prior close. Four free coordinates per model. "
        "Quarter weight per expiry, equal weight per contract within expiry. "
        "The source is inverse. Unit forwards, K/F per quote, unit discounts and midpoint "
        "of bid/ask IVs are used for calibration. Main and sensitivity margins on the "
        "critical squared loading are 0.0001 and 0.01. Mean over five surfaces is the "
        "arithmetic average of the five individual IV RMSEs in percentage points. "
        "The five include the current BTC date only. The six-surface comparison includes "
        "both BTC dates when the current date is March. Skew is IV at log K/F = +0.10 "
        "less IV at -0.10 using linear interpolation."
    )
    data["source_code_sha256"] = {
        f.name: pilot.digest(f) for f in (HERE / "inputs.py", HERE / "fit.py")}
    data["quotes"] = pd.concat(s.groups, ignore_index=True)[[
        "contract", "strike", "optiontype", "forward_price", "discount", "ttm",
        "bid_iv", "ask_iv"]].assign(weight=s.weights, mid_iv=s.mid).to_dict(orient="records")
    money = [np.log(k) for k in s.chain.strikes_ttms]
    assert all(np.all(np.diff(x) > 0) for x in money)
    market = {f"d{round(t*365)}": skew(iv, x) for t, iv, x in
              zip(s.chain.ttms, s.chain.get_mid_vols(), money, strict=True)}
    data["market_skew_pp"] = market
    order = sorted(base.MODELS, key=lambda n: data["models"][n]["final"]["rmse_pp"])
    rows = []
    for name in order:
        r = data["models"][name]
        for run in [r] + ([r["sensitivity"]] if name in constrained.ACTIVE else []):
            assert run["status"] == "validated" and run["runs"][-1]["success"]
            p = base.params(s, name, run["x"])
            np.testing.assert_allclose(law_moments(p, name),
                                       [run["mean_variance"], run["second_moment"]], rtol=1e-8)
            if name in constrained.ACTIVE:
                assert constrained.usage(p, name) <= 1-run["margin"]+1e-12
            prices = [np.array(v) for v in run["final"]["prices"]]
            base.check_shape(s, prices)
            iv = base.invert(s.chain, prices)
            np.testing.assert_allclose(iv, pilot.flat(run["final"]["ivols"]), atol=1e-10)
            score = pilot.score(s, iv)
            np.testing.assert_allclose(score["rmse_pp"], run["final"]["rmse_pp"], rtol=1e-10)
            assert score["inside_count"] == run["final"]["inside_count"]
            assert max(run[k] for k in ("max_grid_pp", "max_optimizer_pp",
                                        "max_independent_pp")) < constrained.TOL
        before = panel.loc[TITLE[name]]
        a = r["final"]
        row = dict(model=TITLE[name], btc_pp=a["rmse_pp"], **{inside: a["inside_count"]},
                   **{k+"_pp": before[k] for k in ("SPXW", "GLD", "TLT", "TLT+")},
                   mean4_pp=before.mean(), mean5_pp=(before.sum()+a["rmse_pp"])/5,
                   **comparable(name, r["x"]), **r["parameters"], active=", ".join(r["active"]),
                   optimizer_s=r["optimizer_s"], verification_s=r["verification_s"],
                   moment_ratio=r["moment_ratio"], reference=r["reference_method"],
                   max_ref_pp=r["max_independent_pp"],
                   one_pct_margin_pp=r.get("sensitivity", r)["final"]["rmse_pp"])
        for i, key in enumerate(market):
            row[key+"_rmse_pp"] = a["per_slice_rmse_pp"][i]
            row[key+"_market_skew_pp"] = market[key]
            row[key+"_model_skew_pp"] = skew(a["ivols"][i], money[i])
        rows.append(row)
    df = pd.DataFrame(rows)
    if date != ORIGINAL:
        baseline = destination(ORIGINAL)
        prev = pilot.read(baseline)
        assert prev["previous_comparison_sha256"] == data["previous_comparison_sha256"]
        data["first_btc_sha256"] = pilot.digest(baseline)
        df.insert(1, "btc_date", date)
        df.insert(2, "nov2023_btc_pp", [prev["models"][n]["final"]["rmse_pp"] for n in order])
        df["mean6_pp"] = (df.mean5_pp*5 + df.nov2023_btc_pp)/6
        df["change_btc_pp"] = df.btc_pp-df.nov2023_btc_pp
        if "v0 max" in data["models"]["Heston"]["active"]:
            # Keep the main comparison intact. Isolate the effect of Heston's variance cap.
            matched = data.get("heston_common_initial")
            if matched is None:
                matched = validate(s, search(s, "Heston", constrained.MAIN, match_initial=True))
            assert matched["status"] == "validated"
            expected = np.array(pilot.BOUNDS["Heston"], copy=True)
            expected[1, 0] = .8**2
            np.testing.assert_allclose(matched["bounds"], expected)
            data["heston_common_initial"] = matched
            data["method"] += (
                " The additional Heston comparison raises only the initial variance ceiling "
                "from 0.50 to 0.64 for an 80% volatility ceiling. Main fits are unchanged.")
            df["common_cap_btc_pp"] = df.btc_pp
            df.loc[df.model == "Heston", "common_cap_btc_pp"] = matched["final"]["rmse_pp"]
            df["common_cap_mean6_pp"] = df.mean6_pp + (df.common_cap_btc_pp-df.btc_pp)/6
            print("Heston with common initial cap", matched["x"], matched["final"]["rmse_pp"])
    print("Market skew (pp)", market)
    print(df[["model", "btc_pp", inside, "initial_rho", "active", "mean5_pp",
              "optimizer_s", "max_ref_pp", "one_pct_margin_pp"]].to_string(index=False))
    assert pilot.digest(dest) == digest
    save(dest, data)
    df.to_csv(dest.parent / "comparison.csv", index=False)
    draw(s, data, order, dest.parent)


class Locals(Enum):
    FIT = auto()
    REPORT = auto()


def run_local(local=Locals.FIT, workers=7, only=None, redo=False, date=ORIGINAL):
    if local == Locals.FIT:
        fit(workers, only, redo, date)
    elif local == Locals.REPORT:
        report(date)
    else:
        raise ValueError(local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--date", choices=CASES, default=ORIGINAL)
    cli.add_argument("--stage", choices=("fit", "report"), default="fit")
    cli.add_argument("--workers", type=int, default=7)
    cli.add_argument("--model", choices=base.MODELS)
    cli.add_argument("--redo", action="store_true")
    args = cli.parse_args()
    run_local(Locals[args.stage.upper()], args.workers, args.model, args.redo, args.date)
