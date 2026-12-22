"""Reconstruct panel inputs and scores, then produce paired analysis tables."""

from __future__ import annotations

import argparse
import json
from enum import Enum
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..calibration_own_speeds_20261220 import compare as four
from ..calibration_panel_20261217 import design, select
from ..one_factor_sv import study as core
from . import calibrate as cal
from . import history as hist
from .history import BASE, HERE, MODELS, hf

METRICS = four.METRICS
ASSETS = ("SPX", "GLD", "TLT", "BTC")


def write(name, frame):
    frame.to_csv(HERE / (name+".csv"), index=False, lineterminator="\n")


def physical_tables():
    """Reproduce likelihoods for both solutions, both GARCH regimes and the K3 masses."""
    cases = hist.roster()
    data = hist.samples(cases)
    record = core.read(hist.MANIFEST)
    core.require(record["inputs"] == hist.fingerprints(cases), "History inputs")
    core.require(record["outputs"] == hf.digests(hist.HIST.rglob("history.json")), "Histories")
    rows = []
    replay = []
    for label, case in cases.items():
        sample = data[label]
        for i, model in enumerate(MODELS):
            h = core.read(hist.output(case, model))
            hist.checked(h, case, sample, model)
            year = 365 if case["asset"] == "BTC" else 252
            core.require(h["year"] == year, label)
            variants = [h] if model != "GARCH" else [h, h["without_moment_cap"]]
            for variant in variants:
                selected = min(variant["runs"], key=lambda run: run["mean_nll"])
                core.require(variant["runs"][variant["selected_start"]-1] == selected, model)
                for run in variant["runs"]:
                    x = np.array(run["x"])
                    path, ok = hf.evaluate(i, sample[1], x, 1/year)
                    core.require(ok and run["success"] and np.isfinite(path).all(), model)
                    replay.append(abs(path[:-1, 2].mean()+run["mean_nll"]))
                    if run is selected:
                        p = hf.parameters(i, x)
                        core.require(p == variant["parameters"], label)
                        np.testing.assert_allclose(path[-1, :2], variant["closing_state"])
                        np.testing.assert_allclose(path[-2, :2], variant["prior_state"])
                        if model == "Gaussian":
                            y = path[:-1, 0]/np.sqrt(path[:-1, 1])
                            np.testing.assert_equal(ndtr(-y).mean(),
                                                    h["diagnostics"]["filtered_negative_mean"])
                        if model == "Heston":
                            d = h["diagnostics"]
                            np.testing.assert_equal([path[:-1, 4].mean(), path[:-1, 4].max()],
                                                    [d["predicted_nonpositive_mean"],
                                                     d["predicted_nonpositive_max"]])
            p = h["parameters"]
            speed = (p["kappa1"]+p["kappa2"]*p["theta"] if i == hf.QUAD
                     else p["a"] if i == hf.THREE else p["kappa"])
            np.testing.assert_allclose([speed, year*np.log(2)/speed, hf.stationary_rms(i, p)],
                                       [h["speed"], h["half_life"], h["stationary_rms_vol"]],
                                       rtol=1e-12, atol=0.)
            if i == hf.QUAD:
                ref = sample[3]
                core.require(ref["parameters"] == p and ref["mean_score"] == h["mean_score"], label)
            if i == hf.THREE:
                core.require(p["c_Q"] > 0 and p["c_Q"]+.5*p["nu"]**2 >= p["rho"]*p["nu"], label)
            a, b = h["runs"]
            rows.append(dict(
                asset=case["asset"], market=label, date=h["date"], model=model,
                start=h["start"], end=h["end"], n=h["n"], rv_n=h["rv_n"], index_n=h["index_n"],
                speed=h["speed"], half_life=h["half_life"], shared_speed=h["shared_speed"],
                shared_half_life=year*np.log(2)/h["shared_speed"],
                historical_rms=h["stationary_rms_vol"], score=h["mean_score"],
                score_start1=-a["mean_nll"], score_start2=-b["mean_nll"],
                start_gap=abs(a["mean_nll"]-b["mean_nll"]), selected=h["selected_start"],
                coefficient=h["pricing_coefficient"], pricing_value=p[h["pricing_coefficient"]],
                history_file=hist.output(case, model).relative_to(HERE).as_posix(),
                physical_moment_usage=h.get("moment_usage"), excursion=h["max_grid_excursion"],
                **h["diagnostics"], **h["checks"], **p,
            ))
    t = pd.DataFrame(rows)
    t["history_rank"] = t.groupby("market").score.rank(method="min", ascending=False).astype(int)
    t["score_minus_quadratic"] = t.score - t.market.map(
        t[t.model == "Quadratic"].set_index("market").score)
    core.require(len(t) == 266 and len(replay) == 608 and max(replay) < 1e-12, "Likelihood replay")
    checks = dict(histories=len(t), objectives_replayed=len(replay), max_replay_gap=max(replay),
                  quadratic_exact=int((t.model == "Quadratic").sum()),
                  max_start_gap=t.start_gap.max(),
                  max_grid_excursion=t.excursion.max(), max_map_error=t.log_map_max_abs.max(),
                  max_refined_score_change=t.refined_score_gap.abs().max(),
                  max_original_path_error=t.original_path_max_abs.max())
    write("historical", t)
    design.write_json(HERE / "historical_checks.json", checks)
    print("Historical verification", checks, flush=True)
    return t, checks


def audit_options(data):
    """Rebuild all scores from the quotes and compare reported IVs to both references."""
    jobs, sources = cal.inputs()
    core.require(data["inputs"] == sources, "Calibration sources")
    core.require(set(jobs) == {(s, k) for s in cal.SECTIONS for k in data[s]}, "Grid of jobs")
    rows = []
    for (section, key), job in jobs.items():
        r = data[section][key]
        cal.confirm(r, job)
        core.require(r["panel_history_sha256"] == job[3], key)
        core.require(r["impose_feller"] == (r["model"] == "Heston"), key)
        actual = core.read(cal.checkpoint(section, r))
        for field in ("iv", "x", "parameters", "prices", "attempts", "reference_iv", "iv_finer"):
            core.require(r[field] == actual[field], key)
        last = r["attempts"][-1]
        a, b = last["runs"]
        best = min(v["loss"] for v in last["runs"] if v["success"])
        winner = last["runs"][last["winner"]-1]
        core.require(winner["loss"] == best and winner["x"] == r["x"], key)
        np.testing.assert_allclose(best, r["rmse_pp"], rtol=0, atol=1e-10)
        s = core.surface(design.HERE, r["market"])
        iv = np.asarray(r["iv"])
        other = design.score(s, np.asarray(r["reference_iv"]))
        grid = 100*np.max(abs(iv-r["iv_finer"]))
        gap = 100*np.max(abs(iv-r["reference_iv"]))
        core.require(max(grid, gap) < design.TOL, key)
        rows.append(dict(
            section=section, market=r["market"], model=r["model"], date=r["date"], key=key,
            source=r["panel_source"], method=r["method"], quotes=r["quotes"],
            replay_pp=r["replay_difference"]["max_iv_pp"], grid_pp=grid, reference_pp=gap,
            A=r["rmse_pp"], reference_A=other["rmse_pp"], reference_R=other["relative_pct"],
            R=r["relative_pct"], degree=r["degree"], width=r["width_used"], order=r["order"],
            start1=a["loss"], start2=b["loss"], first_ok=a["success"], second_ok=b["success"],
            identical=b["identical"], winner=last["winner"], attempts=len(r["attempts"]),
            final_start_gap=abs(a["loss"]-b["loss"]), wall_s=r["wall_s"],
        ))
    f = pd.DataFrame(rows)
    agg = dict(fits=len(data["fits"]), sensitivity=len(data["sensitivity"]),
               max_replay_pp=f.replay_pp.max(), max_grid_pp=f.grid_pp.max(),
               max_reference_pp=f.reference_pp.max(), tolerance_pp=design.TOL,
               identical=int(f.identical.sum()),
               failed_final=int((~f.first_ok | ~f.second_ok).sum()),
               retries=int((f.attempts > 1).sum()), method_counts=f.method.value_counts().to_dict(),
               independent={}, max_start_gap=f.final_start_gap.max())
    for tag, fits in (("shared", core.read(BASE)["fits"]), ("own", data["fits"]),
                      ("sensitivity", data["fits"] | data["sensitivity"])):
        error, changes = select.quote_audit({"fits": fits})
        agg["independent"][tag] = dict(max_score_error=error, rank_changes=changes)
    return f, agg


def expiry_table(old, new):
    """Attribute the change of squared error to the four equally weighted maturities."""
    rows = []
    for key, r in new.items():
        s = core.surface(design.HERE, r["market"])
        q = s.selected
        iv0, iv1 = np.asarray(old[key]["iv"]), np.asarray(r["iv"])
        changes = []
        for j, (t, g) in enumerate(q.groupby("ttm"), 1):
            w = g.weight.to_numpy()
            np.testing.assert_allclose(w.sum(), .25, atol=2e-15, rtol=0)
            a, b = [100*np.sqrt(np.average((v[g.index]-g.mid_iv)**2, weights=w))
                    for v in (iv0, iv1)]
            changes.append(.25*(b*b-a*a))
            rows.append(dict(asset=r["asset"], market=r["market"], model=r["model"],
                             date=r["date"], expiry=j, days=t*365, quotes=len(g),
                             A_shared=a, A_own=b, A_change=b-a,
                             mse_contribution_change=changes[-1]))
        np.testing.assert_allclose(sum(changes), r["rmse_pp"]**2-old[key]["rmse_pp"]**2,
                                   atol=2e-13, rtol=0)
    return pd.DataFrame(rows)


def parameters(old, data):
    rows = []
    for tag, fits in (("shared", old), ("own", data["fits"]), ("sensitivity", data["sensitivity"])):
        for r in fits.values():
            p = r["parameters"]
            sigma = np.sqrt(p["v0"]) if "v0" in p else p["sigma0"]
            v = np.hypot(p.get("beta", 0.), p["volvol"])
            rho = p["beta"]/v if "beta" in p else p["rho"]
            rows.append(dict(
                asset=r["asset"], market=r["market"], date=r["date"], model=r["model"], fit=tag,
                speed=r["physical"]["kappa"], sigma_0=sigma, rms=r["stationary_rms_vol"],
                correlation=rho, total_volvol=v, A=r["rmse_pp"], R=r["relative_pct"],
                H=r["coverage_pct"], inside=r["inside"], quotes=r["quotes"],
                active_limits=json.dumps(r["active_limits"], sort_keys=True),
                usage=r.get("usage"), feller_usage=r.get("feller_usage"),
                **{"native_"+k: val for k, val in p.items()},
            ))
    return pd.DataFrame(rows)


def summary(table):
    """Use equal surface weights and ranks within each dated market at full precision."""
    frame = four.summary(table).set_index("model")
    for model, g in table.groupby("model"):
        frame.loc[model, "surfaces"] = len(g)
        frame.loc[model, "faster"] = (g.speed_change > 0).sum()
        frame.loc[model, "mean_speed"] = g.speed_own.mean()
        frame.loc[model, "historical_wins"] = (g.history_rank == 1).sum()
        frame.loc[model, "improved"] = (g.A_change < -1e-6).sum()
        frame.loc[model, "worsened"] = (g.A_change > 1e-6).sum()
        frame.loc[model, "median_change"] = g.A_change.median()
        for side in ("shared", "own"):
            frame.loc[model, "median_A_"+side] = g["A_"+side].median()
            frame.loc[model, "interior_"+side] = int(g["interior_"+side].sum())
            frame.loc[model, "first_six_"+side] = int(g["first_six_"+side].sum())
    return frame.reset_index()


def subgroups(table, by):
    return pd.concat([summary(g).assign(**{by: k}) for k, g in table.groupby(by)],
                     ignore_index=True)


def winners(table):
    rows = []
    for market, g in table.groupby("market"):
        r = g.iloc[0]
        fields = dict(asset=r.asset, market=market, date=r.date, quotes=r.quotes,
                      skew_class=r.skew_class, history=g.loc[g.history_rank.idxmin(), "model"])
        for side in ("shared", "own"):
            for m in METRICS:
                col = m+"_"+side
                order = g.sort_values(col, ascending=m != "H").set_index("model")[col]
                fields[col+"_winner"] = order.index[0]
                fields[col+"_value"] = order.iloc[0]
                fields[col+"_second"] = order.index[1]
                fields[col+"_lead"] = abs(order.iloc[1]-order.iloc[0])
            fields["first_six_"+side] = g.loc[g["first_six_"+side], "model"].item()
        rows.append(fields)
    return pd.DataFrame(rows).sort_values(["asset", "date"])


def option_tables(h, historical_checks):
    data = core.read(cal.OUT)
    audits, checks = audit_options(data)
    old, new = core.read(BASE)["fits"], data["fits"]
    table = four.pairs(old, new)
    table["example"] = table.market.isin(cal.examples.EXAMPLES)
    table["skew_class"] = table.market.map({k: v["skew_class"] for k, v in hist.roster().items()})
    table = table.merge(h[["market", "model", "history_rank", "score", "half_life",
                           "shared_half_life", "historical_rms", "history_file"]],
                        on=["market", "model"], validate="one_to_one")
    for side in ("shared", "own"):
        eligible = table["A_"+side].where(table.model != "Gaussian")
        table["first_six_"+side] = eligible.eq(eligible.groupby(table.market).transform("min"))
    table = table.sort_values(["asset", "date", "A_rank_own"])
    main, wins = summary(table), winners(table)
    alt = four.pairs(old, new | data["sensitivity"])
    alt = alt[alt.market.isin([r["market"] for r in data["sensitivity"].values()])]
    garch = table[table.model == "GARCH"]
    ar = alt[alt.model == "GARCH"]
    sensitivity = garch[["market", "asset", "date", "speed_shared", "A_shared", "speed_own",
                         "A_own", "R_own", "H_own", "A_rank_own"]].merge(
        ar[["market", "speed_own", "A_own", "R_own", "H_own", "A_rank_own"]].rename(
            columns=lambda col: col.replace("_own", "_alternative")), on="market",
        validate="one_to_one")
    sensitivity["change"] = sensitivity.A_alternative - sensitivity.A_own
    checks["sensitivity_winner_changes"] = sorted(
        ar.loc[ar.A_rank_own.eq(1) != ar.market.isin(garch.loc[garch.A_rank_own.eq(1), "market"]),
               "market"].tolist())
    checks["rank_changes"] = {m: int((table[m+"_rank_change"] != 0).sum()) for m in METRICS}
    checks["winner_changes"] = {m: wins.loc[wins[m+"_shared_winner"] != wins[m+"_own_winner"],
                                           "market"].tolist() for m in METRICS}
    checks["quadratic_control_max_A"] = table[table.model == "Quadratic"].A_change.abs().max()
    checks["historical"] = historical_checks
    checks["quotes"] = int(wins.quotes.sum())
    checks["surfaces"] = len(wins)
    checks["example_max_A_diff"] = max(abs(r["rmse_pp"]-new[k]["rmse_pp"])
                                       for k, r in core.read(cal.examples.OUT)["fits"].items())
    expiries = expiry_table(old, new)
    core.require(len(table) == 266 and len(expiries) == 1064 and
                 len(wins) == 38 and checks["quotes"] == 2665, "Panel accounting")
    for name, df in dict(comparison=table, winners=wins, model_summary=main,
                         by_asset=subgroups(table, "asset"), by_skew=subgroups(table, "skew_class"),
                         by_expiry=expiries, parameters=parameters(old, data),
                         garch_sensitivity=sensitivity, fit_checks=audits).items():
        write(name, df)
    design.write_json(HERE / "checks.json", checks)
    print(main[["model", "mean_A_shared", "mean_A_own", "first_A_shared", "first_A_own"]])
    print(json.dumps(checks, indent=1))


class Locals(Enum):
    HISTORY = "history"
    ALL = "all"


def run_local(local=Locals.ALL):
    start = perf_counter()
    t, checks = physical_tables()
    if local == Locals.ALL:
        option_tables(t, checks)
    print(f"Analysis completed in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=[v.value for v in Locals], nargs="?", default="all")
    run_local(Locals(cli.parse_args().stage))
