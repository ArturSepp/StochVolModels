"""Compare the 3/2 margin to the 21-session panel and to the intermediate SPX update."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from . import fit
from .fit import (
    NAME,
    BASE,
    HERE,
    ASSETS,
    DELTA,
    WARM,
    INPUTS,
    spx,
    read,
    write,
    check,
    sources,
    previous,
    metrics,
    core,
    hf,
    study,
    case_file,
)
from ..spx_three_halves_margin_20261221 import compare as audit

A, R, H = previous.METRICS
OLD, PART, NEW = "warmup", "spx_only", "direct_c"
FLOOR = 2 + DELTA
SUMMARY = HERE / "comparison_checks.json"


def frame(path):
    return pd.read_csv(path, float_precision="round_trip")


def save(data, name):
    file = HERE / (name + ".csv")
    data.to_csv(file, index=False)
    return file


def history(cases, jobs):
    hot = frame(BASE / "historical.csv")
    check(len(hot) == 266 and hot.groupby("market").model.nunique().eq(7).all(), "Historical panel")
    rows = []
    for label, case in cases.items():
        b = jobs[label][1]
        n = read(case_file(label, "history"))
        asset = case["asset"]
        line = hot[(hot.market == label) & (hot.model == NAME)].iloc[0]
        check(
            n["margin"] == n["map_margin"] == DELTA
            and n["market"] == label
            and b["hashes"] == n["hashes"],
            label,
        )
        check(n["warmup"] == WARM and n["end"] < case["date"] == n["date"] == b["date"], label)
        check(
            b["score_start"] == n["score_start"]
            and b["n_scored"] == n["n_scored"] == n["n"] - WARM,
            label,
        )
        check(all(i["success"] for i in n["runs"]) and len(n["runs"]) == 2, label)
        check(n["max_daily_gap"] < 1e-7 and n["map_gap"] < 5e-5, label)
        if asset != "SPX":
            check(n["year"] == b["year"] and n["replay_gap"] < 1e-7, label)
        np.testing.assert_allclose(b["mean_score"], line.new_score, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            [sum(n["components"]), (n["mean_score"] - b["mean_score"]) * n["n_scored"]],
            n["gain"],
            rtol=0,
            atol=1.0e-8,
        )
        row = dict(
            market=label,
            asset=asset,
            date=b["date"],
            example=line.example,
            year=b["year"],
            start=n["start"],
            end=n["end"],
            scored_from=n["score_start"],
            scored=n["n_scored"],
            delta_log_score=n["gain"],
            delta_mean_score=n["mean_score"] - b["mean_score"],
            delta_returns=n["components"][0],
            delta_rv=n["components"][1],
            delta_index=n["components"][2],
            map_gap=n["map_gap"],
            fine_change=n["fine_change"],
            max_daily_gap=n["max_daily_gap"],
            start_gap=abs(n["runs"][0]["score"] - n["runs"][1]["score"]),
            prior_change=n.get("prior_change"),
            replay_gap=n.get("replay_gap"),
        )
        for rec, prefix in [(b, "old_"), (n, "new_")]:
            p = rec["parameters"]
            phys = metrics(p["a"], p["c"], p["nu"])
            q = metrics(p["a"], p["c_Q"], p["nu"])
            if rec is n:
                check(phys["alpha"] >= FLOOR - 1.0e-12 and q["alpha"] >= FLOOR - 1.0e-12, label)
                check(p["c_Q"] >= spx.lower_c(p["nu"], DELTA, p["rho"]) - 1.0e-12, label)
                check(
                    p["a"] == n["speed"] and phys == n["stationary"] and q == n["index_stationary"],
                    label,
                )
            vals = dict(
                **p,
                alpha=phys["alpha"],
                index_alpha=q["alpha"],
                rms=phys["rms"],
                cv=phys["cv_variance"],
                implied_L=phys["implied_level"],
                mean_score=rec["mean_score"],
                half_life=b["year"] * np.log(2) / p["a"],
            )
            row.update({prefix + k: v for k, v in vals.items()})
        row["delta_a"] = row["new_a"] - row["old_a"]
        row["p_floor"] = row["new_alpha"] <= FLOOR + 1.0e-7
        row["index_floor"] = row["new_index_alpha"] <= FLOOR + 1.0e-7
        rows.append(row)
    hist = pd.DataFrame(rows)
    rank = (
        hot[["market", "asset", "date", "model", "example", "new_score"]]
        .rename(columns={"new_score": "old_score"})
        .copy()
    )
    rank["new_score"] = rank.old_score
    sel = rank.model == NAME
    rank.loc[sel, "new_score"] = rank.loc[sel, "market"].map(
        hist.set_index("market").new_mean_score
    )
    for v in ("old", "new"):
        rank[v + "_rank"] = (
            rank.groupby("market")[v + "_score"].rank(ascending=False, method="min").astype(int)
        )
    np.testing.assert_array_equal(rank.old_rank, hot.new_rank)
    hist = hist.merge(
        rank.loc[sel, ["market", "old_rank", "new_rank"]], on="market", validate="one_to_one"
    )
    summary = []
    for s, g in scopes(hist):
        summary.append(
            dict(
                asset=s,
                n=len(g),
                p_floor=g.p_floor.sum(),
                index_floor=g.index_floor.sum(),
                min_p_alpha=g.new_alpha.min(),
                min_index_alpha=g.new_index_alpha.min(),
                mean_gain=g.delta_log_score.mean(),
                max_abs_gain=g.delta_log_score.abs().max(),
                max_abs_da=g.delta_a.abs().max(),
                changes=(g.old_rank != g.new_rank).sum(),
                **{
                    x: g[x].mean()
                    for x in [
                        "old_a",
                        "new_a",
                        "old_c",
                        "new_c",
                        "old_c_Q",
                        "new_c_Q",
                        "old_rms",
                        "new_rms",
                        "old_rank",
                        "new_rank",
                        "old_nu",
                        "new_nu",
                        "old_rho",
                        "new_rho",
                    ]
                },
            )
        )
    agg = pd.DataFrame(summary)
    print(agg.iloc[:, :10].round(8).to_string(index=False))
    return (
        hist,
        rank,
        [
            save(hist, "history_comparison"),
            save(agg, "history_summary"),
            save(rank, "historical_ranks"),
        ],
    )


def scopes(panel):
    for asset in [*ASSETS, "All"]:
        yield asset, (panel if asset == "All" else panel[panel.asset == asset])


def combined(hist, ranks, cases):
    prior = read(BASE / "fits.json")["fits"]
    check(len(prior) == 266, "Baseline")
    details = []
    opt = []
    expiries = []
    prices = frame(HERE / "fixed_prices.csv").set_index("market")
    for label, item in cases.items():
        hp = case_file(label, "history")
        r = read(case_file(label, "options"))
        k = label + "/" + NAME
        old = prior[k]
        spx.validate(r, DELTA, read(hp), core.digest(hp), old)
        before = audit.option_row(OLD, old, old, 0.0)
        after = audit.option_row(NEW, r, old, DELTA)
        expected = hist[hist.market == label].iloc[0]
        check(
            expected.new_a == after["a"]
            and expected.old_a == before["a"]
            and item["date"] == r["date"],
            label,
        )
        b = prices.loc[label]
        np.testing.assert_allclose(
            [b.original, b.old_a, b.updated_a],
            [before[A], before["a"], after["a"]],
            atol=1e-7,
            rtol=0,
        )
        m = dict(
            market=label,
            asset=item["asset"],
            date=item["date"],
            example=expected.example,
            quotes=before["quotes"],
            old_below=before["alpha"] < FLOOR - 1e-12,
            bind=after["moment_bind"],
            near=after["alpha"] <= FLOOR + 2.0e-5,
            speed_only=b.speed_only,
            apply_floor=b.apply_floor,
            speed_change=b.speed_change,
            floor_change=b.floor_change,
            refit_change=after[A] - b.apply_floor,
            max_iv_change_pp=after["max_iv_change_pp"],
            solve_seconds=sum(run["seconds"] for att in r["attempts"] for run in att["runs"]),
        )
        for p, t in [("old_", before), ("new_", after)]:
            m.update(
                {
                    p + u: v
                    for u, v in t.items()
                    if u
                    not in (
                        "market",
                        "date",
                        "case",
                        "quotes",
                        "moment_bind",
                        "margin",
                        "seconds",
                        "max_iv_change_pp",
                    )
                    and not u.startswith("delta_")
                }
            )
        for f in [A, R, H, "a", "rho", "nu", "sigma0", "c", "alpha", "rms"]:
            m["delta_" + f] = after[f] - before[f]
        opt.append(m)
        surf = core.surface(study.HERE, label)
        for order, (ttm, g) in enumerate(surf.selected.reset_index(drop=True).groupby("ttm"), 1):
            sub = dict(
                market=label,
                asset=item["asset"],
                date=item["date"],
                expiry=order,
                ttm=ttm,
                quotes=len(g),
            )
            for fitrow, p in [(old, "old_"), (r, "new_")]:
                e = (np.asarray(fitrow["iv"])[g.index] - g.mid_iv.to_numpy()) * 100
                sub[p + A] = np.sqrt(np.average(e**2, weights=g.vega))
            sub["delta_" + A] = sub["new_" + A] - sub["old_" + A]
            sub["delta_mse_share"] = 0.25 * (sub["new_" + A] ** 2 - sub["old_" + A] ** 2)
            expiries.append(sub)
        for key, val in prior.items():
            if val["market"] != label:
                continue
            scores = previous.metrics(surf, val)
            check(
                val["asset"] == item["asset"]
                and val["date"] == item["date"]
                and val["status"] == "validated",
                key,
            )
            for scenario in [OLD, PART, NEW]:
                replace = key == k and (
                    scenario == NEW or (scenario == PART and item["asset"] == "SPX")
                )
                vals = [after[f] for f in (A, R, H)] if replace else scores
                details.append(
                    dict(
                        scenario=scenario,
                        market=label,
                        asset=item["asset"],
                        date=item["date"],
                        model=val["model"],
                        example=expected.example,
                        quotes=val["quotes"],
                        **dict(zip([A, R, H], vals, strict=True)),
                    )
                )
    data = pd.DataFrame(details)
    check(
        len(data) == 798 and data.groupby(["market", "scenario"]).model.nunique().eq(7).all(),
        "Panel",
    )
    for f in (A, R, H):
        data["rank_" + f] = (
            data.groupby(["scenario", "market"])[f].rank(method="min", ascending=f != H).astype(int)
        )
    six = data[data.model != "Gaussian"]
    data["rank_six"] = six.groupby(["scenario", "market"])[A].rank(method="min")
    data = data.merge(
        ranks[["market", "model", "old_rank", "new_rank", "old_score", "new_score"]],
        on=["market", "model"],
        validate="many_to_one",
    )
    data["historical_rank"] = np.where(
        (data.scenario == OLD) | ((data.scenario == PART) & (data.asset != "SPX")),
        data.old_rank,
        data.new_rank,
    )
    data["historical_score"] = np.where(
        (data.scenario == OLD) | ((data.scenario == PART) & (data.asset != "SPX")),
        data.old_score,
        data.new_score,
    )
    data = data.drop(columns=["old_score", "new_score", "old_rank", "new_rank"])
    options = pd.DataFrame(opt)
    for scenario, p in [(OLD, "old_"), (NEW, "new_")]:
        subset = data[data.scenario == scenario]
        for col in ["rank_" + A, "rank_six", "rank_" + R, "rank_" + H]:
            options[p + col] = options.market.map(
                subset[subset.model == NAME].set_index("market")[col]
            )
            options[p + "winning_" + col] = options.market.map(
                subset[subset[col] == 1].drop_duplicates("market").set_index("market").model
            )
    expiry = pd.DataFrame(expiries)
    check(
        len(options) == 38 and options.quotes.sum() == 2665 and len(expiry) == 152, "Panel counts"
    )
    for p in ("old_", "new_"):
        np.testing.assert_allclose(
            options.set_index("market")[p + A].sort_index() ** 2,
            (expiry[p + A] ** 2).groupby(expiry.market).mean(),
            rtol=0,
            atol=1e-10,
        )
    np.testing.assert_allclose(
        options["delta_" + A],
        options.speed_change + options.floor_change + options.refit_change,
        atol=1e-7,
        rtol=0,
    )
    return data, options, expiry


def summaries(data, options):
    records = []
    for s, g in scopes(data):
        for (sc, m), part in g.groupby(["scenario", "model"]):
            records.append(
                dict(
                    scope=s,
                    scenario=sc,
                    model=m,
                    n=len(part),
                    **{x: part[x].mean() for x in [A, R, H]},
                    mean_rank=part.rank_rmse_pp.mean(),
                    wins=(part.rank_rmse_pp == 1).sum(),
                    wins_six=(part.rank_six == 1).sum() if m != "Gaussian" else None,
                    relative_wins=(part.rank_relative_pct == 1).sum(),
                    coverage_wins=(part.rank_coverage_pct == 1).sum(),
                    median_rmse=part.rmse_pp.median(),
                    mean_history_rank=part.historical_rank.mean(),
                    history_wins=(part.historical_rank == 1).sum(),
                )
            )
    result = pd.DataFrame(records)
    for f, col in [
        (A, "model_rank"),
        (R, "relative_rank"),
        (H, "coverage_rank"),
        ("mean_history_rank", "history_rank"),
    ]:
        result[col] = (
            result.groupby(["scope", "scenario"])[f]
            .rank(method="min", ascending=f != H)
            .astype(int)
        )
    previous_summary = frame(BASE / "model_summary.csv")
    spx_summary = frame(spx.HERE / "model_summary.csv")
    for _, row in result.iterrows():
        if row.scenario == OLD:
            prior = previous_summary[
                (previous_summary.asset == row.scope) & (previous_summary.model == row.model)
            ].iloc[0]
            for col in (A, R, H, "wins", "median_rmse", "mean_rank"):
                np.testing.assert_allclose(
                    row[col],
                    prior["new_" + ("avg_rank" if col == "mean_rank" else col)],
                    atol=1e-11,
                    rtol=0,
                )
        if row.scenario == PART and row.scope in ("SPX", "All"):
            ref = spx_summary[
                (spx_summary.scope == row.scope)
                & (spx_summary.model == row.model)
                & (spx_summary.case == "α ≥ 2.01")
            ].iloc[0]
            for col in (A, R, H, "mean_rank", "wins", "model_rank"):
                np.testing.assert_allclose(row[col], ref[col], rtol=0, atol=1.0e-11)
    rows = []
    for s, o in scopes(options):
        rows.append(
            dict(
                scope=s,
                n=len(o),
                quotes=o.quotes.sum(),
                old_below=o.old_below.sum(),
                binding=o.bind.sum(),
                near=o.near.sum(),
                winner_changes=(o.old_winning_rank_rmse_pp != o.new_winning_rank_rmse_pp).sum(),
                winner_changes_six=(o.old_winning_rank_six != o.new_winning_rank_six).sum(),
                rank_changes=(o.old_rank_rmse_pp != o.new_rank_rmse_pp).sum(),
                **{
                    u: o[u].mean()
                    for u in [
                        "old_" + A,
                        "new_" + A,
                        "delta_" + A,
                        "old_" + R,
                        "new_" + R,
                        "old_" + H,
                        "new_" + H,
                        "speed_change",
                        "floor_change",
                        "refit_change",
                        "old_alpha",
                        "new_alpha",
                        "old_rank_rmse_pp",
                        "new_rank_rmse_pp",
                    ]
                },
            )
        )
    asset = pd.DataFrame(rows)
    print(asset.iloc[:, :12].round(6).to_string(index=False))
    print(
        result[(result.scope == "All") & (result.scenario == NEW)]
        .sort_values("model_rank")
        .round(5)
        .to_string(index=False)
    )
    return result.sort_values(["scope", "scenario", "model_rank"]), asset


class Locals(Enum):
    HISTORY = "history"
    ALL = "all"


def run_local(local=Locals.ALL):
    cases, jobs, hashes = sources()
    check(hashes == read(INPUTS), "Frozen inputs changed")
    if local == Locals.ALL:
        fit.run_local(fit.Locals.VERIFY)
        audit.verify_hashes(HERE / "price_checks.json")
    hist, rank, outputs = history(cases, jobs)
    if local == Locals.HISTORY:
        return
    tests = audit.round_trip()
    data, options, expiries = combined(hist, rank, cases)
    result, asset = summaries(data, options)
    outputs.extend(
        [
            save(data, "panel"),
            save(options, "options_comparison"),
            save(expiries, "expiries"),
            save(result, "model_summary"),
            save(asset, "asset_summary"),
        ]
    )
    inputs = hf.digests(
        [
            Path(__file__),
            Path(audit.__file__),
            fit.RECORD,
            HERE / "price_checks.json",
            spx.HERE / "model_summary.csv",
        ]
    )
    write(SUMMARY, dict(inputs=inputs, outputs=hf.digests(outputs), round_trips=tests))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", nargs="?", choices=[c.value for c in Locals], default="all")
    run_local(Locals(cli.parse_args().task))
