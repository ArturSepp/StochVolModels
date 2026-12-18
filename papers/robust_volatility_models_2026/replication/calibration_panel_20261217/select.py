"""W3. Rank every screened surface, keeping unverified cells visible and unscored."""

from __future__ import annotations

from enum import Enum, auto
import json

import numpy as np
import pandas as pd

from .design import HERE, REUSE, TOL, archive, core, score, write_json
from .study import CAP, FREE, GAPS, OUT, cases, metrics, restrictions

EXAMPLES = ["SPXW", "GLD 2024-03-28", "TLT+", "BTC Mar"]
NONPOSITIVE = ["ExpOU", "Linear", "GARCH"]
BOTH = [m for m in core.MODELS if m not in NONPOSITIVE]


def annotate(data: dict) -> None:
    """Apply the 16 December relative-box definition, retaining tighter engine flags."""
    for section in ("fits", "reference"):
        for r in data[section].values():
            if "x" not in r:
                continue
            m = r["model"]
            strict = r.setdefault("solver_limits", r["active_limits"])
            tags = {}
            for name, value, low, high in zip(core.fields(m), r["x"], *r["bounds"], strict=True):
                for side, edge in (("lower", low), ("upper", high)):
                    if abs(value-edge)/(high-low) >= 1e-4:
                        continue
                    kind = "box"
                    if side == "upper" and (
                        (name == "rho" and m in ("ExpOU", "GARCH")) or
                        (name == "beta" and (m == "Linear" or edge == r["physical"]["kappa2"]))
                    ):
                        kind = "martingale"
                    elif name == "rho" and side == "lower":
                        kind = "correlation"
                    tags[name+"."+side] = kind
            if r["usage"] is not None and CAP-r["usage"] < 1e-6:
                tags["usage.upper"] = "moment"
            if r["impose_feller"] and CAP-r["feller_usage"] < 1e-6:
                tags["feller_usage.upper"] = "feller"
            if "rho_nu.upper" in strict:
                tags["rho_nu.upper"] = "martingale"
            r["active_limits"] = tags
    data["limit_policy"] = dict(
        relative_box_distance=1e-4,
        usage_distance=1e-6,
        source="calibration_review_20261216/relative.py:limits",
    )


def quote_audit(data: dict) -> tuple[float, list[str]]:
    """Rebuild the five-delta sample, vega weights and three metrics from raw columns."""
    from scipy.special import ndtr
    pool = pd.read_csv(HERE / "quotes.csv", float_precision="round_trip")
    changes = []
    largest = 0.
    for market, d in cases().items():
        if d["excluded"]:
            continue
        q = pool.loc[pool.market == market].copy()
        q["mid"] = (q.ask_iv+q.bid_iv)/2
        sd = q.mid*np.sqrt(q.ttm)
        d1 = np.log(q.forward_price/q.strike)/sd+.5*sd
        q["vega"] = np.sqrt(q.ttm)*np.exp(-.5*d1**2)
        q = q.loc[abs(ndtr(d1)-q.optiontype.eq("P").astype(float)) > .05]
        core.require(q.groupby("ttm").size().tolist() == d["counts"], market)
        core.require(q.contract.tolist() == core.surface(HERE, market).selected.contract.tolist(), market)
        weights = .25*q.vega/q.groupby("ttm").vega.transform("sum")
        groups = []
        for model in core.MODELS:
            r = data["fits"][market+"/"+model]
            if r["status"] != "validated":
                continue
            iv = np.array(r["iv"])
            inside = (iv >= q.bid_iv) & (iv <= q.ask_iv)
            estimates = (
                100*np.sqrt(np.average((iv-q.mid)**2, weights=weights)),
                100*np.sqrt(np.average((iv/q.mid-1)**2, weights=weights)),
                100*np.average(inside, weights=weights),
            )
            largest = max(largest, *(abs(a-r[k]) for a, k in zip(estimates, core.METRICS)))
            error = np.asarray(r["reference_iv"])-q.mid.values
            groups.append(dict(
                model=model,
                A_IV=r["rmse_pp"],
                R_IV=r["relative_pct"],
                reference_A_IV=100*np.sqrt(np.average(error**2, weights=weights)),
                reference_R_IV=100*np.sqrt(np.average((error/q.mid.values)**2, weights=weights)),
            ))
        for col in ("A_IV", "R_IV"):
            primary = [row["model"] for row in sorted(groups, key=lambda row: row[col])]
            reference = [row["model"] for row in sorted(groups, key=lambda row: row["reference_"+col])]
            if primary != reference:
                changes.append(market+"/"+col)
    core.require(largest < 1e-8, "Independent score reconstruction")
    return largest, changes


def feller_cost(data: dict) -> pd.DataFrame:
    rows = []
    for market in [*core.MARKETS, FREE.split("/")[0]]:
        key = market+"/Heston"
        fit = data["fits"][key]
        ref = data["reference"][key] if key == FREE else archive()[key]
        core.require(fit["bounds"] == ref["bounds"] and fit["physical"] == ref["physical"], key)
        ok = fit["status"] == ref["status"] == "validated"
        a = fit["rmse_pp"] if fit["status"] == "validated" else np.nan
        b = ref["rmse_pp"] if ref["status"] == "validated" else np.nan
        v = ref.get("x")
        usage = v[3]**2/(2*ref["physical"]["kappa"]*v[1]) if v is not None else np.nan
        rows.append(dict(
            market=market,
            date=fit["date"],
            status="validated" if ok else "review",
            reference="new" if key == FREE else "archived",
            reference_key=key,
            with_feller_pp=a,
            without_feller_pp=b,
            difference_pp=a-b,
            feller_usage=fit.get("feller_usage"),
            reference_usage=usage,
            K5=bool(ok and b <= a+1e-5),
        ))
    return pd.DataFrame(rows)


def rank_all(table: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    gold_class = gold.set_index("date")["class"].to_dict()
    observations = []
    for market, g in table.groupby("market", sort=False):
        d = cases()[market]
        z = g.set_index("model").loc[list(core.MODELS)]
        a, r = z.A_IV, z.R_IV
        complete = bool(z.status.eq("validated").all())
        row = dict(
            market=market,
            date=d["date"],
            asset=d["asset"],
            skew_class=d["skew_class"],
            dependence_class=gold_class[d["date"]] if d["asset"] == "GLD" else "",
            example=market in EXAMPLES,
            complete=complete,
            review="|".join(z.index[z.status != "validated"]),
        )
        if d["asset"] == "GLD":
            row["candidate"] = row["dependence_class"] == "positive"
        else:
            row["candidate"] = d["skew_class"] == ("negative" if d["asset"] == "SPX" else "positive")
        for name, values in (("A_IV", a), ("R_IV", r)):
            ranks = values.rank(method="min")
            for m, rank in ranks.items():
                row[f"{name}_{m}"] = rank
            row[name+"_winner"] = values.idxmin() if complete else ""
            row[name+"_first"] = complete and ranks["Quadratic"] == 1
        others = a.drop("Quadratic")
        row.update(
            logsv_pp=a.Quadratic,
            best_other=others.idxmin() if others.notna().all() else "",
            minus_best_other_pp=a.Quadratic-others.min(skipna=False),
            minus_heston_pp=a.Quadratic-a.Heston,
            minus_gaussian_pp=a.Quadratic-a.Gaussian,
            active_limits=z.loc["Quadratic", "active_limits"],
        )
        observations.append(row)
    return pd.DataFrame(observations).sort_values(["asset", "date"])


def counts(ranks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for asset in ["all", "SPX", "GLD", "TLT", "BTC"]:
        base = ranks if asset == "all" else ranks.loc[ranks.asset == asset]
        for sign in ("all", "positive", "negative", "mixed"):
            z = base if sign == "all" else base.loc[base.skew_class == sign]
            rows.append(dict(
                asset=asset,
                skew_class=sign,
                surfaces=len(z),
                complete=z.complete.sum(),
                A_IV_first=z.A_IV_first.sum(),
                R_IV_first=z.R_IV_first.sum(),
                below_heston=(z.minus_heston_pp < 0).sum(),
                below_gaussian=(z.minus_gaussian_pp < 0).sum(),
                heston_pairs=z.minus_heston_pp.count(),
                gaussian_pairs=z.minus_gaussian_pp.count(),
            ))
    return pd.DataFrame(rows)


def positive_comparison(table: pd.DataFrame) -> pd.DataFrame:
    z = table.loc[table.skew_class == "positive"]
    a = z.pivot(index="market", columns="model", values="A_IV")
    other = a[BOTH].min(axis=1, skipna=False)
    frame = a[NONPOSITIVE].copy()
    frame["best_other"] = a[BOTH].idxmin(axis=1).where(other.notna(), "")
    frame["best_other_pp"] = other
    for m in NONPOSITIVE:
        frame[m+"_excess_pp"] = a[m]-other
    return frame.reset_index()


def audit(data: dict, table: pd.DataFrame, costs: pd.DataFrame, gold: pd.DataFrame) -> dict:
    replay = pd.read_csv(HERE / "replay.csv")
    maxima = replay.filter(like="_abs_diff").max().to_dict()
    core.require(set(data["reference"]) == {FREE}, "Unexpected unrestricted fit")
    expected = {m+"/"+n for m, d in cases().items() if not d["excluded"] for n in core.MODELS}
    core.require(set(data["fits"]) == expected, "Incomplete or changed panel")
    for file, sha in data["fingerprint"].items():
        core.require(core.digest(HERE / file) == sha, file)
    reviews, failures, retries = [], [], []
    for section in ("fits", "reference"):
        for key, r in data[section].items():
            ident = key if section == "fits" else key+" unrestricted"
            if len(r["attempts"]) > 1:
                retries.append(ident)
            for i, attempt in enumerate(r["attempts"]):
                for j, run in enumerate(attempt["runs"]):
                    if not run["success"] and not run["identical"]:
                        failures.append(dict(
                            fit=ident,
                            attempt=i+1,
                            start=j+1,
                            nfev=run["nfev"],
                            message=run["message"],
                            loss=run["loss"],
                        ))
            if r["status"] == "review":
                reviews.append(ident)
                core.require(len(r["attempts"]) == 2 and "rmse_pp" not in r, ident)
                continue
            core.require(r["status"] == "validated" and max(r[c] for c in GAPS) < TOL, ident)
            x = np.array(r["x"])
            facts = restrictions(r, x)
            core.require(facts["active_limits"] == r["solver_limits"], ident)
            s = core.surface(HERE, r["market"])
            iv = np.array(r["iv"])
            check = score(s, iv)
            core.require(len(iv) == r["quotes"] == len(s.selected), ident)
            np.testing.assert_allclose(np.max(abs(iv-r["reference_iv"]))*100,
                                       r["reference_gap_pp"], atol=1e-10)
            for k in core.METRICS:
                core.require(abs(check[k]-r[k]) < 1e-8, ident)
            if r["model"] == "Heston":
                core.require(r["impose_feller"] == (section == "fits"), ident)
    pd.DataFrame(failures, columns=[
        "fit", "attempt", "start", "nfev", "message", "loss",
    ]).to_csv(HERE / "failed_starts.csv", index=False)
    panel = gold.loc[gold.panel]
    k2 = table.loc[table.model == "Heston", "feller_usage"].max()
    moment = table.usage.max()
    c3 = table.loc[table.market.isin(["GLD 2024-03-28", "TLT+"]) & table.model.isin(NONPOSITIVE)]
    edges = c3.active_limits.apply(lambda s: "martingale" in json.loads(s).values())
    k4 = pd.read_csv(HERE / "screen.csv")
    return dict(
        C1=bool(len(panel) == 8 and panel.C1.eq(True).all()),
        C1_gap_pp=panel.max_gap_pp.max(),
        C2=bool((costs.loc[costs.reference == "archived", "difference_pp"] >= 0).all()),
        C3=bool(len(edges) == 6 and edges.all()),
        K1=bool(set(replay.key) == set(REUSE) and max(maxima.values()) <= 1e-8),
        K1_maxima=maxima,
        K2=bool(max(k2, moment) <= CAP+1e-12),
        K2_max_feller=k2,
        K2_max_moment=moment,
        K3=bool(table.loc[table.status == "validated", list(GAPS)].max().max() < TOL),
        K3_maxima=table[list(GAPS)].max().to_dict(),
        K4=bool(set(k4.market) == set(cases()) and len(k4) == 38
                and set(k4.loc[k4.excluded.isna(), "market"]) == set(table.market)),
        K5=bool(costs.K5.all()),
        review=reviews,
        retries=retries,
        failed_starts=failures,
        validated=int(table.status.eq("validated").sum()),
    )


def select() -> None:
    data = core.read(OUT)
    annotate(data)
    table = metrics(data["fits"])
    gold = pd.read_csv(HERE / "gld_dependence.csv")
    other = pd.read_csv(HERE / "gld_other_dates.csv")
    cost = feller_cost(data)
    checks = audit(data, table, cost, gold)
    checks["independent_score_max_diff"], checks["reference_rank_changes"] = quote_audit(data)
    write_json(OUT, data)
    table.to_csv(HERE / "surface_metrics.csv", index=False)
    ranks = rank_all(table, pd.concat([gold, other], ignore_index=True))
    cost.to_csv(HERE / "heston_feller_cost.csv", index=False)
    ranks.to_csv(HERE / "ranks.csv", index=False)
    first = ranks.loc[ranks.A_IV_first, [
        "asset", "market", "date", "skew_class", "logsv_pp", "best_other",
        "minus_best_other_pp", "active_limits", "R_IV_Quadratic",
    ]].copy()
    first["lead_pp"] = -first.pop("minus_best_other_pp")
    first.to_csv(HERE / "logsv_first.csv", index=False)
    summary = counts(ranks)
    summary.to_csv(HERE / "counts.csv", index=False)
    candidates = ranks.loc[ranks.candidate, [
        "asset", "market", "date", "skew_class", "dependence_class", "example",
        "complete", "A_IV_Quadratic", "R_IV_Quadratic", "logsv_pp", "minus_best_other_pp",
    ]]
    candidates.to_csv(HERE / "candidates.csv", index=False)
    positive_comparison(table).to_csv(HERE / "positive_skews.csv", index=False)
    active = table.loc[table.active_limits.str.contains(r"(?:theta|target_vol|sigma0|initial_vol|v0)\.")]
    active.to_csv(HERE / "level_limits.csv", index=False)
    write_json(HERE / "checks.json", checks)
    print(summary.loc[summary.skew_class == "all"].to_string(index=False))
    print(checks)


class Locals(Enum):
    SELECT = auto()


def run_local(local: Locals = Locals.SELECT) -> None:
    if local != Locals.SELECT:
        raise ValueError(local)
    select()


if __name__ == "__main__":
    run_local()
