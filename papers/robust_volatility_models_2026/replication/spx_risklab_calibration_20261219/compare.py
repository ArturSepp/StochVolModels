"""Audit and compare two SPX panels without altering the original study files."""

from __future__ import annotations

import json
from enum import Enum, auto

import numpy as np
import pandas as pd

from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core
from .calibrate import HERE, OUT, ROOT, inputs, verify_completed

NAMES = {
    "Quadratic": "Quadratic LogSV", "ExpOU": "Exponential OU", "Linear": "Linear LogSV",
    "Gaussian": "Signed Gaussian", "GARCH": "GARCH diffusion",
    "Heston": "Heston", "ThreeHalves": "3/2",
}
SCORES = dict(zip(("A", "R", "H"), core.METRICS, strict=True))


def verify(records: dict, baseline: dict, cases: dict) -> dict:
    """Check speed assignment, both numerical references and regenerated weights."""
    fits = records["fits"]
    keys = {market + "/" + m for market in cases for m in core.MODELS}
    core.require(set(fits) == keys and len(keys) == 63, "Expected 63 fits")
    runs = []
    for key, row in fits.items():
        market, model = key.split("/")
        old = baseline["fits"][key]
        core.require(row["status"] == "validated" and not row["reused"], key)
        h = cases[market]["physical"]
        core.require(row["physical"] == h and row["source"] == cases[market]["source"], key)
        core.require(row["quotes"] == old["quotes"] == sum(cases[market]["counts"]), key)
        core.require(row["impose_feller"] == (model == "Heston"), key)
        bounds = np.array(old["bounds"])
        if model == "ThreeHalves":
            bounds[1, 3] = 12 / h["theta"]
        np.testing.assert_allclose(row["bounds"], bounds, rtol=0, atol=1e-12)
        p = row["parameters"]
        if model == "Quadratic":
            np.testing.assert_equal([p["kappa1"], p["kappa2"]], [h["kappa1"], h["kappa2"]])
        else:
            k = h["kappa1"] + h["kappa2"] * h["theta"]
            field = {"ThreeHalves": "a", "Linear": "kappa1"}.get(model, "kappa")
            core.require(p[field] == k, key)
        checked = study.restrictions(row, np.asarray(row["x"]))
        core.require(checked["parameters"] == p, key)
        core.require(max(row[k] for k in study.GAPS) < design.TOL, key)
        last = row["attempts"][-1]
        best = min(r["loss"] for r in last["runs"] if r["success"])
        core.require(last["runs"][last["winner"]-1]["loss"] == best, key)
        for attempt in row["attempts"]:
            core.require(len(attempt["runs"]) == 2, key)
            for i, run in enumerate(attempt["runs"], 1):
                runs.append((key, i, run))
    # Reuse the independent raw quote audit on the complete study, substituting only SPX.
    error, rank_changes = select.quote_audit({"fits": baseline["fits"] | fits})
    table = study.metrics(fits)
    return dict(
        fits=len(fits), surfaces=len(cases), selected=sum(sum(v["counts"]) for v in cases.values()),
        raw=sum(len(core.surface(design.HERE, label).quotes) for label in cases),
        distinct_starts=sum(not r["identical"] for _, _, r in runs),
        identical_starts=sum(r["identical"] for _, _, r in runs),
        failed_starts=[f"{key}/{i}" for key, i, r in runs if not r["success"]],
        retries=[k for k, v in fits.items() if len(v["attempts"]) > 1],
        gap_max_pp={field: float(table[field].max()) for field in study.GAPS},
        replay_max={field: max(v["replay_difference"][field] for v in fits.values())
                    for field in (*core.METRICS, "max_iv_pp")},
        max_feller=float(table.feller_usage.max()), max_moment=float(table.usage.max()),
        max_score_reconstruction_error=error, independent_rank_changes=rank_changes,
        methods=table.groupby("method").size().to_dict(), sessions=records["sessions"],
    )


def scores(fits: dict) -> pd.DataFrame:
    """Use full precision for all ranks, including descending coverage."""
    values = []
    for key, row in sorted(fits.items()):
        core.require(row["status"] == "validated", key)
        fields = {name: row[k] for name, k in SCORES.items()}
        values.append(dict(
            market=row["market"], date=row["date"], asset=row["asset"], model=row["model"],
            quotes=row["quotes"], **fields, interior=not row["active_limits"],
            limits=json.dumps(row["active_limits"], sort_keys=True),
            rms_vol=row["stationary_rms_vol"], **{k+"_P": v for k, v in row["physical"].items()},
            **{"fit_"+k: v for k, v in row["parameters"].items()},
        ))
    frame = pd.DataFrame(values)
    for metric in SCORES:
        frame[metric+"_rank"] = frame.groupby("market")[metric].rank(
            method="min", ascending=metric != "H").astype(int)
    pos = frame.model != "Gaussian"
    frame["first_positive_state"] = pos & frame.A.eq(frame.A.where(pos).groupby(frame.market)
                                                    .transform("min"))
    return frame


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    """Every surface contributes one observation to each model mean."""
    rows = []
    for model, g in frame.groupby("model"):
        row = dict(model=model, median_A=g.A.median(), interior=int(g.interior.sum()),
                   first_positive_state=int(g.first_positive_state.sum()))
        for metric in SCORES:
            rank = g[metric+"_rank"]
            row["mean_"+metric] = g[metric].mean()
            row["mean_"+metric+"_rank"] = rank.mean()
            row["first_"+metric] = int(rank.eq(1).sum())
        rows.append(row)
    ans = pd.DataFrame(rows)
    for metric in SCORES:
        ans["rank_by_mean_"+metric] = ans["mean_"+metric].rank(
            method="min", ascending=metric != "H").astype(int)
    return ans


def pair(old: pd.DataFrame, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Align on market and model before computing new minus old."""
    out = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
    core.require(len(out) == len(new) == len(old), "Pairing")
    for col in old:
        if col in keys or not pd.api.types.is_numeric_dtype(old[col]) or old[col].dtype == bool:
            continue
        if col in new:
            out[col+"_change"] = out[col+"_new"] - out[col+"_old"]
    return out


def winners(pairs: pd.DataFrame) -> pd.DataFrame:
    """Record winners, runner-up gaps and paired losses of quadratic LogSV."""
    rows = []
    for date, g in pairs.groupby("date"):
        row = dict(date=date, quotes=int(g.quotes.iloc[0]))
        for version in ("old", "new"):
            for metric in SCORES:
                col = metric+"_"+version
                order = g.set_index("model")[col].sort_values(ascending=metric != "H")
                row[col+"_first"], row[col+"_second"] = order.index[:2]
                row[col+"_lead"] = abs(order.iloc[1] - order.iloc[0])
                row[col+"_value"] = order.iloc[0]
            for m in ("Heston", "Gaussian", "ExpOU"):
                vals = g.set_index("model")["A_"+version]
                row["quadratic_minus_"+m+"_"+version] = vals.Quadratic - vals[m]
        rows.append(row)
    return pd.DataFrame(rows)


def expiry_errors(old: dict, new: dict) -> pd.DataFrame:
    """Within-expiry weighted RMSE. The mean of its squares is the surface MSE."""
    rows = []
    for key, fit in sorted(new.items()):
        s = core.surface(design.HERE, fit["market"])
        q = s.selected.copy()
        for tag, record in (("old", old[key]), ("new", fit)):
            q[tag] = (100 * (record["iv"] - q.mid_iv))**2
        losses = []
        for i, (ttm, g) in enumerate(q.groupby("ttm"), 1):
            np.testing.assert_allclose(g.weight.sum(), .25, rtol=0, atol=2e-15)
            a, b = np.sqrt(np.average(g[["old", "new"]], axis=0, weights=g.weight))
            losses.append((a, b))
            rows.append(dict(date=fit["date"], model=fit["model"], expiry=i,
                             days=ttm*365, quotes=len(g), A_old=a, A_new=b, A_change=b-a))
        np.testing.assert_allclose(np.sqrt(np.mean(np.square(losses), axis=0)),
                                   [old[key]["rmse_pp"], fit["rmse_pp"]], atol=1e-12, rtol=0)
    return pd.DataFrame(rows)


def draw(pairs: pd.DataFrame, summary: pd.DataFrame) -> None:
    """Show all paired rankings and the magnitude of changes in surface RMSE."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib as mpl

    models = summary.model.tolist()
    dates = sorted(pairs.date.unique())
    cells = pairs.set_index(["date", "model"])
    norm = TwoSlopeNorm(vmin=-.10, vcenter=0., vmax=.10)
    cmap = mpl.colormaps["BrBG_r"].resampled(256)
    fig = plt.figure(figsize=(13.6, 7.2), facecolor="white")
    ax = fig.add_axes([.111, .195, .86, .585])
    ax.set(xlim=(0, 7), ylim=(9, 0))
    for i, date in enumerate(dates):
        for j, model in enumerate(models):
            r = cells.loc[(date, model)]
            z = np.clip(r.A_change, -.1, .1)
            color = cmap(norm(z))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color,
                                       edgecolor="white", linewidth=1.8))
            ink = "white" if abs(z) > .065 else "#172f39"
            changed = r.A_rank_old != r.A_rank_new
            rank = (f"{int(r.A_rank_old)} → {int(r.A_rank_new)}" if changed
                    else str(int(r.A_rank_new)))
            ax.text(j+.5, i+.34, rank, ha="center", va="center", color=ink, size=12,
                    weight="bold" if r.A_rank_new == 1 or changed else "normal")
            ax.text(j+.5, i+.72, f"{r.A_change:+.4f}", ha="center", va="center",
                    color=ink, size=9)
    for j, m in enumerate(models):
        ax.text(j+.5, -.36, NAMES[m], ha="center", va="bottom", fontsize=11, weight="bold",
                color="#132f3e")
        r = summary.loc[summary.model == m].iloc[0]
        ax.text(j+.5, -.085, f"{r.mean_A_old:.4f} → {r.mean_A_new:.4f}",
                ha="center", va="bottom", fontsize=10, color="#355663")
    for i, date in enumerate(dates):
        ax.text(-.06, i+.5, date, ha="right", va="center", fontsize=10, color="#172f39")
    ax.text(-.06, -.085, "Mean error", ha="right", va="bottom", color="#355663", fontsize=10)
    ax.axis("off")
    fig.text(.03, .931, "SPX options  /  How the Risk Lab history changes the seven fits",
             fontsize=20, color="#122d3f", weight="bold")
    fig.text(.03, .876, "Rank on each date (1 is best). Arrows mark rank changes. "
             "Below each rank is the change in vega-weighted IV RMSE, in volatility points.",
             fontsize=11, color="#385662")
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
                      cax=fig.add_axes([.35, .117, .38, .021]), orientation="horizontal",
                      ticks=[-.1, -.05, 0, .05, .1], extend="both")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9)
    fig.text(.328, .119, "Lower error", fontsize=10, color="#055a58", ha="right")
    fig.text(.754, .119, "Higher error", fontsize=10, color="#884809")
    fig.text(.03, .026, "Old → new    Oxford–Man SPX → Risk Lab SPY realised variance   |   "
             "Same 735 options across 36 expiries. Columns ordered by new mean error.",
             fontsize=10, color="#385662")
    fig.savefig(HERE / "rank_changes.png", dpi=160)
    plt.close(fig)



def control_scores(baseline: dict, data: dict) -> pd.DataFrame:
    """Separate the July start change from the change of historical speeds."""
    control = core.read(HERE / "july_control.json")
    core.require(control["fingerprint"] == data["fingerprint"], "Control inputs")
    core.require(control["environment"] == data["environment"], "Control environment")
    keys = {k for k, r in baseline["fits"].items() if r["market"] == "SPXW"}
    reused = {k for k in keys if baseline["fits"][k]["reused"]}
    core.require(len(reused) == 5 and reused == set(control["fits"]), "July controls")
    rows = []
    for key in sorted(keys):
        old = baseline["fits"][key]
        check = control["fits"].get(key, old)
        new = data["fits"][key]
        core.require(check["physical"] == old["physical"] and check["status"] == "validated", key)
        core.require(check["quotes"] == old["quotes"] == new["quotes"], key)
        row = dict(model=old["model"], refitted_control=key in reused)
        for metric, field in SCORES.items():
            row.update({metric+"_old": old[field], metric+"_control": check[field],
                        metric+"_new": new[field], metric+"_start_change": check[field]-old[field],
                        metric+"_history_change": new[field]-check[field]})
        rows.append(row)
    frame = pd.DataFrame(rows)
    for metric in SCORES:
        for tag in ("old", "control", "new"):
            col = metric+"_"+tag
            frame[col+"_rank"] = frame[col].rank(method="min", ascending=metric != "H").astype(int)
    return frame.sort_values("A_new")


def record() -> None:
    """Record the calibration inputs and checksums of the local comparison files."""
    results = core.read(OUT)
    cases, _, current = inputs()
    verify_completed(results, cases, current)
    hashes = results["fingerprint"].copy()
    ranks = design.HERE / "ranks.csv"
    hashes[ranks.relative_to(ROOT).as_posix()] = core.digest(ranks)
    files = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "run_record.json")
    artifacts = {p.name: core.digest(p) for p in files}
    controls = core.read(HERE / "july_control.json")["fits"]
    design.write_json(HERE / "run_record.json", dict(
        environment=results["environment"], input_sha256_relative_to_replication=hashes,
        output_sha256_relative_to_here=artifacts, sessions=results["sessions"],
        calibration_seconds=sum(r["wall_s"] for r in results["fits"].values()),
        control_seconds=sum(r["wall_s"] for r in controls.values()),
    ))


class Locals(Enum):
    COMPARE = auto()


def run_local(local: Locals = Locals.COMPARE) -> None:
    if local != Locals.COMPARE:
        raise ValueError(local)
    cases, baseline, hashes = inputs()
    data = core.read(OUT)
    verify_completed(data, cases, hashes)
    checks = verify(data, baseline, cases)
    before, after = baseline["fits"], data["fits"]
    old, new = scores(before), scores(before | after)
    sub = [f.loc[f.asset == "SPX"] for f in (old, new)]
    pairs = pair(*sub, ["market", "date", "asset", "model", "quotes"])
    pairs = pairs.sort_values(["date", "A_rank_new"])
    original = pd.read_csv(design.HERE / "ranks.csv").set_index("market")
    for _, r in sub[0].iterrows():
        for k in ("A", "R"):
            core.require(r[k+"_rank"] == original.loc[r.market, k+"_IV_"+r.model], "Old rank")
    summary = pair(*(aggregate(f) for f in sub), ["model"]).sort_values("mean_A_new")
    full = pair(aggregate(old), aggregate(new), ["model"]).sort_values("mean_A_new")
    tables = {"comparison": pairs, "model_summary": summary, "panel_impact": full,
              "july_start_control": control_scores(baseline, data),
              "winners": winners(pairs), "by_expiry": expiry_errors(before, after)}
    for name, table in tables.items():
        table.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n")
    checks["changes"] = {m: int(pairs[m+"_rank_change"].ne(0).sum()) for m in SCORES}
    checks["winner_changes"] = {
        m: int((tables["winners"][m+"_old_first"] != tables["winners"][m+"_new_first"]).sum())
        for m in SCORES
    }
    design.write_json(HERE / "checks.json", checks)
    draw(pairs, summary)
    record()
    print(summary[["model", "mean_A_old", "mean_A_new", "first_A_old", "first_A_new",
                   "mean_R_old", "mean_R_new", "mean_H_old", "mean_H_new"]].to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    run_local()
