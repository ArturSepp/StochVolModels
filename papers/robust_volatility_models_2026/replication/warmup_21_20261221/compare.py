"""Compare the original own-speed study with the 21-session conditional fits."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import calibrate as ca
from . import densities as den
from . import history as h

HERE, core = h.HERE, h.core
READ = core.read
MODELS = h.MODELS
ASSETS = ("SPX", "GLD", "TLT", "BTC")
NAMES = den.NAMES
REPORT = HERE / "REPORT.md"
RECORD = HERE / "run_record.json"
METRICS = ("rmse_pp", "relative_pct", "coverage_pct")


def controls():
    old = READ(ca.BASE / "fits.json")
    old["unrestricted"] = {}
    hashes = READ(ca.FREE / "run_record.json")["outputs_sha256_relative_to_here"]
    sha = core.digest(ca.BASE / "fits.json")
    for k in old["fits"]:
        if k.endswith("/Heston"):
            p = ca.FREE / "fits" / (k.replace("/", "_") + ".json")
            core.require(core.digest(p) == hashes[p.relative_to(ca.FREE).as_posix()], k)
            rec = READ(p)
            core.require(rec["inputs"] == sha, k)
            old["unrestricted"][k] = rec["fit"]
    return old


def metrics(surface, r):
    """Recompute every reported IV metric by averaging separate expiry statistics."""
    q = surface.selected.reset_index(drop=True)
    core.require(
        len(q) == r["quotes"] and q.contract.is_unique and (q.delta.abs() > 0.05).all(), r["market"]
    )
    iv = np.asarray(r["iv"])
    errs = []
    for _, g in q.groupby("ttm"):
        y = iv[g.index]
        mid = g.mid_iv.to_numpy()
        err = y - mid
        hits = (g.bid_iv.to_numpy() <= y) & (y <= g.ask_iv.to_numpy())
        errs.append(np.average(np.array([err**2, (err / mid) ** 2, hits]), weights=g.vega, axis=1))
    core.require(len(errs) == 4, r["market"])
    a, b, c = np.mean(errs, axis=0)
    scores = 100 * np.array([np.sqrt(a), np.sqrt(b), c])
    np.testing.assert_allclose(scores, [r[k] for k in METRICS], rtol=0, atol=1e-10)
    return scores


def frames(current, old):
    surfaces = {l: core.surface(h.design.HERE, l) for l in h.old.roster()}
    core.require(sum(len(s.selected) for s in surfaces.values()) == 2665, "Quote count")
    rows = []
    for section in ca.SECTIONS:
        for k, r in current[section].items():
            label, model = k.split("/")
            z = surfaces[label]
            before = old[section][k]
            a = metrics(z, before)
            b = metrics(z, r)
            diff = 100 * np.max(abs(np.array(r["iv"]) - np.asarray(r["reference_iv"])))
            fine = 100 * np.max(abs(np.array(r["iv"]) - np.asarray(r["iv_finer"])))
            np.testing.assert_allclose(
                [diff, fine], [r["reference_gap_pp"], r["grid_gap_pp"]], rtol=0, atol=1e-11
            )
            core.require(
                max(diff, fine) < h.design.TOL and r["status"] == "validated" and r["shape"], k
            )
            trial = r["attempts"][-1]
            old_speed = before["physical"]["kappa"]
            row = dict(
                section=section,
                key=k,
                market=label,
                model=model,
                asset=r["asset"],
                date=r["date"],
                example=label in den.EXAMPLES,
                quotes=len(z.selected),
                old_speed=old_speed,
                new_speed=r["own_speed"],
                method=r["method"],
                grid_gap_pp=fine,
                reference_gap_pp=diff,
                wall_s=r["wall_s"],
                old_wall_s=before["wall_s"],
                attempts=len(r["attempts"]),
                both_converged=all(v["success"] for v in trial["runs"]),
                same_start=bool(trial["runs"][-1]["identical"]),
                start_gap=abs(trial["runs"][0]["loss"] - trial["runs"][1]["loss"]),
                old_feller=before.get("feller_usage"),
                new_feller=r["feller_usage"],
            )
            for j, field in enumerate(METRICS):
                row["old_" + field] = a[j]
                row["new_" + field] = b[j]
                row["delta_" + field] = b[j] - a[j]
            for name, record in (("old", before), ("new", r)):
                row[name + "_limits"] = ", ".join(record["active_limits"])
                for field, v in record["parameters"].items():
                    if isinstance(v, (int, float)):
                        row[name + "_param_" + field] = v
            rows.append(row)
    allfits = pd.DataFrame(rows)
    main = allfits[allfits.section == "fits"].copy()
    core.require(len(main) == 266 and main.groupby("market").size().eq(7).all(), "Main panel")
    for side in ("old", "new"):
        for f in METRICS:
            main[side + "_" + f + "_rank"] = (
                main.groupby("market")[side + "_" + f]
                .rank(method="min", ascending=f != "coverage_pct")
                .astype(int)
            )
        main[side + "_win"] = main[side + "_rmse_pp_rank"] == 1
    free = allfits[allfits.section == "unrestricted"].copy().set_index("market")
    assert len(free) == 38
    for side in ("old", "new"):
        const = main[main.model == "Heston"].set_index("market")
        free[side + "_cost"] = const[side + "_rmse_pp"] - free[side + "_rmse_pp"]
        free[side + "_constrained"] = const[side + "_rmse_pp"]
        free[side + "_beats_quadratic"] = (
            free[side + "_rmse_pp"]
            < main[main.model == "Quadratic"].set_index("market").loc[free.index, side + "_rmse_pp"]
        )
        free[side + "_wins_vs_six"] = (
            free[side + "_rmse_pp"]
            < main[main.model != "Heston"]
            .groupby("market")[side + "_rmse_pp"]
            .min()
            .loc[free.index]
        )
    sens = allfits[allfits.section == "sensitivity"].copy().set_index("market")
    for side in ("old", "new"):
        sens[side + "_cost"] = (
            sens[side + "_rmse_pp"]
            - main[main.model == "GARCH"].set_index("market")[side + "_rmse_pp"].loc[sens.index]
        )
    return main, free.reset_index(), sens.reset_index()


def summary(main):
    rows = []
    for a in ("All", *ASSETS, "Examples"):
        block = (
            main
            if a == "All"
            else (main[main.example] if a == "Examples" else main[main.asset == a])
        )
        for model, g in block.groupby("model"):
            row = dict(asset=a, model=model, n=len(g), improved=int((g.delta_rmse_pp < 0).sum()))
            for field in METRICS:
                for s in ("old", "new", "delta"):
                    row[s + "_" + field] = g[s + "_" + field].mean()
            for s in ("old", "new"):
                row[s + "_wins"] = int(g[s + "_win"].sum())
                row[s + "_avg_rank"] = g[s + "_rmse_pp_rank"].mean()
                row[s + "_median_rmse"] = g[s + "_rmse_pp"].median()
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["asset", "new_rmse_pp"])


def comparison_plot(sm, history):
    """Show asset-by-model changes at a common scale within each panel."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.7), facecolor="white")
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.153, right=0.98, top=0.76, bottom=0.14, wspace=0.16)
    fig.text(
        0.034,
        0.91,
        "Effect of a 21-session filter warm-up",
        fontsize=17,
        weight="bold",
        color="#152f45",
    )
    speeds = history.groupby(["asset", "model"])[["old_speed", "new_speed"]].median()
    x0 = (100 * (speeds.new_speed / speeds.old_speed - 1)).unstack("asset")
    x1 = sm[sm.asset.isin(ASSETS)].pivot(index="model", columns="asset", values="delta_rmse_pp")
    for i, (ax, table, limit, title) in enumerate(
        zip(
            axes,
            (x0, x1),
            (25.0, 0.15),
            ("Change in median annual speed (%)", "Change in mean IV RMSE (volatility points)"),
            strict=True,
        )
    ):
        x = table.loc[list(MODELS), list(ASSETS)].to_numpy()
        ax.imshow(x, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=6)
        ax.set_xticks(range(4), ASSETS, fontsize=9)
        ax.set_yticks(range(7), [NAMES[m] if i == 0 else "" for m in MODELS], fontsize=10)
        for k in ax.spines:
            ax.spines[k].set_visible(False)
        for (j, k), v in np.ndenumerate(x):
            ax.text(
                k,
                j,
                ("0.0" if abs(v) < 0.05 else f"{v:+.1f}")
                if i == 0
                else ("0.0000" if abs(v) < 5e-5 else f"{v:+.4f}"),
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(v) > 0.62 * limit else "#122c41",
            )
        ax.set_title(title, fontsize=11, pad=10, loc="left", color="#152f45")
    fig.text(
        0.034,
        0.048,
        "Blue indicates a decrease. Lower RMSE indicates a better fit. "
        "Colour limits are ±25% and ±0.15 points. Cells show the full changes.",
        fontsize=9,
        color="#476174",
    )
    fig.savefig(HERE / "figures/comparison.png", dpi=155)


def same(df, key):
    return df.loc[df[key] == 1].set_index("market").model.sort_index()


def winners(main, hist):
    out = (
        main.drop_duplicates("market").set_index("market")[["asset", "date", "quotes"]].sort_index()
    )
    for s in ("old", "new"):
        out[s + "_options"] = same(main, s + "_rmse_pp_rank")
        out[s + "_history"] = same(hist, s + "_rank")
    out["original_history"] = same(hist, "original_rank")
    out["option_change"] = out.old_options != out.new_options
    out["history_change"] = out.old_history != out.new_history
    return out.reset_index()


def format_report(main, free, sens, sm, hist, dens, win, check):
    overall = sm[sm.asset == "All"]
    fmt = lambda x, y: f"{x:.4f} → {y:.4f}"
    model_rows = []
    for r in overall.itertuples():
        model_rows.append(
            f"| {NAMES[r.model]} | {fmt(r.old_rmse_pp, r.new_rmse_pp)} | {r.delta_rmse_pp:+.4f} | "
            f"{r.old_relative_pct:.2f} → {r.new_relative_pct:.2f} | {r.old_coverage_pct:.1f} → {r.new_coverage_pct:.1f} | "
            f"{r.old_wins} → {r.new_wins} | {r.improved} |"
        )
    asset_rows = []
    for asset in ASSETS:
        block = sm.loc[sm.asset == asset]
        f = block.loc[block.old_rmse_pp.idxmin()]
        g = block.loc[block.new_rmse_pp.idxmin()]
        change = win.loc[win.asset == asset].option_change.sum()
        asset_rows.append(
            f"| {asset} | {f.n} | {NAMES[f.model]} ({f.old_rmse_pp:.4f}) | "
            f"{NAMES[g.model]} ({g.new_rmse_pp:.4f}) | {change} |"
        )
    speed_rows = []
    for model in MODELS:
        group = hist[hist.model == model]
        parts = [NAMES[model]]
        for a in ASSETS:
            sub = group[group.asset == a]
            parts.append(f"{sub.old_speed.median():.3f} → {sub.new_speed.median():.3f}")
        parts.extend(
            [
                f"{(group.original_rank == 1).sum()} → {(group.new_rank == 1).sum()}",
                f"{group.log_gain.median():.3f}",
            ]
        )
        speed_rows.append("| " + " | ".join(parts) + " |")
    dens_rows = []
    for m in MODELS:
        cells = [NAMES[m]]
        for label in den.EXAMPLES:
            q = dens[(dens.model == m) & (dens.market == label)].iloc[0]
            cells.append(f"{q.old_median_pct:.2f} → {q.median_pct:.2f}")
        dens_rows.append("| " + " | ".join(cells) + " |")
    ex_rows = []
    for m in MODELS:
        cells = [NAMES[m]]
        for label in den.EXAMPLES:
            q = main[(main.model == m) & (main.market == label)].iloc[0]
            cells.append(fmt(q.old_rmse_pp, q.new_rmse_pp))
        ex_rows.append("| " + " | ".join(cells) + " |")
    old_lead = overall.loc[overall.old_rmse_pp.idxmin()]
    new_lead = overall.iloc[0]
    old_order = overall.sort_values("old_rmse_pp").model.tolist()
    changed = "is unchanged" if old_order == overall.model.tolist() else "changes"
    by_feller = []
    for asset in ("All", *ASSETS):
        q = free if asset == "All" else free[free.asset == asset]
        by_feller.append(
            f"| {asset} | {fmt(q.old_constrained.mean(), q.new_constrained.mean())} | "
            f"{fmt(q.old_rmse_pp.mean(), q.new_rmse_pp.mean())} | {fmt(q.old_cost.mean(), q.new_cost.mean())} | "
            f"{(q.old_feller > 1).sum()} → {(q.new_feller > 1).sum()} |"
        )
    sw = win[win.option_change]
    detail = " ".join(
        f"{r.market} moves from {NAMES[r.old_options]} to {NAMES[r.new_options]}."
        for r in sw.itertuples()
    )
    gl = hist[(hist.model == "Heston") & (hist.market == "GLD 2024-03-28")].iloc[0]
    gold = main[(main.model == "Heston") & (main.market == "GLD 2024-03-28")].iloc[0]
    gf = free.loc[free.market == "GLD 2024-03-28"].iloc[0]
    fworst = free.new_cost.min()
    bad = (free.new_cost < -1e-6).sum()
    feller_note = (
        f"On {bad} dates the unconstrained solver returns a larger error by more than "
        f"0.000001 points. The largest reversal is {-fworst:.6f} points."
        if bad
        else "Unrestricted Heston matches or improves on constrained Heston on every date to within 0.000001 points."
    )
    old_levels = hist[hist.model == "Heston"]
    speed_note = " ".join(
        f"{a} {g.old_initial_level.median() * 100:.2f}% → {g.new_initial_level.median() * 100:.2f}%."
        for a, g in old_levels.groupby("asset")
    )
    examples = overall[overall.model.isin(["Gaussian", "Quadratic"])].set_index("model")
    gap = examples.loc["Gaussian", "new_rmse_pp"] - examples.loc["Quadratic", "new_rmse_pp"]
    signed = "above" if gap >= 0 else "below"
    hist_changed = win[win.history_change]
    hnote = " ".join(
        f"{r.market} moves from {NAMES[r.old_history]} to {NAMES[r.new_history]}."
        for r in hist_changed.itertuples()
    )
    return f"""# A 21-session warm-up in the seven-model panel

*What Is a Robust Stochastic Volatility Model? · Artur Sepp and Parviz Rakhmonov · Historical and option calibration diagnostic*

**The warm-up brings the GLD Heston estimate closer to observed volatility.** The physical long-run level falls from {100 * gl.old_initial_level:.2f}% to {100 * gl.new_initial_level:.2f}%, and annual mean reversion rises from {gl.old_speed:.3f} to {gl.new_speed:.3f}. Its option error falls from {gold.old_rmse_pp:.4f} to {gold.new_rmse_pp:.4f} points with Feller imposed and from {gf.old_rmse_pp:.4f} to {gf.new_rmse_pp:.4f} without Feller.

**The ranking by mean option error {changed}.** {NAMES[new_lead.model]} has the lowest mean vega-weighted error at {new_lead.new_rmse_pp:.4f} volatility points, compared with {old_lead.old_rmse_pp:.4f} for the previous leader ({NAMES[old_lead.model]}). Signed Gaussian finishes {abs(gap):.4f} points {signed} quadratic LogSV and wins the most individual surfaces. The same model wins on {len(win) - int(win.option_change.sum())} of 38 dates before and after the warm-up.

**Recommendation.** Use the 21-session conditional estimates for the main comparison. The filter can adapt to the initial market conditions before its predictions enter the objective. The sensitivity of Heston to the Feller condition matters more for its average pricing error than the choice of warm-up. Report the unconstrained benchmark alongside the seven-model ranking.

![Historical speed changes and option error changes](figures/comparison.png)

## Design

The [previous own-speed panel](../own_speed_panel_20261220/REPORT.md) and this run use the same 38 asset-date pairs, 2,665 contracts, four maturities per surface, data cutoffs, return centring, initial distributions, quadrature nodes, two starting rules and optimiser settings. The first 21 observations update the filter at every objective evaluation. Scoring starts on observation 22 and ends on the last session before the option surface. BTC uses 21 daily observations on its 365-day clock. The other assets use 21 trading sessions on a 252-session clock.

The archived parameters are also rescored over exactly these shorter windows. This distinguishes a mechanical change in the score sample from the effect of re-estimation. All results are in sample. The histories overlap across dates. The warm-up was motivated by the GLD initialisation diagnostic, so these comparisons do not establish predictive performance.

## Option calibrations

Arrows show prior → warm-up. A is vega-weighted implied-volatility root mean squared error (RMSE) in volatility points, R is relative RMSE in percent and H is the vega-weighted percentage inside the bid–ask spread. A is minimised. The other two metrics evaluate the same fits. Options require absolute delta above 0.05. Each expiry receives a quarter of the weight, allocated by Black vega. Each surface carries equal weight in the means. Wins use the lowest unrounded A. The last column counts reductions in A out of 38.

| Model | Mean A | Change | Mean R | Mean H | Wins | Improved |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(model_rows)}

| Asset | Surfaces | Prior leader by mean A | Warm-up leader by mean A | Changed wins |
|---|---:|---|---|---:|
{chr(10).join(asset_rows)}

{detail}

### Four examples

| Model | SPXW | GLD | TLT+ | BTC Mar |
|---|---:|---:|---:|---:|
{chr(10).join(ex_rows)}

The pricing model uses its own updated historical speed. Quadratic LogSV uses both updated drift coefficients and its corresponding admissible beta bound. The 3/2 search box retains the archived reference level, including the Risk Lab SPX update. The calibration fits the starting state, target, dependence and volatility of volatility using the original Chebyshev method. The historical level affects prices through the calibrated historical coefficients and restrictions. The option target remains free.

### Heston and GARCH diagnostics

| Asset | Heston A | Without Feller A | Mean Feller cost | Unrestricted violations |
|---|---:|---:|---:|---:|
{chr(10).join(by_feller)}

The last column counts unrestricted fits for which the squared diffusion loading exceeds twice the product of mean reversion and long-run variance. Cost is constrained A minus unrestricted A. {feller_note} Unrestricted Heston beats quadratic LogSV on {free.new_beats_quadratic.sum()} of 38 surfaces, previously {free.old_beats_quadratic.sum()}. It wins against all six other models on {free.new_wins_vs_six.sum()} dates, previously {free.old_wins_vs_six.sum()}.

The historical GARCH second-moment limit binds on {len(sens)} dates, down from 23. On the {len(sens)} currently binding dates, using the alternative historical speed without this limit changes A by {sens.new_cost.mean():+.4f} points on average. The pricing constraints remain unchanged. Both sensitivity studies are excluded from the main ranking.

## Historical estimates

Asset columns show the median annual mean-reversion coefficient across dates. For quadratic LogSV this is kappa1 plus kappa2 times the historical target. Wins compare the original full-score ranking with the new conditional ranking. Gain is the median change in **total** log score per history on the matched dates, with positive values favouring the refit.

| Model | SPX | GLD | TLT | BTC | History wins | Gain |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(speed_rows)}

Rescoring the previous estimates on the shorter window preserves the historical winner on {int((win.original_history == win.old_history).sum())} of 38 dates. Re-estimation preserves the winner on {len(win) - len(hist_changed)} of 38. {hnote}

**Median physical Heston levels by asset.** {speed_note}

## Stationary distributions

Annual volatility medians in percent at the paper's four dates are shown below. For signed Gaussian the positive volatility magnitude is the absolute value of its stationary normal state. Its log density includes both signs, with the change-of-variable Jacobian. The six models with nonnegative volatility are also shown in a [separate comparison](figures/stationary_log_vol_densities.png).

| Model | SPXW | GLD | TLT+ | BTC Mar |
|---|---:|---:|---:|---:|
{chr(10).join(dens_rows)}

![Stationary log volatility under the 21-session filter](figures/stationary_all_seven.png)

## Validation

- All {check["endpoints"]:,} old and new historical optimiser endpoints replay, including the unrestricted GARCH histories. Maximum mean score discrepancy is {check["max_score_error"]:.2e}. All {check["matched_table_cells"]} rounded physical coefficients agree with the regenerated table.
- All {check["laws"]} stationary laws integrate to one to within {check["max_mass_error"]:.2e}. The maximum peak-scaled deviation from direct speed-measure integration is {check["max_native_error"]:.2e} for the six positive models. Folded Gaussian quantiles were checked independently against the distribution of the squared normal state.
- {check["options"]} new option fits passed the grid and independent pricing checks, including {len(main)} main fits, {len(free)} unrestricted Heston fits and {len(sens)} GARCH sensitivities. The largest grid and independent gaps are {check["max_grid"]:.6f} and {check["max_reference"]:.6f} points against a {h.design.TOL:.3f} limit. Both starting rules converged in {check["options"] - check["single"]} fits. They gave identical feasible starts in {check["same_start"]} cases, each solved once.
- Option metrics were recomputed independently from the contract-level IVs with separate expiry normalisation. The archived LogSV parameter file differs only in two citation years. Restoring those years in memory reproduced its archived digest. No market input changed.

## Reproduction

Run from the repository root in the StochVolModels Python environment. The local archived filters, Risk Lab, Bloomberg and cryptocurrency histories, filtered option quotes and previous fit records are required. Source and data fingerprints are recorded in the run manifests. Add `--verify` to each command to check an existing run. The history and option stages reuse validated checkpoints within this directory. In this run a Windows file lock interrupted the progress log after 152 fits. The restart checked those files and completed the remaining 171, including the nine SPX 3/2 fits that required the archived Risk Lab bounds.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'
python -B -m {__package__}.history
python -B -m {__package__}.densities
python -B -m {__package__}.calibrate --workers 16
python -B -m {__package__}.compare
~~~

[Historical panel](historical.csv) · [Physical estimates](tables/filter_estimates.tex) · [Stationary laws](stationary_summary.csv) · [Option panel](comparison.csv) · [Model summary](model_summary.csv) · [Winners](winners.csv) · [Heston costs](heston_feller_cost.csv) · [GARCH sensitivity](garch_sensitivity.csv) · [Run record](run_record.json)
"""


def preflight():
    """Check all frozen control metrics and all completed new controls, without publishing a partial ranking."""
    old = controls()
    surfaces = {l: core.surface(h.design.HERE, l) for l in h.old.roster()}
    count = 0
    for section in ca.SECTIONS:
        for k, r in old[section].items():
            q = surfaces[r["market"]]
            metrics(q, r)
            core.require("wall_s" in r and "active_limits" in r, k)
            if ca.checkpoint(section, k).is_file():
                metrics(q, READ(ca.checkpoint(section, k)))
                count += 1
    print("All archived scores matched. Checked", count, "completed new fits.")


class Locals(Enum):
    BUILD = "build"
    PREFLIGHT = "preflight"
    VERIFY = "verify"


def run_local(local=Locals.BUILD):
    if local == Locals.PREFLIGHT:
        preflight()
        return
    den.run_local(den.Locals.VERIFY)
    ca.run_local(ca.Locals.VERIFY)
    paths = [
        Path(__file__),
        ca.OUT,
        ca.LOG,
        den.RECORD,
        ca.FREE / "run_record.json",
        ca.BASE / "run_record.json",
        HERE / "historical.csv",
        HERE / "stationary_summary.csv",
    ]
    sources = h.hf.digests(paths)
    old = controls()
    current = READ(ca.OUT)
    main, free, sens = frames(current, old)
    hist = pd.read_csv(HERE / "historical.csv").rename(
        columns={"previous_published_rank": "original_rank"}
    )
    dens = pd.read_csv(HERE / "stationary_summary.csv")
    sm = summary(main)
    win = winners(main, hist)
    q = pd.concat([main, free, sens], ignore_index=True)
    check = READ(den.RECORD)["checks"] | dict(
        options=len(q),
        max_grid=float(q.grid_gap_pp.max()),
        max_reference=float(q.reference_gap_pp.max()),
        single=int((~q.both_converged).sum()),
        methods=q.method.value_counts().to_dict(),
        same_start=int(q.same_start.sum()),
        retries=int((q.attempts > 1).sum()),
        changed=int(win.option_change.sum()),
    )
    text = format_report(main, free, sens, sm, hist, dens, win, check)
    tables = {
        "comparison": main,
        "model_summary": sm,
        "winners": win,
        "heston_feller_cost": free,
        "garch_sensitivity": sens,
    }
    if local == Locals.BUILD:
        for k, df in tables.items():
            df.to_csv(HERE / (k + ".csv"), index=False, lineterminator="\n")
        comparison_plot(sm, hist)
        REPORT.write_text(text, encoding="utf-8", newline="\n")
        outputs = [*(HERE / (k + ".csv") for k in tables), HERE / "figures/comparison.png", REPORT]
        rec = dict(
            completed_utc=datetime.now(timezone.utc).isoformat(),
            inputs=sources,
            outputs=h.hf.digests(outputs),
            checks=check,
            scope="Historical and risk-neutral calibration on the original 38 dates",
            warmup=h.WARMUP,
        )
        rec["payload_sha256"] = h.hf.payload_hash(rec)
        h.design.write_json(RECORD, rec)
    else:
        rec = READ(RECORD)
        core.require(rec.pop("payload_sha256") == h.hf.payload_hash(rec), "Manifest integrity")
        core.require(sources == rec["inputs"] and check == rec["checks"], "Recomputed checks")
        for k, v in rec["outputs"].items():
            core.require(core.digest(h.hf.REPO / k) == v, k)
        core.require(REPORT.read_text(encoding="utf8") == text, "Report changed")
        for k, df in tables.items():
            core.require(
                df.to_csv(index=False, lineterminator="\n")
                == (HERE / (k + ".csv")).read_text(encoding="utf8"),
                k,
            )
    print(check)
    print(
        sm[sm.asset == "All"][
            ["model", "old_rmse_pp", "new_rmse_pp", "old_wins", "new_wins"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--preflight", action="store_true")
    args = cli.parse_args()
    run_local(
        Locals.VERIFY if args.verify else Locals.PREFLIGHT if args.preflight else Locals.BUILD
    )
