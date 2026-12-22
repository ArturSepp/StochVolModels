"""Audit the own-speed fits and compare them against the shared-speed examples."""

from __future__ import annotations

import importlib.metadata
import json
from enum import Enum, auto
from pathlib import Path

import numpy as np
import pandas as pd

from ..calibration_panel_20261217 import design, select, study
from ..one_factor_sv import study as core
from ..spx_risklab_calibration_20261219 import compare as paired
from .calibrate import BASE, EXAMPLES, HERE, MODELS, NAMES, OUT, ROOT, SECTIONS, inputs

SHORT = dict(zip(EXAMPLES, ("SPXW", "GLD", "TLT", "BTC"), strict=True))
PANEL_SHA = "67c002a4d2894034ef7dfafca3fd64b4db2594fe0f8dda65f1cf9e0bee3e1d4d"
METRICS = paired.SCORES


def audit(data):
    """Check the speed actually passed to pricing, model restrictions and quote weights."""
    jobs, hashes = inputs()
    core.require(core.digest(BASE) == PANEL_SHA and hashes == data["inputs"], "Inputs changed")
    core.require(set(jobs) == {(s, k) for s in SECTIONS for k in data[s]}, "Missing jobs")
    out = []
    for (section, key), (_, old, hist, _) in jobs.items():
        r = data[section][key]
        model = r["model"]
        p = r["parameters"]
        h = hist["parameters"]
        core.require(r["status"] == "validated" and r["shape"] and not r["reused"], key)
        core.require(old["bounds"] == r["bounds"] and old["quotes"] == r["quotes"], key)
        core.require(r["impose_feller"] == (model == "Heston"), key)
        core.require(r["history_parameters"] == h and r["date"] == hist["date"], key)
        core.require(r["own_speed"] == hist["speed"] and r["history_end"] < r["date"], key)
        if model == "Quadratic":
            for name in ("kappa1", "kappa2"):
                core.require(p[name] == h[name] == old["parameters"][name], key)
            core.require(r["shared_speed"] == r["own_speed"], key)
        else:
            field = {"Linear": "kappa1", "ThreeHalves": "a"}.get(model, "kappa")
            core.require(p[field] == h["a" if model == "ThreeHalves" else "kappa"], key)
        check = study.restrictions(r, np.array(r["x"]))
        core.require(check["parameters"] == p, key)
        np.testing.assert_allclose(check["stationary_rms_vol"], r["stationary_rms_vol"])
        surface = core.surface(design.HERE, r["market"])
        iv = np.array(r["iv"])
        grid = 100*np.max(abs(iv-r["iv_finer"]))
        reference = 100*np.max(abs(iv-r["reference_iv"]))
        core.require(max(grid, reference) < design.TOL, key)
        last = r["attempts"][-1]
        a, b = last["runs"]
        winner = last["runs"][last["winner"]-1]
        best = min(run["loss"] for run in last["runs"] if run["success"])
        core.require(winner["loss"] == best and winner["x"] == r["x"], key)
        np.testing.assert_allclose(best, r["rmse_pp"], rtol=0, atol=1e-10)
        ref = design.score(surface, np.array(r["reference_iv"]))
        out.append(dict(
            section=section, key=key, method=r["method"], speed=r["own_speed"],
            quotes=r["quotes"], replay_max_pp=r["replay_difference"]["max_iv_pp"],
            replay_score_max=max(r["replay_difference"][k] for k in core.METRICS),
            grid_gap_pp=grid, reference_gap_pp=reference, reference_A=ref["rmse_pp"],
            reference_R=ref["relative_pct"], optimizer_A=r["rmse_pp"],
            start1=a["loss"], start2=b["loss"], start1_success=a["success"],
            start2_success=b["success"], same_start=b["identical"], winner=last["winner"],
            attempts=len(r["attempts"]), degree=r["degree"], order=r["order"],
            width=r["width_used"], seconds=r["wall_s"],
        ))
    audit_frame = pd.DataFrame(out)
    # Recompute deltas, weights and all scores from the frozen quotes.
    baseline = core.read(BASE)["fits"]
    score_gaps, changes = {}, {}
    for section in SECTIONS:
        merged = baseline | data["fits"] | data[section]
        error, ranks = select.quote_audit({"fits": merged})
        score_gaps[section] = float(error)
        changes[section] = [k for k in ranks if k.split("/")[0] in EXAMPLES]
    return audit_frame, dict(max_score_error=score_gaps, reference_rank_changes=changes)


def pairs(old, new):
    """One row per dated model, paired on exact market and contract set."""
    def frame(fits):
        table = paired.scores(fits)
        table["speed"] = table.kappa_P
        return table[["market", "asset", "date", "model", "quotes", "speed", "A", "A_rank",
                      "R", "R_rank", "H", "H_rank", "rms_vol", "interior", "limits"]]

    ix = ["market", "asset", "date", "model", "quotes"]
    table = paired.pair(frame(old), frame(new), ix)
    table = table.rename(columns=lambda c: c.replace("_old", "_shared").replace("_new", "_own"))
    table["example"] = table.market.map(SHORT)
    order = {k: j for j, k in enumerate(old)}
    table["order"] = (table.market + "/" + table.model).map(order)
    return table.sort_values("order").drop(columns="order").reset_index(drop=True)


def parameters(old, new):
    """Expose native coefficients and comparable volatility rather than variance units."""
    rows = []
    for key in old:
        for tag, fits in (("shared", old), ("own", new)):
            r = fits[key]
            p = r["parameters"]
            v = p["volvol"]
            rho = p.get("rho")
            if "beta" in p:
                v = np.hypot(p["beta"], v)
                rho = p["beta"]/v
            sigma = np.sqrt(p["v0"]) if "v0" in p else p["sigma0"]
            rows.append(dict(
                example=SHORT[r["market"]], date=r["date"], model=r["model"], fit=tag,
                speed=r["physical"]["kappa"], sigma_0=sigma, rms=r["stationary_rms_vol"],
                correlation=rho, total_volvol=v, A=r["rmse_pp"], R=r["relative_pct"],
                H=r["coverage_pct"], inside=r["inside"], quotes=r["quotes"],
                active_limits=json.dumps(r["active_limits"], sort_keys=True),
                **{"native_"+k: val for k, val in p.items()},
            ))
    return pd.DataFrame(rows)


def summary(table):
    rows = []
    for m, g in table.groupby("model", sort=False):
        row = dict(model=m)
        for metric in METRICS:
            for side in ("shared", "own"):
                row[f"mean_{metric}_{side}"] = g[f"{metric}_{side}"].mean()
                ranks = g[f"{metric}_rank_{side}"]
                row[f"mean_{metric}_rank_{side}"] = ranks.mean()
                row[f"first_{metric}_{side}"] = int((ranks == 1).sum())
            row["mean_"+metric+"_change"] = g[metric+"_change"].mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_A_own")


def sensitivity(data, old):
    rows = []
    for key, u in data["sensitivity"].items():
        r = data["fits"][key]
        rows.append(dict(
            example=SHORT[r["market"]], date=r["date"], shared_speed=old[key]["physical"]["kappa"],
            own_speed=r["own_speed"], alternative_speed=u["own_speed"],
            A_shared=old[key]["rmse_pp"], A_own=r["rmse_pp"], A_alternative=u["rmse_pp"],
            R_own=r["relative_pct"], R_alternative=u["relative_pct"],
            H_own=r["coverage_pct"], H_alternative=u["coverage_pct"],
            alternative_Q_usage=u["usage"], own_Q_usage=r["usage"],
        ))
    return pd.DataFrame(rows).sort_values("example")


def draw(table):
    """Signed changes with fixed, directly comparable colour scales across dates."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    colors = LinearSegmentedColormap.from_list("diff", ["#086659", "#F2F5F6", "#AC4329"])
    fig, ax = plt.subplots(figsize=(10.1, 5.7))
    fig.subplots_adjust(left=.23, right=.97, bottom=.15, top=.78)
    limits = table.A_change.abs().max()
    norm = TwoSlopeNorm(vcenter=0., vmin=-limits, vmax=limits)
    t = table.set_index(["model", "market"])
    z = table.pivot(index="model", columns="market", values="A_change").loc[MODELS, list(EXAMPLES)]
    ax.imshow(z, aspect="auto", cmap=colors, norm=norm)
    for j, market in enumerate(EXAMPLES):
        for i, m in enumerate(MODELS):
            r = t.loc[(m, market)]
            color = "white" if abs(r.A_change) > .66*limits else "#132D3B"
            delta = f"{r.A_change:+.4f}" if abs(r.A_change) >= .00005 else "≈ 0"
            ax.text(j, i, delta, va="center", ha="center", color=color,
                    fontsize=11.5, weight="bold")
    ax.set_xticks(range(4), SHORT.values(), fontsize=11, weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(7), [NAMES[m] for m in MODELS], fontsize=11)
    ax.tick_params(length=0, pad=9, colors="#132D3B")
    for edge in ax.spines.values():
        edge.set_visible(False)
    for i in range(6):
        ax.axhline(i+.5, lw=2.5, color="white")
    for j in range(3):
        ax.axvline(j+.5, lw=2.5, color="white")
    fig.text(.037, .92, "How model-specific speeds change option fit", weight="bold",
             fontsize=17, color="#132D3B")
    fig.text(.037, .866, "Change in implied volatility RMSE, in volatility points",
             fontsize=11, color="#405563")
    fig.text(.037, .065, "Lower error", color="#086659", weight="bold", fontsize=10)
    fig.text(.184, .065, "Higher error", color="#AC4329", weight="bold", fontsize=10)
    fig.text(.97, .065, "Own speed minus shared speed   ·   4 expiries per surface",
             color="#405563", fontsize=10, ha="right")
    fig.savefig(HERE / "error_changes.png", dpi=170)
    plt.close(fig)


def delta(value):
    """Suppress signed zero in the displayed control rows."""
    return f"{value:+.5f}" if abs(value) >= .000005 else "0.00000"


def report(t, means, checks, sens, by_expiry):
    """Render paired comparisons, using unrounded ranks and equal date weights."""
    changed = t[t.model != "Quadratic"]
    best = changed.loc[changed.A_change.idxmin()]
    worst = changed.loc[changed.A_change.idxmax()]
    lead = means.iloc[0]
    before = means.sort_values("mean_A_shared").iloc[0]
    quad = t[t.model == "Quadratic"]
    lines = [
        "# Option calibration with model-specific historical speeds", "",
        "Study by [Artur Sepp](https://github.com/ArturSepp) and Parviz Rakhmonov · "
        "20 December 2026", "",
        "[StochVolModels](https://github.com/ArturSepp/StochVolModels) · "
        "[CITATION.cff](../../../../CITATION.cff) · [Historical estimates]"
        "(../historical_filter_all_models_20261220/REPORT.md) · "
        "[Paired results](comparison.csv)", "",
        f"**{NAMES[lead.model]} has the lowest mean option error with model-specific speeds** "
        f"({lead.mean_A_own:.4f} volatility points). With the shared speed, "
        f"{NAMES[before.model]} led at {before.mean_A_shared:.4f}. "
        f"Of the 24 fits whose speed changed, {(changed.A_change < 0).sum()} improved and "
        f"{(changed.A_change > 0).sum()} worsened. Mean error across those 24 fits went from "
        f"{changed.A_shared.mean():.4f} to {changed.A_own.mean():.4f}.", "",
        "Quadratic LogSV's own errors stayed effectively unchanged. Its lead comes from "
        "the deterioration in signed Gaussian, whose mean A rose from 0.6099 to 0.8021. "
        "GLD is the only change of winner by A. The 3/2 model overtakes signed Gaussian "
        "there. Quadratic LogSV continues to win SPXW and TLT, and signed Gaussian wins BTC.",
        "",
        "All 21 decreases in speed coincided with higher A. The three increases in speed "
        "coincided with lower A, all for 3/2 on GLD, TLT and BTC. The comparison does not "
        "isolate a general speed effect because these increases all occur in one model. "
        "The Heston Feller constraint binds on all four dates. The 3/2 target reaches "
        "its upper bound on SPXW, GLD and TLT.", "",
        f"The largest improvement was {NAMES[best.model]} on {best.example} "
        f"({best.A_shared:.4f} → {best.A_own:.4f}). The largest deterioration was "
        f"{NAMES[worst.model]} on {worst.example} "
        f"({worst.A_shared:.4f} → {worst.A_own:.4f}). "
        "Each result describes these four examples only.", "",
        "## Which model fits each surface best?", "",
        "The objective A is the vega-weighted root mean squared error in implied volatility "
        "(IV), in volatility points. R is relative IV error in percent at the same fitted "
        "parameters. H is weighted bid–ask coverage in percent. Lower A and R and higher H "
        "are better. Arrows run from shared to own speed. Changes are own minus shared.", "",
        "| Surface | Shared winner · A | Own winner · A | Own runner-up · gap "
        "| Best R, shared → own |",
        "|---|---|---|---|---|",
    ]
    for market, g in t.groupby("market", sort=False):
        a = g.loc[g.A_shared.idxmin()]
        b, c = g.sort_values("A_own").iloc[:2].itertuples()
        r0, r1 = [g.loc[g[f"R_{s}"].idxmin()] for s in ("shared", "own")]
        lines.append(f"| {a.example} {a.date} | {NAMES[a.model]} · {a.A_shared:.4f} | "
                     f"{NAMES[b.model]} · {b.A_own:.4f} | "
                     f"{NAMES[c.model]} · {c.A_own-b.A_own:.4f} | "
                     f"{NAMES[r0.model]} → {NAMES[r1.model]} |")
    lines.extend([
        "", "![Change in absolute IV error for every model and date](error_changes.png)", "",
        "## Model averages over the four examples", "",
        "Each surface has equal weight. The mean rank is the average of the four within-date "
        "ranks. Firsts count the dates with lowest A.", "",
        "| Model | Mean A | ΔA | Mean rank | Firsts | Mean R (%) | Mean H (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in means.itertuples():
        lines.append(f"| {NAMES[r.model]} | {r.mean_A_shared:.4f} → {r.mean_A_own:.4f} "
                     f"| {delta(r.mean_A_change)} | {r.mean_A_rank_shared:.2f} → "
                     f"{r.mean_A_rank_own:.2f} | {r.first_A_shared} → {r.first_A_own} "
                     f"| {r.mean_R_shared:.2f} → {r.mean_R_own:.2f} "
                     f"| {r.mean_H_shared:.2f} → {r.mean_H_own:.2f} |")
    lines.extend([
        "", "## Results by surface", "",
        "Ranks use full precision. Limits list active restrictions after refitting. "
        "The [parameter table](parameters.csv) includes all shared and own values, "
        "including the initial and stationary volatility, correlation, total volatility "
        "of volatility, native coefficients and active limits.", "",
    ])
    for market, g in t.groupby("market", sort=False):
        a = g.iloc[0]
        lines.extend([
            f"### {a.example} · {a.date} · {a.quotes} quotes", "",
            "| Model | Annual speed | A | ΔA | A rank | R (%) | H (%) | Own limits |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in g.itertuples():
            limits = ", ".join(sorted(set(json.loads(r.limits_own).values()))) or "—"
            limits = limits.replace("feller", "Feller")
            lines.append(f"| {NAMES[r.model]} | {r.speed_shared:.3f} → {r.speed_own:.3f} "
                         f"| {r.A_shared:.5f} → {r.A_own:.5f} | {delta(r.A_change)} "
                         f"| {r.A_rank_shared} → {r.A_rank_own} "
                         f"| {r.R_shared:.2f} → {r.R_own:.2f} "
                         f"| {r.H_shared:.2f} → {r.H_own:.2f} | {limits} |")
        row = g.loc[g.A_change.abs().idxmax()]
        sub = by_expiry[(by_expiry.date == a.date) & (by_expiry.model == row.model)]
        exp = sub.loc[sub.mse_contribution_change.abs().idxmax()]
        lines += ["", f"The largest absolute change in A was for {NAMES[row.model]}. "
                  f"Its largest change in weighted squared error came at {exp.days:.1f} days, "
                  f"where within-expiry A went from {exp.A_shared:.4f} to {exp.A_own:.4f}.", ""]
    lines.extend([
        "## GARCH sensitivity", "",
        "The main comparison uses the reported physical GARCH speed. The historical fit "
        "bounded ν²/(2κ) at 0.9999 so that the stationary variance has a finite second "
        "moment. On the three dates where that bound was active, a separate option fit "
        "uses the historical speed obtained without it. The option-side moment requirement "
        "remains in force throughout. These three extra fits are excluded from the rankings.", "",
        "| Example | Main κ | Alternative κ | Shared A | Main A | Alternative A |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in sens.itertuples():
        lines.append(f"| {r.example} | {r.own_speed:.4f} | {r.alternative_speed:.4f} "
                     f"| {r.A_shared:.5f} | {r.A_own:.5f} | {r.A_alternative:.5f} |")
    lines.extend([
        "", "Relaxing the historical moment bound raises option error on all three dates. "
        "The largest effect is on SPXW, where the alternative speed also drops GARCH "
        "below 3/2 in the ordering by A. The winning model is unchanged on each date.", "",
        "## What changed in calibration", "",
        "The baseline is the [shared-speed exhibit](../spx_risklab_exhibits_20261219/"
        "tables/examples_scores.tex), including the SPY Risk Lab history for SPXW. "
        "All 28 option fits were run again. Heston, signed Gaussian, exponential OU, "
        "linear LogSV and GARCH use their own physical κ. The 3/2 model uses its own a "
        "and sets c = a / target². Quadratic LogSV retains both historical coefficients "
        "κ₁ and κ₂. Its displayed speed κ₁ + κ₂θₚ is the shared comparator.", "",
        "The historical index-map pricing coefficients are not inputs to the option fits. "
        "Each fit re-estimates the initial state, target, return dependence and diffusion. "
        "The study retains the original numerical boxes, including the 3/2 ceiling "
        "12 / θₚ based on the baseline quadratic level. The Heston Feller bound, moment "
        "conditions and martingale constraints are evaluated at the new speed. "
        "Changing the speed can therefore change the feasible set.", "",
        "The same 274 quotes across 16 expiries pass the absolute forward-delta screen "
        "above 0.05. Each expiry receives one quarter of the weight, split by market "
        "Black vega. The archive supplies the two panel starting vectors with the original "
        "projection onto feasible parameters. Identical vectors are evaluated once. "
        "The reported scores use the calibration grid, as in the exhibit.", "",
        "## Numerical checks", "",
        f"- All 28 shared fits were repriced. The maximum quote IV difference was "
        f"{checks['replay_pp']:.3g} points. The four quadratic control refits changed A "
        f"by at most {quad.A_change.abs().max():.3g} points. "
        "The TLT and BTC shared quadratic rows originally used archived fits.",
        f"- All {checks['fit_count']} option fits passed, including three sensitivity fits. "
        f"Of {checks['start_slots']} starting slots, {checks['identical']} repeated a start. "
        f"Failed starts numbered {checks['failed_starts']}. The panel used "
        f"{checks['promotions']} grid promotions.",
        f"- Maximum IV differences were {checks['grid_pp']:.6g} points against the finer "
        f"grid and {checks['reference_pp']:.6g} against independent analytical prices "
        "for Heston, signed Gaussian and 3/2 or finite-difference PDE prices for the other "
        f"four. The tolerance was {design.TOL:g} points. All fits passed the strike-shape "
        "and premium checks.",
        f"- Reconstructing the quote screen and vega weights independently recovered the "
        f"scores within {max(checks['max_score_error'].values()):.3g}. "
        "Independent repricing preserved the A and R rankings on all four dates.",
        "", "## Reproduction and data", "",
        "Run in PowerShell from the repository root with the external project environment. "
        "Completed fits resume only when the recorded inputs and environment match.", "",
        "```powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'",
        "$env:NUMEXPR_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'",
        "$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'svm_own_speed_20261220'",
        '$py = "$env:SystemDrive\\Python\\StochVolModels312\\Scripts\\python.exe"',
        "$study = 'papers.robust_volatility_models_2026.replication."
        "calibration_own_speeds_20261220'",
        '& $py -B -m "$study.calibrate" --workers 10',
        '& $py -B -m "$study.compare"',
        "```", "",
        "[Calibration](calibrate.py) · [Comparison](compare.py) · [Fits](fits.json) · "
        "[Model averages](model_summary.csv) · [Expiry results](by_expiry.csv) · "
        "[GARCH sensitivity](garch_sensitivity.csv) · [Fit checks](fit_checks.csv) · "
        "[Checks](checks.json) · [Run record](run_record.json)", "",
    ])
    return "\n".join(lines)


class Locals(Enum):
    COMPARE = auto()


def run_local(local=Locals.COMPARE):
    if local != Locals.COMPARE:
        raise ValueError(local)
    data = core.read(OUT)
    audit_frame, checks = audit(data)
    source = core.read(BASE)["fits"]
    old = {f"{m}/{m0}": source[f"{m}/{m0}"] for m in EXAMPLES for m0 in MODELS}
    new = data["fits"]
    table = pairs(old, new)
    means = summary(table)
    sens = sensitivity(data, old)
    expiry = paired.expiry_errors(old, new).rename(columns={"A_old": "A_shared", "A_new": "A_own"})
    expiry.insert(0, "example", expiry.date.map(dict(zip(table.date, table.example))))
    expiry["mse_contribution_change"] = .25*(expiry.A_own**2-expiry.A_shared**2)
    core.require(len(expiry) == 112 and len(table) == 28 and len(sens) == 3, "Output counts")
    core.require(table.groupby("market").quotes.first().sum() == 274, "Quote count")
    starts = [a for s in SECTIONS for r in data[s].values() for a in r["attempts"]]
    runs = [v for a in starts for v in a["runs"]]
    checks.update(
        fit_count=len(audit_frame), start_slots=len(runs),
        identical=sum(v["identical"] for v in runs),
        failed_starts=sum(not v["success"] for v in runs),
        promotions=len(starts)-len(audit_frame),
        grid_pp=float(audit_frame.grid_gap_pp.max()),
        reference_pp=float(audit_frame.reference_gap_pp.max()),
        replay_pp=float(audit_frame.replay_max_pp.max()),
        replay_score_gap=float(audit_frame.replay_score_max.max()),
        tolerance_pp=design.TOL,
        quadratic_control_max_A=float(table[table.model == "Quadratic"].A_change.abs().max()),
        rank_changes={m: int((table[m+"_rank_change"] != 0).sum()) for m in METRICS},
        winner_changes={m: [SHORT[k] for k, g in table.groupby("market")
                            if set(g.loc[g[m+"_rank_shared"] == 1, "model"]) !=
                            set(g.loc[g[m+"_rank_own"] == 1, "model"])] for m in METRICS},
    )
    outputs = dict(comparison=table, model_summary=means, garch_sensitivity=sens,
                   by_expiry=expiry, parameters=parameters(old, new), fit_checks=audit_frame)
    for name, frame in outputs.items():
        frame.to_csv(HERE / (name+".csv"), index=False, lineterminator="\n")
    design.write_json(HERE / "checks.json", checks)
    draw(table)
    (HERE / "REPORT.md").write_text(report(table, means, checks, sens, expiry),
                                    encoding="utf-8", newline="\n")
    artifacts = [OUT, HERE / "REPORT.md", HERE / "error_changes.png", HERE / "checks.json"]
    artifacts += [HERE / (name+".csv") for name in outputs]
    hashes = data["inputs"].copy()
    for f in (Path(__file__), Path(paired.__file__)):
        hashes[f.relative_to(ROOT).as_posix()] = core.digest(f)
    design.write_json(HERE / "run_record.json", dict(
        environment=data["environment"], matplotlib=importlib.metadata.version("matplotlib"),
        sessions=data["sessions"], solver=data["solver"],
        inputs_sha256_relative_to_replication=hashes,
        outputs_sha256_relative_to_here={p.name: core.digest(p) for p in artifacts},
    ))
    print(json.dumps(checks, indent=2))
    print(means[["model", "mean_A_shared", "mean_A_own", "mean_A_change"]].to_string(index=False))


if __name__ == "__main__":
    run_local()
