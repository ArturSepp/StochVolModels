"""Rebuild the checked comparison, including every strike and both starts."""

from enum import Enum, auto

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .fit import (HERE, LABELS, MODELS, check_shape, design, invert, load, params, path,
                  pilot, save)

TITLE = dict(Heston="Heston", Gaussian="Signed Gaussian", ExpOU="Exponential OU",
             Linear="Linear LogSV", Quadratic="Quadratic LogSV", GARCH="GARCH diffusion",
             ThreeHalves="3/2")
COLORS = ["#915229", "#88719e", "#3286b5", "#aaa133", "#bf3553", "#00836e", "#4d568c"]


def table(rows, columns):
    return ["| " + " | ".join(columns) + " |", "|:---" + "|---:"*(len(columns)-1) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def comparable(name, x):
    """Initial level and local relative volatility diffusion in annual units."""
    initial, target, rho, volvol = x
    if name == "Heston":
        initial, target = np.sqrt([initial, target])
        scale = volvol/(2*initial)
    elif name == "Gaussian":
        scale = volvol/initial
    elif name == "ExpOU":
        scale = volvol
    elif name in ("Linear", "Quadratic"):
        scale = np.hypot(rho, volvol)
        rho /= scale
    elif name == "GARCH":
        scale = volvol/2
    else:
        scale = volvol*initial/2
    return dict(initial_vol=initial, target_vol=target, initial_rho=rho, relative_volvol=scale)


def collect():
    results, parameters, slices, frames, validations, starts = [], [], [], [], [], []
    for label in LABELS:
        s, _ = load(label)
        market = dict(market=label, date=s.case.date)
        q = pd.concat(s.groups, ignore_index=True)[[
            "contract", "expiry", "ttm", "strike", "forward_price", "discount",
            "optiontype", "bid_iv", "ask_iv",
        ]].copy()
        q.insert(0, "market", label)
        q["mid_iv"] = s.mid
        q["weight"] = s.weights
        for name in MODELS:
            fp = path(label, name)
            r = pilot.read(fp)
            check = pilot.read(HERE / ("verify_"+fp.name))
            assert check["digest"] == pilot.digest(fp) and check["x"] == r["x"]
            assert r["input_hashes"] == s.hashes and s.hist == r["physical"]
            assert r["success"] and r["status"] == "validated", (label, name, r["status"])
            assert check["max_gap_pp"] <= .005, (label, name, check["max_gap_pp"])
            p = params(s, name, r["x"])
            for k, value in r["parameters"].items():
                np.testing.assert_allclose(getattr(p, k), value, rtol=0, atol=1e-11)
            _, (lo, hi), _ = design(s, name)
            assert np.all(r["x"] >= lo) and np.all(r["x"] <= hi)
            meta = dict(market, model=TITLE[name])
            raw = r["parameters"].copy()
            raw.pop("H", None)
            parameters.append(dict(meta, **raw, **comparable(name, r["x"]),
                                   active=", ".join(r["active"])))
            px = [np.array(v) for v in r["final"]["prices"]]
            check_shape(s, px)
            iv = invert(s.chain, px)
            scoring = pilot.score(s, iv)
            np.testing.assert_allclose(scoring["rmse_pp"], r["final"]["rmse_pp"], atol=1e-10)
            np.testing.assert_allclose(iv, pilot.flat(r["final"]["ivols"]), atol=1e-11, rtol=0)
            q[name+"_iv"] = iv
            q[name+"_price_per_forward"] = pilot.flat(px)
            q[name+"_gap_pp"] = 100*(iv-pilot.flat(check["ivols"]))
            assert np.isclose(max(abs(q[name+"_gap_pp"])), check["max_gap_pp"])
            runs = r["runs"]
            base_time = sum(v["wall_s"] for v in runs if v["stage"] not in
                            ("edge", "wide", "wide-alt"))
            results.append(dict(meta, quotes=len(iv), rmse_pp=scoring["rmse_pp"],
                                inside=scoring["inside_count"],
                                coverage_pct=scoring["within_bidask_percent"],
                                search_s=base_time, extra_s=r["optimizer_s"]-base_time,
                                optimizer_s=r["optimizer_s"], cpu_s=r["cpu_s"], calls=r["calls"],
                                ms_per_eval=1000*r["optimizer_s"]/r["calls"],
                                reprice_s=(r["validation_s"] + r.get("edge_check_s", 0.)
                                           + r.get("initial_check", {}).get("validation_s", 0.)),
                                ref_s=check["seconds"],
                                rejected=sum(a["rejected"] for a in runs),
                                active=", ".join(r["active"])))
            validations.append(dict(meta, reference=check["method"],
                                    reference_rmse_pp=check["rmse_pp"],
                                    max_independent_pp=check["max_gap_pp"],
                                    max_grid_pp=r["max_grid_pp"],
                                    max_optimizer_pp=r["max_optimizer_pp"],
                                    original_grid_pp=r.get("initial_check", {}).get("max_grid_pp"),
                                    pde_refinement_pp=check.get("max_refinement_pp")))
            for run in runs:
                starts.append(dict(meta, stage=run["stage"], degree=run["degree"],
                                   order=run["order"], width=run.get("width"), calls=run["calls"],
                                   seconds=run["wall_s"], rejected=run["rejected"],
                                   rmse_pp=run["rmse_pp"] if run["valid"] else None,
                                   start=run["x0"], end=run["x"], converged=run["success"],
                                   message=run["message"], last_error=run["error"]))
            for i, g in enumerate(s.groups):
                slices.append(dict(meta, expiry=g.expiry.iloc[0], days=365*s.chain.ttms[i],
                                   quotes=len(g), rmse_pp=scoring["per_slice_rmse_pp"][i],
                                   coverage_pct=scoring["per_slice_inside_percent"][i]))
        frames.append(q)
        draw(s, q)
    quotes = pd.concat(frames, ignore_index=True)
    assert len(quotes) == 393 and len(results) == 28 and len(slices) == 112
    for file, data in (("comparison", results), ("parameters", parameters), ("maturities", slices),
                       ("quotes", quotes), ("validation", validations), ("stages", starts)):
        pd.DataFrame(data).to_csv(HERE / (file+".csv"), index=False)
    return (pd.DataFrame(a) for a in (results, parameters, slices, validations))


def draw(s, data):
    """Display bid–ask ranges, mids and all seven fits for the four expiries."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.3))
    fig.subplots_adjust(left=.075, right=.975, bottom=.16, top=.86, hspace=.42, wspace=.18)
    for i, (t, a) in enumerate(data.groupby("ttm")):
        ax = axes.flat[i]
        a = a.sort_values("strike")
        x = 100*np.log(a.strike/a.forward_price)
        ax.fill_between(x, 100*a.bid_iv, 100*a.ask_iv, color="#dce4ed", label="Bid–ask")
        for j, name in enumerate(MODELS):
            ax.plot(x, 100*a[name+"_iv"], color=COLORS[j],
                    linestyle=["--", "-.", ":", (0, (5, 2, 1, 2)), "-", "-", "--"][j],
                    lw=2.0 if j in (4, 5) else 1.45, label=TITLE[name])
        ax.scatter(x, 100*a.mid_iv, s=13, color="#172b3b", label="Midpoint", zorder=10)
        ax.set_title(f"{pd.Timestamp(a.expiry.iloc[0]):%d %b %Y}     {365*t:.0f} days",
                     loc="left", fontsize=11, weight="bold")
        if i % 2 == 0:
            ax.set_ylabel("Black IV (%)")
        if i > 1:
            ax.set_xlabel("Log-moneyness (%)")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(.075, .94, f"{s.case.label}     {pd.Timestamp(s.case.date):%d %B %Y}",
             fontsize=19, fontweight="bold", color="#132a40")
    fig.text(.075, .902, "Four fitted parameters per model   /   Fixed historical speeds",
             color="#4a6174", fontsize=11)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncols=5,
               frameon=False, bbox_to_anchor=(.5, .006), fontsize=10)
    fig.savefig(HERE / (s.case.stem+"_smiles.png"), dpi=160)
    plt.close(fig)


def overview(matrix, seconds):
    fig = plt.figure(figsize=(12, 5.7), facecolor="white")
    ax = fig.add_axes([.205, .14, .442, .68])
    chart = fig.add_axes([.69, .14, .24, .68])
    fig.text(.04, .933, "Seven volatility models on four option surfaces", fontsize=18,
             color="#172e43", weight="bold")
    fig.text(.04, .877, "Equal expiry weights    /    393 contracts    /    "
             "Teal marks the lowest error in each column", color="#405567", fontsize=11)
    y = np.arange(len(matrix))
    ax.set(xlim=(-.5, 3.5), ylim=(6.5, -.5))
    ax.set_yticks(y, matrix.index, fontsize=11)
    ax.set_xticks(np.arange(4), matrix.columns, fontsize=11, fontweight="bold")
    ax.xaxis.tick_top()
    for i, row in enumerate(matrix.values):
        for j, v in enumerate(row):
            win = v == matrix.min().iloc[j]
            color = "#00776b" if win else ("#f0f4f8" if i%2 == 0 else "#f8fafb")
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1., 1., facecolor=color, edgecolor="white"))
            ax.text(j, i, f"{v:.3f}", color="white" if win else "#172e43", fontsize=12,
                    ha="center", va="center", fontweight="bold" if win else "normal")
    chart.set(ylim=(6.5, -.5), xlim=(0, seconds.max()*1.28), yticks=[], xticks=[])
    bars = chart.barh(y, seconds, height=.5, color="#405e7a")
    chart.bar_label(bars, labels=[f"{v:.1f} s" for v in seconds], padding=5, fontsize=10)
    chart.set_title("Mean optimiser time", weight="bold", fontsize=11, loc="left", pad=8)
    for a in (ax, chart):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=7)
    fig.text(.04, .055, "Black IV RMSE in percentage points. Times include retries and "
             "additional optimisation on wider grids. Independent checks are excluded.",
             color="#405567", fontsize=10)
    fig.savefig(HERE / "overview.png", dpi=160)
    plt.close(fig)


def cap_rows():
    values = []
    for cap in (10, 12, 16):
        src = path("SPXW", "GARCH") if cap == 12 else HERE / f"cap_{cap}.json"
        r = pilot.read(src)
        ref = pilot.read(HERE / ("verify_"+src.name))
        assert ref["digest"] == pilot.digest(src) and ref["max_gap_pp"] < .005
        x = r["x"] if cap == 12 else r["run"]["x"]
        score = r["final"]["rmse_pp"] if cap == 12 else r["rmse_pp"]
        assert (r["success"] if cap == 12 else r["run"]["success"]) and r["max_grid_pp"] < .005
        values.append([cap, *[f"{v:z.5f}" for v in x], f"{score:.5f}", f"{ref['max_gap_pp']:.2g}"])
    return values


def write_summary(res, par, mat, checks):
    keys = list(LABELS)
    scores = res.pivot(index="model", columns="market", values="rmse_pp")[keys]
    scores = scores.loc[scores.mean(axis=1).sort_values().index]
    by = res.groupby("model")
    sec = by.optimizer_s.mean().loc[scores.index]
    overview(scores, sec)
    wins = mat.loc[mat.groupby(["market", "expiry"]).rmse_pp.idxmin()].model.value_counts()
    lines = [
        "# Seven one-factor volatility models on four frozen option surfaces", "",
        "GARCH diffusion gives the lowest in-sample Black implied volatility error on "
        "SPXW, GLD and TLT. Quadratic LogSV wins the positive-skew TLT+ observation "
        "and improves on Heston on all four surfaces. None fits most quotes inside the "
        "spread across the full sample. These are conditional pricing comparisons "
        "at fixed historical speeds, with four fitted parameters per surface.", "",
        "![Error and time comparison](overview.png)", "",
        "## Fit and execution time", "",
        "RMSE is measured in implied volatility percentage points. Each of the four expiries "
        "gets equal weight, split equally among its contracts. Mean is the arithmetic mean "
        "of the four surface RMSEs. Coverage counts IVs between bid and ask, inclusive. "
        "Wins count the 16 individual expiries.", "",
    ]
    rows = []
    for name, row in scores.iterrows():
        g = by.get_group(name)
        rows.append([name, *[f"{x:.4f}" for x in row], f"{row.mean():.4f}",
                     f"{g.inside.sum()}/393", int(wins.get(name, 0)), f"{sec[name]:.1f}"])
    lines += table(rows, ["Model", *keys, "Mean", "In spread", "Wins", "Mean s"])
    lines += ["### Optimiser seconds by surface", "",
              "Each time is elapsed wall time for one fit within a parallel batch. "
              "Times include both starts, rejected trials, retries, refinement and any "
              "extra boundary optimisation. Input loading, warm-up and independent validation "
              "are excluded. The common-stage column gives the mean before the extra "
              "wide-domain and boundary work. Timings depend on concurrent load.", ""]
    timing = []
    for name in scores.index:
        g = by.get_group(name).set_index("market").loc[keys]
        first = g.search_s.mean()
        timing.append([name, *[f"{v:.1f}" for v in g.optimizer_s], f"{first:.1f}",
                       f"{g.calls.mean():.0f}", f"{1000*g.optimizer_s.sum()/g.calls.sum():.0f}"])
    lines += table(timing, ["Model", *keys, "Common stage s", "Mean calls", "ms / call"])
    lines += ["## How to interpret the ranking", "",
              "- GARCH diffusion wins nine of 16 expiries, including the 12-day smiles for "
              "SPXW, GLD and TLT+. Heston wins the 12-day TLT smile. Quadratic LogSV "
              "wins the 28-, 49- and 59-day TLT+ smiles and the pooled TLT+ fit.",
              "- GARCH diffusion improves the fit on the three July 2026 surfaces. Its "
              "variance diffusion is νV. The second moment drift is "
              "2κθV + (ν² − 2κ)V². All four main fits have ν² > 2κ, precluding a "
              "finite stationary second moment of variance. That matters for long-horizon use.",
              "- TLT+ is a separate positive-skew snapshot of TLT on 2 August 2024. "
              "Exponential OU, linear LogSV and GARCH hit zero leverage, the upper "
              "martingale boundary. Quadratic LogSV permits positive leverage and reaches its "
              "level floor. Its better pooled RMSE still leaves most contracts outside the spread.",
              "- On GLD, initial return–factor correlation is about −0.27 for six models. "
              "The corresponding volatility targets range from 3.2% to 38.0%. "
              "These targets belong to different state variables and are not unconditional "
              "mean volatilities.",
              "- The 3/2 variance target hits its ceiling on every surface. Interpret that "
              "ranking conditionally on the fixed speed a and target range.",
              "- SPXW is sensitive to the GARCH volatility loading cap. The main bound is 12. "
              "At 10 the quadratic LogSV fit is slightly better. At 16 the optimum is interior. "
              "The sensitivity fits were warm-started from the main solution and timed separately.",
              "", "### SPXW GARCH cap sensitivity", ""]
    lines += table(cap_rows(), ["Cap", "Initial vol", "Target vol", "ρ", "ν", "RMSE",
                                "Max PDE gap"])
    lines += ["## Historical inputs", "",
              "The common single-speed convention is κ = κ₁ + κ₂ θP at the historical "
              "volatility target. It matches the local slope of the historical quadratic "
              "drift. Only quadratic LogSV retains both historical coefficients. "
              "The other models use this proxy, including linear LogSV and the 3/2 "
              "coefficient a. No model-specific historical series were re-estimated.", ""]
    hist = []
    for label in keys:
        r = pilot.read(path(label, "Quadratic"))
        p = r["physical"]
        hist.append([label, r["date"], *[f"{p[k]:.6f}" for k in ("kappa1", "kappa2",
                                                              "theta", "kappa")]])
    lines += table(hist, ["Market", "Date", "κ₁", "κ₂", "θP", "Single speed"])
    lines += ["## Fitted parameters", "",
              "Levels are annual volatility decimals. Target denotes the positive drift root "
              "in the model state expressed in volatility units. It is exp(m) for exponential "
              "OU, sqrt(θ) for Heston and GARCH, and sqrt(a/c) for 3/2. Relative noise is "
              "the instantaneous standard deviation of dσ/σ at inception. For LogSV it "
              "equals sqrt(β² + ε²) with correlation β divided by that quantity. "
              "The final two columns show native loadings. The full native parameters "
              "including v0, θ, m, a and c are in [parameters.csv](parameters.csv).", ""]
    for label in keys:
        lines += [f"### [{label} smiles]({pilot.CASES[label].stem}_smiles.png)", ""]
        rows = []
        for r in par[par.market == label].itertuples():
            rows.append([r.model, *[f"{v:z.5f}" for v in (r.initial_vol, r.target_vol,
                                                        r.initial_rho, r.relative_volvol)],
                         f"{r.beta:z.5f}" if pd.notna(r.beta) else "—",
                         f"{r.volvol:.5f}", r.active or "—"])
        lines += table(rows, ["Model", "Initial", "Target", "ρ", "Relative noise", "β",
                              "ν or ε", "Active bounds"])
    lines += ["## Bounds and numerical checks", "",
              "Heston follows the historical pilot with v0 in [0.0004, 0.5], θ in "
              "[0.0004, 1], ρ in [−0.98, 0.8] and ν in [0.03, 5]. Other models have "
              "initial volatility in [0.025, 0.8] and volatility target in [0.01, 1]. "
              "LogSV uses β in [−3, 3] for quadratic drift or [−3, 0] for linear drift, "
              "and orthogonal ε in [0.2, 5]. Gaussian and 3/2 allow ρ in [−0.98, 0.8]. "
              "Exponential OU and GARCH restrict ρ to [−0.98, 0]. Diffusion loading "
              "ranges are [0.01, 5] for Gaussian, [0.2, 5] for exponential OU, "
              "[0.4, 12] for GARCH and [0.4, 12/θP] for 3/2. The latter scales the "
              "maximum relative noise at the historical volatility. Bounds are "
              "study choices. The state and loading units differ across families.", "",
              "The two starting vectors use ATM IVs and historical or preset loadings. "
              "Least squares uses the package Chebyshev transform with fixed-panel Lewis "
              "inversion at degrees 56 and 80, including degree 76 retries for invalid "
              "initial prices in the SPXW Gaussian and both SPXW LogSV runs. Final valuations "
              "use adaptive Fourier integration and two "
              "larger grids. GARCH and 3/2 required wider truncation intervals and a "
              "further degree 92 optimisation. Three zero-leverage fits were rechecked "
              "with a shifted derivative coordinate. No strike was dropped or clipped.", "",
              "All 28 fits passed price bounds, parity where applicable, call monotonicity "
              "and convexity. The checks below show maximum absolute differences over "
              "all strikes and maturities in IV percentage points. The threshold was 0.005. "
              "Independent prices use analytical transforms for Heston, Gaussian and 3/2. "
              "The other models use a finite-difference transform PDE on physical state grids "
              "with 900 and 1,800 intervals, 144 and 288 time steps and Richardson "
              "extrapolation. The independent checks do not determine the fitted vectors.", ""]
    rows = []
    for name, group in checks.groupby("model"):
        rows.append([name, group.reference.iloc[0], *[f"{group[k].max():.3g}" for k in
                     ("max_optimizer_pp", "max_grid_pp", "max_independent_pp")]])
    lines += table(rows, ["Model", "Reference", "Optimiser vs final", "Grid change",
                          "Independent gap"])
    return lines


class Locals(Enum):
    SUMMARY = auto()


def run_local(local: Locals = Locals.SUMMARY):
    if local != Locals.SUMMARY:
        raise ValueError(local)
    res, par, mat, checks = collect()
    lines = write_summary(res, par, mat, checks)
    lines += ["## Files and reproduction", "",
              "See [comparison.csv](comparison.csv), [maturities.csv](maturities.csv), "
              "[quotes.csv](quotes.csv), [parameters.csv](parameters.csv), "
              "[stages.csv](stages.csv) and [validation.csv](validation.csv). "
              "Quote prices are discounted per unit of forward. Quote IVs are decimals. "
              "Each model and surface also has a JSON record with bounds, starts, input "
              "hashes and grid diagnostics.", "",
              "Run from the StochVolModels repository root with the research dependencies, "
              "the local Chebyshev package modules and tests, and the frozen "
              "[input study](../calibration_chebyshev_fixed_kappa_20261216/README.md) "
              "including its dependencies. The physical inputs are the SPX and cross-asset "
              "November 2026 records. No market downloads are required. The scripts resume "
              "from local checkpoints. For a fresh calculation in the same directory, use "
              "the commands below. The first command with --redo replaces study checkpoints.",
              "", "```powershell",
              "$py = 'C:\\Python\\StochVolModels312\\Scripts\\python.exe'",
              "$env:PYTHONPATH = (Resolve-Path src).Path",
              "$env:PYTHONDONTWRITEBYTECODE = '1'",
              "$env:OPENBLAS_NUM_THREADS = '1'",
              "$env:OMP_NUM_THREADS = '1'",
              "$env:MKL_NUM_THREADS = '1'",
              "$env:MPLBACKEND = 'Agg'",
              "$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'review_calfit_numba'",
              "$env:MPLCONFIGDIR = Join-Path $env:TEMP 'review_calfit_mpl'",
              "$study = 'papers.robust_volatility_models_2026.replication.' + "
              "'calibration_seven_chebyshev_20261216'",
              "& $py -B -m \"$study.fit\" --workers 9 --redo",
              "& $py -B -m \"$study.fit\" --check --workers 6",
              "& $py -B -m \"$study.refine\"",
              "& $py -B -m \"$study.verify\"",
              "& $py -B -m \"$study.exhibits\"",
              "```", ""]
    (HERE/"README.md").write_text("\n".join(lines), encoding="utf-8")
    source = pilot.REPO / "src" / "stochvolmodels"
    files = [*HERE.glob("*.py"), source/"models"/"one_factor.py",
             source/"pricers"/"chebyshev_pricer.py", source/"tests"/"_chebyshev_references.py"]
    save(HERE/"metadata.json", dict(environment=pilot.environment(),
                                    source_sha256={f.name: pilot.digest(f) for f in files}))
    print("\n".join(lines[:18]))
    print(checks.max_independent_pp.max(), "max independent gap in pp")


if __name__ == '__main__':
    run_local(local=Locals.SUMMARY)
