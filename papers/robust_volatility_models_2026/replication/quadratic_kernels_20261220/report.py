"""Present the historical quadratic LogSV comparison at 38 valuation dates."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from . import diagnostics as dx
from . import estimate as est
from .diagnostics import ASSETS
from .estimate import BASE, HERE, MAIN, ORDER, ROOT, core

NAMES = dict(original="Original", positive="Positive", affine="Affine")
COLORS = dict(original="#4E657C", positive="#097468", affine="#B34623")
INK, SLATE = "#132F41", "#415A6A"


def table(name):
    return pd.read_csv(HERE/(name+".csv"), float_precision="round_trip")


def fmt(x, digits=2):
    if np.isnan(x):
        return "—"
    if np.isinf(x):
        return "∞"
    if abs(x) >= 1.e5 or 0 < abs(x) < 10**(-digits):
        return f"{x:.3g}"
    return f"{x:,.{digits}f}"


def signed(x):
    return f"{x:+.4f}" if abs(x) >= .00005 else "0.0000"


def chart(t):
    """Each dot is one fitted invariant RMS. Diamonds show the 30-day index at fixed spot."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.35))
    fig.subplots_adjust(left=.105, right=.965, top=.78, bottom=.158, hspace=.62, wspace=.32)
    ticks = [10, 30, 100, 300, 1000, 3000, 10000, 30000]
    for asset, ax in zip(ASSETS, axes.flat, strict=True):
        sub = t[t.asset == asset]
        ax.set_title(asset, loc="left", color=INK, fontsize=13, weight="bold", pad=9)
        ax.set_title(f"{sub.market.nunique()} surfaces", loc="right", color=SLATE,
                     fontsize=10, pad=10)
        ax.set_xscale("log")
        ax.set_xlim(8, 38500)
        ax.set_ylim(2.52, -.52)
        ax.set_xticks(ticks, [f"{k:,}" for k in ticks], fontsize=8.5, color=SLATE)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks([0, 1, 2], list(NAMES.values()), color=INK, fontsize=10)
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color="#D8E2E8", lw=.75)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i, spec in enumerate(MAIN):
            g = sub[sub.spec == spec]
            finite = g[np.isfinite(g.RMS_pct)].sort_values("date")
            ax.axhline(i, color="#E3EBEE", lw=.75)
            ax.scatter(finite.RMS_pct, i+np.linspace(-.24, .24, len(finite)),
                       color=COLORS[spec], edgecolor="white", lw=.45, s=33, zorder=3)
            ax.scatter([g.Q_index30_pct.median()], [i], marker="D", color="white",
                       edgecolor=INK, s=50, linewidth=1.55, zorder=4)
            if len(finite) < len(g):
                label = ("without an invariant law" if asset == "GLD" else "with infinite RMS")
                ax.text(235 if asset == "GLD" else 10000, i, f"{len(g)-len(finite)} {label}",
                        fontsize=8.4, color=SLATE, ha="center", va="center",
                        bbox=dict(facecolor="white", edgecolor="none", pad=2))
    fig.text(.027, .925, "Short-horizon index levels and long-run volatility", color=INK,
             fontsize=19.5, weight="bold")
    fig.text(.027, .863, "Dots show stationary RMS volatility for individual fits. "
             "Diamonds show the median 30-day index at a common starting volatility.",
             fontsize=10.7, color=SLATE)
    fig.text(.027, .064, "Annual volatility (%) on a logarithmic scale", color=INK,
             fontsize=10, weight="bold")
    fig.text(.965, .064, "Historical index pricing measure   /   Minimum margin 0.10 "
             "for Positive and Affine", color=SLATE, ha="right", fontsize=9.5)
    fig.savefig(HERE/"volatility.png", dpi=156)
    plt.close(fig)


def headline(lines, s, c):
    a = c.loc["affine", "positive", "Panel"]
    b = c.loc["positive", BASE, "Panel"]
    lines.extend([
        "# Quadratic LogSV across 38 historical estimation windows", "",
        "20 December 2026 · [StochVolModels](https://github.com/ArturSepp/StochVolModels) "
        "· Artur Sepp and Parviz Rakhmonov · [CITATION.cff](../../../../CITATION.cff)", "",
        f"**Both stationary variance moments are finite on all 38 dates with a positive margin.** "
        f"With the proportional kernel it cost {abs(b.mean_delta):.3f} total log-likelihood "
        "units per history on average. The estimated long-run volatility remained high, "
        "particularly for GLD and TLT.", "",
        f"Allowing the linear drift coefficient to change improved the fit on "
        f"{int(a.improves)} of 38 dates at the same margin floor. The median increase was "
        f"{a.median_delta:.3f} log-likelihood units. The gain was concentrated in SPX, "
        "where the physical quadratic coefficient fell to zero on all nine dates. "
        "The extra coefficient left most pricing margins at their lower limit.", "",
        "These results concern the pricing measure used for the historical 30-day index "
        "equation, denoted Q_h. The independent option-surface calibrations do not enter "
        "the objective. No options were recalibrated.", "",
        "[38 paired histories](main_panel.csv) · [Estimates and moments](estimates.csv) "
        "· [Dated comparisons](contrasts.csv) "
        "· [Model summaries](summary.csv) · [Likelihood comparisons](likelihoods.csv) "
        "· [Checks](checks.json)", "",
        "## Main specifications", "",
        "Under P the drift of volatility is A + B_Pσ − C_Pσ². Under Q_h it is A + B_Qσ − C_Qσ². "
        "The index map uses C_Q = max(β, 0) + m, with β = ρv. In all three fits, A, β and "
        "the total diffusion v are common to the two measures within a date.", "",
        "| Specification | Restriction on B_Q | Minimum m | Free parameters |",
        "|---|---|---:|---:|",
        "| Original proportional | B_Q = B_P | 0 | 9 |",
        "| Positive-margin proportional | B_Q = B_P | 0.10 | 9 |",
        "| Affine, deterministic plus proportional | B_Q = B_P + b, unrestricted b | 0.10 | 10 |",
        "", "The minimum of 0.10 is a design choice in C units, matching the previous "
        "margin perturbation. Sensitivities at 0.01 and 1.00 use full re-estimation. "
        "The affine shift b can be generated by a deterministic price of the orthogonal "
        "shock. Only the drift difference is identified.", "",
        "## Likelihood comparison", "",
        "Each fit maximises the same joint Gaussian quasi-log-likelihood of returns, "
        "realised variance and index levels. Δℓ is the change in total log likelihood "
        "within a history. Positive favours the first specification. Scores per session "
        "divide each total by its own sample length before averaging. Every surface has "
        "equal weight. The windows overlap substantially.", "",
        "| Specification | Mean score/session | Mean Δℓ vs original | Median Δℓ "
        "| Higher / tied / lower | Exact / all floor hits | Other bounds | Both moments finite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spec in MAIN:
        r = s.loc[spec, "Panel"]
        if spec == BASE:
            compare = "— | — | —"
        else:
            z = c.loc[spec, BASE, "Panel"]
            compare = (f"{signed(z.mean_delta)} | {signed(z.median_delta)} | "
                       f"{int(z.improves)} / {int(z.ties)} / {int(z.worse)}")
        lines.append(f"| {NAMES[spec]} | {r.mean_score:.7f} | {compare} "
                     f"| {int(r.margin_exact)} / {int(r.margin_bound)} "
                     f"| {int(r.other_bounds)} | {int(r.finite_both)} / 38 |")
    lines.extend([
        "", "Ties are within 10⁻⁶ in total log likelihood. Exact counts are within 10⁻⁸ "
        "of the floor. Panel counts use the existing tolerance of 10⁻⁴ of the bounded "
        "search interval. The original BTC fit on 29 September 2023 has m = 0.006827 "
        "and accounts for the extra panel hit.", "",
        "### Contribution of the free linear coefficient at the same floor", "",
        "The two score contributions use the state sequence of each fitted model. "
        "The return and realised-variance contribution therefore also reflects changes "
        "in the information from earlier index observations.", "",
        "| Asset | Dates | Mean Δℓ | Median Δℓ | Mean Δℓ/session | Mean index Δℓ "
        "| Mean return and RV Δℓ | AIC wins | BIC wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for asset in (*ASSETS, "Panel"):
        g = c.loc["affine", "positive", asset]
        lines.append(f"| {asset} | {int(g.n)} | {signed(g.mean_delta)} "
                     f"| {signed(g.median_delta)} | {g.mean_per_session:+.7f} "
                     f"| {signed(g.mean_index)} | {signed(g.mean_return_rv)} "
                     f"| {int(g.better_AIC)} | {int(g.better_BIC)} |")
    lines.extend([
        "", "AIC and BIC use nominal parameter counts and n sessions per history. "
        "The extra coefficient costs 1 or ½ log n units of log likelihood, respectively. "
        "These are descriptive penalties for a quasi-likelihood with binding bounds. "
        "They provide no formal significance test or out-of-sample evidence.", "",
        "## Binding constraints and drift coefficients", "",
        "C_Q ≥ 0 and C_Q − β ≥ 0 are the density and stock-martingale conditions. At a "
        "strictly positive m floor neither inequality is an equality. A hit on the "
        "imposed positive floor is a separate event. K = κ₁ + κ₂θₚ is the physical speed. "
        "Numerical columns after the counts are medians.", "",
        "| Model | Asset | Dates | m bound | Other | C_Q = 0 | C_Q = β | B_Q − B_P "
        "| B_Q | C_Q | K |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for asset in ASSETS:
        for spec in MAIN:
            g = s.loc[spec, asset]
            lines.append(f"| {NAMES[spec]} | {asset} | {int(g.surfaces)} "
                         f"| {int(g.margin_bound)} | {int(g.other_bounds)} "
                         f"| {int(g.C_zero)} | {int(g.stock_equality)} "
                         f"| {g.median_shift:.3f} | {g.median_B:.3f} "
                         f"| {g.median_C:.3f} | {g.median_K:.3f} |")
    lines.extend([
        "", "The only additional binding coordinate in the main panel is κ₂θₚ in the "
        "affine SPX fits. With θₚ positive, κ₂ = 0 gives linear physical drift. "
        "All nine also hit the pricing-margin floor, so those counts overlap.", "",
        "## Stationary moments under the index pricing measure", "",
        "V = σ². The table reports medians over dates on which the indicated statistic "
        "is finite. Counts give the respective denominators. RMS is annual volatility "
        "in percent. E[V] and E[V²] use decimal volatility units. No infinities were "
        "replaced by numerical caps.", "",
        "| Model | Asset | Finite E[V] | Finite E[V²] | E[V] | E[V²] | RMS (%) "
        "| 30-day index (%) |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for asset in ASSETS:
        for spec in MAIN:
            g = s.loc[spec, asset]
            lines.append(f"| {NAMES[spec]} | {asset} | {int(g.n_E_V)} / {int(g.surfaces)} "
                         f"| {int(g.n_E_V2)} / {int(g.surfaces)} | {fmt(g.median_E_V,4)} "
                         f"| {fmt(g.median_E_V2,4)} | {fmt(g.median_RMS_pct,1)} "
                         f"| {g.median_index:.2f} |")
    lines.extend([
        "", "The 30-day column evaluates all three maps at the original fitted physical "
        "θₚ on each date. This controlled comparison holds current volatility fixed. "
        "It illustrates the difference between a short-dated index and the long-run "
        "distribution. It is not a forecast or an observed quote.", "",
        "![Stationary RMS and 30-day index comparison](volatility.png)", "",
        "Six original GLD estimates lack an invariant law. Two BTC estimates have an "
        "invariant law with infinite E[V]. Nine SPX estimates have finite E[V] and "
        "infinite E[V²]. On the other 21 dates both are finite.", "",
        "With A and C_Q positive, σ has a generalised inverse Gaussian law. For "
        "λ = 2B_Q/v² − 1 and z = 4√(AC_Q)/v², the moment of order r is "
        "`(A/C_Q)^(r/2) K_(λ+r)(z) / K_λ(z)`, with K the modified Bessel function. "
        "When C_Q = 0, the inverse gamma shape is 1 − 2B_Q/v². It must exceed 0, 2 "
        "and 4 for stationarity, finite E[V] and finite E[V²], respectively.", "",
        "A small positive C_Q guarantees eventual quadratic damping when A is positive. "
        "It can leave the stationary distribution at very high volatility when B_Q is "
        "positive. The stationary calculations integrate over the full positive axis. "
        "The finite grid is used only for the short-horizon index map.", "",
    ])

def comparisons(lines, d, s, c, pairs, checks):
    main = d[d.spec.isin(MAIN)]
    finite = main.pivot(index="market", columns="spec", values="finite_second")
    assert finite.notna().all().all()
    matched = main[main.market.isin(finite.index[finite.all(axis=1)])]
    mix = matched[matched.spec == BASE].asset.value_counts()
    assert mix.to_dict() == {"GLD": 3, "TLT": 10, "BTC": 8}
    lines.extend([
        "### Stationary moments on the same 21 surfaces", "",
        "Each column gives the median across the same three GLD, ten TLT and eight BTC "
        "histories. All three models have finite first and second moments of V on this subset. "
        "It excludes every SPX history, so the results describe only part of the panel.", "",
        "| Model | E[V] | E[V²] | RMS (%) |",
        "|---|---:|---:|---:|",
    ])
    for spec in MAIN:
        obs = matched[matched.spec == spec]
        lines.append(f"| {NAMES[spec]} | {fmt(obs.E_V.median(), 4)} | "
                     f"{fmt(obs.E_V2.median(), 4)} | {fmt(obs.RMS_pct.median(), 1)} |")
    lines.extend([
        "", "## Sensitivity to the minimum margin", "",
        "All parameters were re-estimated for each floor. Each row contains 38 fits. "
        "The last four columns are median stationary RMS by asset in annual percent.", "",
        "| Model | Floor | Mean Δℓ vs original | Floor hits | Other bounds "
        "| Both moments finite | SPX | GLD | TLT | BTC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for suffix in ("_low", "", "_high"):
        for kind in ("positive", "affine"):
            spec = kind+suffix
            g = s.loc[spec, "Panel"]
            z = c.loc[spec, BASE, "Panel"]
            rms = " | ".join(fmt(s.loc[spec, asset].median_RMS_pct, 1) for asset in ASSETS)
            lines.append(f"| {NAMES[kind]} | {est.FLOORS[spec]:.2f} | {signed(z.mean_delta)} "
                         f"| {int(g.margin_bound)} | {int(g.other_bounds)} "
                         f"| {int(g.finite_both)} | {rms} |")
    lines.extend([
        "", "The 30-day index data place limited restrictions on the long-run moments. "
        "This is most visible in GLD. A strict floor guarantees existence in these fits "
        "but the size of the moments remains sensitive to that choice. The affine model "
        "also changes the physical speeds, so using its estimates for option calibration "
        "would constitute a new experiment.", "",
        "### What the choice of floor changes", "",
        "| Floor | Affine vs positive, mean Δℓ | Median Δℓ | AIC wins | BIC wins "
        "| GLD positive index | GLD positive RMS | GLD affine index | GLD affine RMS |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for suffix in ("_low", "", "_high"):
        a, b = "affine"+suffix, "positive"+suffix
        v = c.loc[a, b, "Panel"]
        cells = [f"{est.FLOORS[a]:.2f}", signed(v.mean_delta), signed(v.median_delta),
                 str(int(v.better_AIC)), str(int(v.better_BIC))]
        for spec in (b, a):
            h = s.loc[spec, "GLD"]
            cells.extend([fmt(h.median_index, 2)+"%", fmt(h.median_RMS_pct, 1)+"%"])
        lines.append("| "+" | ".join(cells)+" |")
    lines.extend([
        "", "## Dated results", "",
        "Both changes are against the original fit. The last three columns link to "
        "the estimated vectors and all starting solutions. Values are stationary RMS "
        "in percent. A dash indicates no invariant law and ∞ indicates a divergent mean "
        "of variance. An asterisk marks finite mean with infinite second moment of "
        "variance.", "",
        "| Asset and date | Sessions | Original score/session | Positive Δℓ | Affine Δℓ "
        "| Original RMS | Positive RMS | Affine RMS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    data = d.set_index(["market", "spec"])
    diff = pairs.set_index(["market", "spec", "reference"])
    for asset in ASSETS:
        part = d[(d.spec == BASE) & (d.asset == asset)].sort_values("date")
        for r in part.itertuples():
            cells = []
            for spec in MAIN:
                rec = data.loc[(r.market, spec), :]
                txt = fmt(rec.RMS_pct, 1)
                if rec.status == "infinite E[V^2]":
                    txt += "∗"
                cells.append(f"[{txt}]({rec.history})")
            delta = [signed(diff.loc[(r.market, m, BASE), "delta_loglik"]) for m in MAIN[1:]]
            lines.append(f"| {asset} {r.date} | {r.n:,} | {r.mean_score:.6f} | "
                         +" | ".join(delta+cells)+" |")
    val = c.loc["affine", "positive", "Panel"]
    lines.extend([
        "", "## Estimation and numerical checks", "",
        "- The [panel data loader](../own_speed_panel_20261220/history.py) checks the "
        "original input hashes, dates and sample sizes. Estimates use demeaned returns, "
        "realised variance and the volatility index through the preceding close. The "
        "SPX proxy is SPY Risk Lab variance. BTC closes are at 08:00 UTC. Calendar factors "
        "are 252 for SPX, GLD and TLT and 365 for BTC.",
        "- Each run re-estimates all physical coefficients and measurement parameters "
        "with two original starts. Positive fits also start from the feasible projection "
        "of the control. Affine fits additionally start at the fitted positive model "
        "with zero shift. Sensitivity fits include the corresponding primary solution "
        "where distinct. L-BFGS-B uses the original bounds, scaling and stopping settings "
        "for the shared coordinates. The extra shift is unbounded. Raw margin limits are "
        "the stated floor and 160. The optimiser stores 0.20 times the margin.",
        f"- Across {checks['records']} fits there were {checks['starts']} starts and "
        f"{checks['unsuccessful']} unsuccessful attempts. The maximum spread in converged "
        f"scores per session was {checks['max_start_gap']:.3g}. Re-estimating the original "
        "model reproduced all 38 archived parameter vectors within tolerance. The maximum "
        f"absolute score change was {checks['exact_baseline_max']:.3g}.",
        f"- Replaying each converged solution through the original filter changed scores "
        f"by at most {checks['replay_max']:.3g}. All specifications use the same seven "
        "Gauss–Hermite nodes. The 301-node, 48-step index map on "
        "[0.004, 5] was checked at 601 nodes and 96 steps, then at 901 nodes and "
        f"144 steps on [0.002, 10]. The largest absolute score shifts per session were "
        f"{checks['max_fine_per_session']:.3g} and {checks['max_wide_per_session']:.3g}. "
        f"Affine improved on Positive on {int(val.fine_better)} and {int(val.wide_better)} "
        "dates respectively, with the fitted parameters held fixed.",
        f"- At zero quadratic pricing coefficient, an independent matrix exponential "
        f"for the conditional variance integral agreed with the wide-grid 30-day index "
        f"within {checks['exact_C0_map_max_pp']:.5g} volatility points at the anchor. "
        "Direct quadrature of the untruncated stationary density agreed with the Bessel "
        f"moment formulas to a maximum relative error of {checks['max_moment_error']:.3g}.",
        "", "## Reproduction", "",
        "Run from the repository root with the frozen input files. To recheck a completed "
        "run, set the environment as below and run only diagnostics and report. "
        "The estimator resumes from completed history files when inputs match.", "",
        "```powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'",
        "$env:NUMEXPR_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'",
        "$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'svm_own_speed_20261220'",
        '$py = "$env:SystemDrive\\Python\\StochVolModels312\\Scripts\\python.exe"',
        "$pkg = 'papers.robust_volatility_models_2026.replication.quadratic_kernels_20261220'",
        '& $py -B -m "$pkg.estimate" --workers 10',
        '& $py -B -m "$pkg.diagnostics"',
        '& $py -B -m "$pkg.report"',
        "```", "",
        "[Estimation](estimate.py) · [Validation and moments](diagnostics.py) · "
        "[Tables and figure](report.py) · [Run record](run_record.json)", "",
    ])


def record():
    log = core.read(est.RUN)
    sources = log["inputs"].copy()
    for path in (Path(dx.__file__), Path(__file__)):
        sources[path.relative_to(ROOT).as_posix()] = core.digest(path)
    files = [p for p in HERE.rglob("*") if p.is_file() and p.name != "run_record.json"
             and p.suffix in (".json", ".py", ".csv", ".png", ".md", ".tex")]
    results = {p.relative_to(HERE).as_posix(): core.digest(p) for p in sorted(files)}
    assert all(results[k] == v for k, v in log["outputs"].items())
    est.save(HERE/"run_record.json", dict(
        inputs_sha256_relative_to_repository=sources,
        outputs_sha256_relative_to_here=results,
        packages={k: metadata.version(k) for k in
                  ("numpy", "pandas", "scipy", "numba", "matplotlib", "stochvolmodels")},
        sessions=log["sessions"], environment=log["environment"]))


class Locals(Enum):
    REPORT = "report"


def run_local(local=Locals.REPORT):
    if local != Locals.REPORT:
        raise ValueError(local)
    d = table("estimates")
    s = table("summary").set_index(["spec", "asset"]).sort_index()
    pairs = table("contrasts")
    c = table("likelihoods").set_index(["spec", "reference", "asset"]).sort_index()
    checks = core.read(HERE/"checks.json")
    assert len(d) == len(ORDER)*38 == checks["records"]
    assert core.digest(Path(dx.__file__)) == checks["analysis_sha256"]
    main = d[d.spec.isin(MAIN)]
    assert set(main.other.dropna()) == {"kappa2_times_theta.lower"}
    spx = main[(main.spec == "affine") & (main.asset == "SPX")]
    assert (spx.C_P == 0).all() and spx.exact.all()
    lines = []
    headline(lines, s, c)
    comparisons(lines, d, s, c, pairs, checks)
    # One row per surface, with explicit reference and treatment column names.
    columns = ["mean_score", "loglik", "margin", "slack", "binding", "other", "B_Q", "C_Q",
               "K", "law", "status", "E_V", "E_V2", "RMS_pct", "Q_index30_pct"]
    panel = main[main.spec == BASE].set_index("market")[["asset", "date", "start", "end", "n"]]
    for spec in MAIN:
        block = main[main.spec == spec].set_index("market")[columns]
        panel = panel.join(block.add_prefix(spec+"_"), validate="one_to_one")
    for spec, other in dx.PAIRS:
        subset = pairs[(pairs.spec == spec) & (pairs.reference == other)].set_index("market")
        panel[spec+"_vs_"+other] = subset.delta_loglik
    panel.sort_values(["asset", "date"]).to_csv(HERE/"main_panel.csv", lineterminator="\n")
    chart(main)
    (HERE/"REPORT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    record()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    run_local()
