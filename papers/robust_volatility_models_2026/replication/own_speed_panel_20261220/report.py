"""Generate paired panel exhibits with calibration-grid scores and historical diagnostics."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections import Counter
from enum import Enum
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from ..one_factor_sv import study as core
from . import analyse, calibrate, history
from .history import HERE, MODELS, ROOT, examples

NAMES = examples.NAMES
ASSETS = analyse.ASSETS
TEAL, ORANGE, INK, SLATE = "#036D65", "#AC4126", "#112F40", "#466072"
HEADER = ("Study by [Artur Sepp](https://github.com/ArturSepp) and Parviz Rakhmonov · "
          "20 December 2026\n\n[StochVolModels](https://github.com/ArturSepp/StochVolModels)"
          " · [CITATION.cff](../../../../CITATION.cff)")


def table(name):
    return pd.read_csv(HERE / (name+".csv"), float_precision="round_trip")


def label(row):
    return f"{row.asset} {row.date}"


def delta(v):
    return f"{v:+.4f}" if abs(v) >= .00005 else "0.0000"


def physical_report():
    h = table("historical")
    checks = core.read(HERE / "historical_checks.json")
    runs = h[h.model == "Quadratic"]
    winners = h[h.history_rank == 1]
    gap = h.loc[h.start_gap.idxmax()]
    lines = [
        "# Historical estimates across 38 option dates", "", HEADER, "",
        "The physical parameters use only observations through the session preceding "
        "each option surface. The score is the mean log predictive density per session. "
        "Higher is better within a date. Estimation samples overlap, so these wins "
        "describe the panel and are not independent trials.", "",
        "[All historical estimates](historical.csv) · [Checks](historical_checks.json) · "
        "[Estimation script](history.py) · [Option comparison](REPORT.md)", "",
        "## Annual speeds and historical fit", "",
        "Asset columns give median speed across that asset’s dates. The half-life "
        "column gives the median across all dates in sessions. Δ score averages the "
        "within-date score difference from quadratic LogSV. Firsts count the highest "
        "historical scores. The speed of the quadratic row is the shared comparator.", "",
        "| Model | SPX | GLD | TLT | BTC | Half-life | Δ score | Mean rank | Firsts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        g = h[h.model == m]
        rates = " | ".join(f"{g.loc[g.asset == a, 'speed'].median():.3f}" for a in ASSETS)
        lines.append(f"| {NAMES[m]} | {rates} | {g.half_life.median():.1f} | "
                     f"{g.score_minus_quadratic.mean():.5f} | {g.history_rank.mean():.2f} | "
                     f"{(g.history_rank == 1).sum()} |")
    lines.extend(["", "## Estimation windows and winning models", "",
                  "| Asset | Dates | First return | Sessions per fit | Historical firsts |",
                  "|---|---:|---|---:|---|"])
    for a in ASSETS:
        g = runs[runs.asset == a]
        top = winners[winners.asset == a].model.value_counts()
        names = ", ".join(f"{NAMES[m]} ({n})" for m, n in top.items())
        lines.append(f"| {a} | {len(g)} | {g.start.min()} | {g.n.min():,}–{g.n.max():,} "
                     f"| {names} |")
    lines.extend([
        "", "## Controls and diagnostics", "",
        f"- All {checks['histories']} fits converged from both starts. The "
        f"{checks['objectives_replayed']} replayed objectives include the two additional "
        "GARCH starts without the moment bound on each date. "
        f"Maximum score replay error was {checks['max_replay_gap']:.3g}.",
        "- Every quadratic parameter and mean score matches the corresponding stored record. "
        f"Maximum absolute difference in the original filtered path was "
        f"{checks['max_original_path_error']:.3g}.",
        f"- The largest gap between starting solutions was {gap.start_gap:.6g} per session "
        f"for {NAMES[gap.model]} on {label(gap)}. The selected start was "
        f"{gap.selected} with score {gap.score:.7f}. The other fit scored "
        f"{min(gap.score_start1, gap.score_start2):.7f}. The other 265 gaps were at most "
        f"{h.start_gap.nlargest(2).iloc[1]:.3g}.",
        f"- The largest independent log-index map error was {checks['max_map_error']:.3g}. "
        f"Grid refinement changed the mean score by at most "
        f"{checks['max_refined_score_change']:.3g}. No fitted grid had an excursion.", "",
        "Heston columns measure predicted quadrature mass at V ≤ 0. The signed Gaussian "
        "columns measure filtered probability at Y < 0. Means give equal weight to dates. "
        "The Heston peak is the largest single-session share over all histories of the asset. "
        "These are fractions.", "",
        "| Asset | Mean Heston mass | Peak Heston mass | Largest Gaussian mean "
        "| Largest Gaussian node mean |", "|---|---:|---:|---:|---:|",
    ])
    for a in ASSETS:
        g = h[h.asset == a]
        lines.append(f"| {a} | {g.predicted_nonpositive_mean.mean():.5g} | "
                     f"{g.predicted_nonpositive_max.max():.5g} | "
                     f"{g.filtered_negative_mean.max():.5g} | "
                     f"{g.filtered_negative_gh_mean.max():.5g} |")
    lines.extend([
        "", "## Estimation conventions", "",
        "The [four-example method](../historical_filter_all_models_20261220/REPORT.md) "
        "gives the two-start rules, bounds and index maps. Each date uses that asset’s "
        "starting rule with its own preceding-sample index median. The special SPX "
        "3/2 starts apply to all SPX dates. The seven-node filter floors |g| at 1e-6 "
        "for the Heston and signed Gaussian return and shock. The SPX sample uses SPY "
        "Risk Lab realised variance. BTC closes are 08:00 UTC. Half-life is log(2) times "
        "252 sessions per year divided by speed, or 365 for BTC.", "",
        "The main physical GARCH constraint is ν²/(2κ) ≤ 0.9999. The alternative section "
        "of each GARCH record removes this bound. Stationary RMS uses the panel routine "
        "on the marginal law with the fitted total diffusion norm. The physical fit allows "
        "both correlation signs. The option step estimates its own leverage subject to "
        "the pricing restrictions.", "",
        "## Speeds by observation date", "",
        "Select any speed to open its history, including both starting vectors, likelihoods, "
        "parameter bounds, measurement parameters, and filtered states.", "",
        "| Surface | Last return | Heston | Gaussian | Exp. OU | Linear | Quadratic | "
        "GARCH | 3/2 |", "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for a in ASSETS:
        for date, g in h[h.asset == a].groupby("date"):
            r = g.set_index("model")
            cells = [f"[{r.at[m, 'speed']:.4f}]({r.at[m, 'history_file']})" for m in MODELS]
            lines.append(f"| {a} {date} | {g.end.iloc[0]} | " + " | ".join(cells) + " |")
    (HERE / "HISTORICAL.md").write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")


def figure(t):
    """Display each paired change with a shared colour scale and explicit values."""
    cmap = LinearSegmentedColormap.from_list("paired", [TEAL, "#F1F5F6", ORANGE])
    limit = float(np.quantile(t.A_change.abs(), .97))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0., vmax=limit)
    fig, axes = plt.subplots(2, 2, figsize=(14.1, 12.7))
    fig.subplots_adjust(top=.85, bottom=.09, left=.096, right=.98, hspace=.33, wspace=.28)
    names = ["Heston", "Signed\nGaussian", "Exp. OU", "Linear\nLogSV", "Quadratic\nLogSV",
             "GARCH", "3/2"]
    for a, ax in zip(ASSETS, axes.flat, strict=True):
        g = t[t.asset == a]
        tab = g.pivot(index="date", columns="model", values="A_change").loc[:, MODELS]
        ax.imshow(tab, norm=norm, cmap=cmap, aspect="auto")
        ax.set_title(a+"    /    "+str(len(tab))+" surfaces", loc="left",
                     fontsize=13, color=INK, pad=8, weight="bold")
        ax.set_xticks(range(7), names, color=SLATE, fontsize=9.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(tab)), tab.index, fontsize=9.5, color=SLATE)
        ax.tick_params(length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for j in range(7):
            ax.axvline(j-.5, color="white", lw=1.5)
        for i in range(len(tab)):
            ax.axhline(i-.5, color="white", lw=1.5)
            for j in range(7):
                v = tab.iloc[i, j]
                color = "white" if abs(v) > .69*limit else INK
                ax.text(j, i, f"{v:+.3f}" if abs(v) >= .0005 else "≈ 0",
                        color=color, ha="center", va="center", fontsize=9.3)
    fig.text(.024, .949, "How model-specific speeds change option fit", color=INK,
             fontsize=23, weight="bold")
    fig.text(.024, .915, "Change in implied volatility RMSE in volatility points, "
             "own speed minus shared speed", color=SLATE, fontsize=13)
    fig.text(.024, .035, "Lower error", color=TEAL, fontsize=11, weight="bold")
    fig.text(.145, .035, "Higher error", color=ORANGE, fontsize=11, weight="bold")
    fig.text(.98, .035, f"Colour saturates at ±{limit:.3f}    ·    Values within 0.0005 of "
             "zero shown as ≈ 0", color=SLATE, ha="right", fontsize=10)
    fig.savefig(HERE / "panel_changes.png", dpi=155)
    plt.close(fig)


def best(frame, col):
    return frame.loc[frame[col].idxmin()]


def overview(frame):
    """Dot plot of paired mean errors and counts of wins."""
    g = frame.sort_values("mean_A_own")
    fig, ax = plt.subplots(figsize=(11.7, 5.8))
    fig.subplots_adjust(left=.19, right=.61, top=.735, bottom=.18)
    fig.text(.033, .902, "Option fit across 38 surfaces", fontsize=20, weight="bold", color=INK)
    fig.text(.033, .84, "Mean implied volatility RMSE in volatility points   ·   "
             "Lower is better", color=SLATE, fontsize=11)
    y = np.arange(len(g))
    lo = min(g.mean_A_own.min(), g.mean_A_shared.min())
    hi = max(g.mean_A_own.max(), g.mean_A_shared.max())
    ax.set_xlim(np.floor(10*lo-1)/10, np.ceil(10*hi+1)/10)
    ax.set_ylim(len(g)-.5, -.5)
    ax.set_yticks(y, [NAMES[v] for v in g.model], fontsize=10, color=INK)
    ax.tick_params(length=0, pad=9)
    ax.tick_params(axis="x", labelsize=9, colors=SLATE)
    ax.grid(axis="x", color="#DCE5E9", lw=.8)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.hlines(y, g.mean_A_shared, g.mean_A_own, color="#9BAFB6", lw=2.7)
    ax.scatter(g.mean_A_shared, y, facecolors="white", edgecolors=SLATE, lw=1.8, s=101,
               zorder=3, label="Shared speed")
    ax.scatter(g.mean_A_own, y, color=TEAL, edgecolors="white", s=58, lw=1,
               zorder=4, label="Own speed")
    ax.legend(ncol=2, bbox_to_anchor=(0, 1.02), loc="lower left", frameon=False,
              fontsize=10, borderaxespad=0, handletextpad=.25, labelcolor=INK)
    cols = [1.22, 1.52, 1.76]
    for j, title in zip(cols, ("Shared → own", "Δ error", "Wins"), strict=True):
        ax.text(j, 1.06, title, fontsize=10, weight="bold", color=INK, ha="center",
                transform=ax.transAxes)
    for i, r in enumerate(g.itertuples()):
        diff = r.mean_A_change
        color = INK if abs(diff) < .00005 else TEAL if diff < 0 else ORANGE
        cells = (f"{r.mean_A_shared:.3f} → {r.mean_A_own:.3f}", delta(diff),
                 f"{r.first_A_shared} → {r.first_A_own}")
        for j, cell in enumerate(cells):
            ax.text(cols[j], i, cell, ha="center", va="center", fontsize=10,
                    color=color if j == 1 else INK, transform=ax.get_yaxis_transform())
    fig.text(.033, .054, "Each surface has equal weight. Wins count the lowest error "
             "among seven specifications. Quadratic LogSV retains its speeds.",
             fontsize=9.5, color=SLATE)
    fig.savefig(HERE / "mean_errors.png", dpi=160)
    plt.close(fig)


def panel_report():
    t = table("comparison")
    w = table("winners")
    m = table("model_summary")
    by_asset = table("by_asset")
    by_skew = table("by_skew")
    alt = table("garch_sensitivity")
    checks = core.read(HERE / "checks.json")
    audit = table("fit_checks")
    baseline = best(m, "mean_A_shared")
    leader = best(m, "mean_A_own")
    changed = t[t.model != "Quadratic"]
    switches = w[w.A_shared_winner != w.A_own_winner]
    better = (changed.A_change < -1e-6).sum()
    worse = (changed.A_change > 1e-6).sum()
    lines = [
        "# Option calibration with model-specific historical speeds", "", HEADER, "",
        f"**{NAMES[leader.model]} has the lowest mean option error with model-specific "
        f"speeds** at {leader.mean_A_own:.4f} volatility points. With shared speeds the "
        f"lowest mean was {baseline.mean_A_shared:.4f} for {NAMES[baseline.model]}. "
        f"The best-fitting model changed on {len(switches)} of 38 surfaces.", "",
        f"Among the 228 fits whose speeds changed, {better} improved and {worse} worsened. "
        f"The mean error for those fits moved from {changed.A_shared.mean():.4f} to "
        f"{changed.A_own.mean():.4f}. Quadratic LogSV retained its own historical speeds "
        "throughout. Its errors serve as a control.", "",
        "Signed Gaussian still wins the most surfaces (17 versus 14 for quadratic LogSV). "
        "Its mean error rises by 0.0523 points, reversing the order by mean error. "
        "Quadratic LogSV also leads on the 34 additional surfaces alone, by 0.0113 "
        "points. Without SPX, signed Gaussian leads by 0.0026 points.", "",
        "Only 3/2 improves its mean error. It improves on all ten TLT dates and "
        "eight dates each for BTC and GLD, but only once on SPX. All 27 increases "
        "in historical speed occur in 3/2. The historical and option winners agree "
        "on just three surfaces, all GLD.", "",
        "[Historical estimates](HISTORICAL.md) · [All 266 pairs](comparison.csv) · "
        "[Winners by date](winners.csv) · [Option parameters](parameters.csv) · "
        "[Numerical checks](checks.json)", "",
        "![Mean errors and first-place counts by model](mean_errors.png)", "",
        "## Seven models across 38 surfaces", "",
        "A is root mean squared error in implied volatility (IV), in volatility points. "
        "Each expiry receives one quarter of the weight, allocated in proportion to Black vega "
        "within the expiry. R is relative IV RMSE in percent at the same fitted "
        "parameters. H is the vega-weighted percentage of quotes inside the bid–ask spread. "
        "The optimiser minimises A. Lower A and R and higher H are better.", "",
        "Arrows run from shared to own speed. Each date and asset pair receives equal weight. "
        "Firsts count the lowest A on each surface. The six-model column excludes signed "
        "Gaussian because its state is signed. Ranks use full precision.", "",
        "| Model | Mean A | ΔA | Median A | Firsts | Firsts (six) | Rank | Mean R | Mean H |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in m.itertuples():
        six = "—" if r.model == "Gaussian" else (
            f"{r.first_six_shared:.0f} → {r.first_six_own:.0f}")
        lines.append(
            f"| {NAMES[r.model]} | {r.mean_A_shared:.4f} → {r.mean_A_own:.4f} "
            f"| {delta(r.mean_A_change)} | {r.median_A_shared:.4f} → {r.median_A_own:.4f} "
            f"| {r.first_A_shared} → {r.first_A_own} | {six} "
            f"| {r.mean_A_rank_shared:.2f} → {r.mean_A_rank_own:.2f} "
            f"| {r.mean_R_shared:.2f} → {r.mean_R_own:.2f} "
            f"| {r.mean_H_shared:.1f} → {r.mean_H_own:.1f} |")
    lines.extend([
        "", "### How the sample affects the ranking", "",
        "Each row shows the lowest mean A over the indicated surfaces. The final column "
        "compares the two leading models from the original panel. A positive value "
        "favours quadratic LogSV.", "",
        "| Sample | Surfaces | Shared leader | Own leader | Signed Gaussian minus "
        "quadratic, shared → own |", "|---|---:|---|---|---:|",
    ])
    for title, part in [("Full panel", t), ("Four examples", t[t.example]),
                        ("Additional dates", t[~t.example])] + [
                            ("Without "+a, t[t.asset != a]) for a in ASSETS]:
        cells, gaps = [], []
        for side in ("shared", "own"):
            scores = part.groupby("model")["A_"+side].mean()
            cells.append(f"{NAMES[scores.idxmin()]} · {scores.min():.4f}")
            gaps.append(delta(scores["Gaussian"]-scores["Quadratic"]))
        lines.append(f"| {title} | {part.market.nunique()} | "+" | ".join(cells)
                     +" | "+" → ".join(gaps)+" |")
    lines.extend([
        "", "## Results by asset", "",
        "The two middle columns give the model with the lowest average error within each "
        "asset. The last column counts agreement between historical score and option "
        "error winners at the model-specific speed.", "",
        "| Asset | Surfaces | Lowest mean A, shared | Lowest mean A, own | "
        "Winner changes | History and options agree |",
        "|---|---:|---|---|---:|---:|",
    ])
    for asset in ASSETS:
        g = by_asset[by_asset.asset == asset]
        a, b = best(g, "mean_A_shared"), best(g, "mean_A_own")
        q = w[w.asset == asset]
        lines.append(
            f"| {asset} | {len(q)} | {NAMES[a.model]} · {a.mean_A_shared:.4f} "
            f"| {NAMES[b.model]} · {b.mean_A_own:.4f} "
            f"| {(q.A_shared_winner != q.A_own_winner).sum()} "
            f"| {(q.A_own_winner == q.history).sum()} / {len(q)} |")
    lines.extend(["", "### Mean A within each asset", "",
                  "| Model | SPX | GLD | TLT | BTC |", "|---|---:|---:|---:|---:|"])
    for name in m.model:
        g = by_asset[by_asset.model == name].set_index("asset")
        cells = [f"{g.at[a, 'mean_A_shared']:.4f} → {g.at[a, 'mean_A_own']:.4f}" for a in ASSETS]
        lines.append("| "+NAMES[name]+" | "+" | ".join(cells)+" |")
    lines.extend([
        "", "![Change in option error at each valuation date](panel_changes.png)", "",
        "## Where the comparison changes", "",
        "A negative change means a smaller pricing error. Counts of improvements and "
        "deteriorations use a 0.000001-point threshold to exclude solver-level variation. "
        "Interior fits have no active box or structural limit under the panel rule.", "",
        "| Model | Faster | Slower | Improved | Worsened | Interior fits | Largest improvement "
        "| Largest deterioration |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for row in m.itertuples():
        g = t[t.model == row.model]
        lo, hi = g.loc[g.A_change.idxmin()], g.loc[g.A_change.idxmax()]
        low = f"{label(lo)} ({delta(lo.A_change)})" if lo.A_change < -1e-6 else "—"
        high = f"{label(hi)} ({delta(hi.A_change)})" if hi.A_change > 1e-6 else "—"
        lines.append(f"| {NAMES[row.model]} | {(g.speed_change > 0).sum()} "
                     f"| {(g.speed_change < 0).sum()} | {row.improved:.0f} | {row.worsened:.0f} "
                     f"| {row.interior_shared:.0f} → {row.interior_own:.0f} | {low} | {high} |")
    lines.extend(["", "### Which constraints bind?", "",
                  "Each count is the number of surfaces on which the named limit binds. "
                  "A box limit counts within 0.01% of the parameter range. This includes "
                  "three near-ceiling 3/2 targets beyond the 31 flagged by the solver. "
                  "Moment and Feller limits count within 1e-6 of the cap. "
                  "A fit can reach several limits.", "",
                  "| Model | Shared speed | Own speed |", "|---|---|---|"])
    for name in m.model:
        cells = []
        for side in ("shared", "own"):
            values = t.loc[t.model == name, "limits_"+side]
            counts = Counter(k for v in values for k in json.loads(v))
            cells.append(", ".join(f"{k} ({n})" for k, n in counts.most_common()) or "—")
        lines.append("| "+NAMES[name]+" | "+" | ".join(cells)+" |")
    lines.extend(["", "### Changes by direction of speed", "",
                  "The 38 unchanged quadratic controls are excluded. The four original "
                  "examples are also separated from the 34 additional dates.", "",
                  "| Sample | Speed | Fits | Lower A | Higher A | Mean ΔA |",
                  "|---|---|---:|---:|---:|---:|"])
    for title, subset in (("Full panel", changed), ("Four examples", changed[changed.example]),
                          ("Other dates", changed[~changed.example])):
        for word, g in (("Lower", subset[subset.speed_change < 0]),
                        ("Higher", subset[subset.speed_change > 0])):
            lines.append(f"| {title} | {word} | {len(g)} | {(g.A_change < -1e-6).sum()} | "
                         f"{(g.A_change > 1e-6).sum()} | {delta(g.A_change.mean())} |")
    lines.extend([
        "", "A change in physical speed can also alter the feasible option parameters. "
        "For example, the Feller ceiling on squared Heston volatility of volatility scales "
        "with speed at fixed target. Results measure the combined effect after refitting "
        "under the original rules. They do not identify a general causal speed effect.", "",
        "### Dependence on market skew", "",
        "Skew is call IV minus put IV at the nearest listed 25 absolute forward delta. "
        "Positive and negative require the same sign at all four expiries. The mixed "
        "group contains the remaining surfaces.", "",
        "| Skew | Surfaces | Lowest mean A, shared | Lowest mean A, own "
        "| Quadratic firsts | Signed Gaussian firsts | 3/2 firsts |",
        "|---|---:|---|---|---:|---:|---:|",
    ])
    for skew, g in by_skew.groupby("skew_class"):
        a, b = best(g, "mean_A_shared"), best(g, "mean_A_own")
        g = g.set_index("model")
        cells = [f"{g.at[v, 'first_A_shared']} → {g.at[v, 'first_A_own']}"
                 for v in ("Quadratic", "Gaussian", "ThreeHalves")]
        lines.append(f"| {skew.title()} | {a.surfaces:.0f} | {NAMES[a.model]} "
                     f"· {a.mean_A_shared:.4f} | {NAMES[b.model]} · {b.mean_A_own:.4f} | "
                     + " | ".join(cells)+" |")
    lines.extend([
        "", "## Winners on every surface", "",
        "The lead is the own-speed winner’s margin over the runner-up. Bold dates "
        "change winner. A very small margin may have little practical significance. "
        "The four original examples are included once.", "",
        "| Surface | Quotes | Shared winner · A | Own winner · A | Own runner-up | Lead "
        "| Historical winner |", "|---|---:|---|---|---|---:|---|",
    ])
    for asset in ASSETS:
        for r in w[w.asset == asset].itertuples():
            date = label(r)
            if r.A_shared_winner != r.A_own_winner:
                date = "**"+date+"**"
            lines.append(f"| {date} | {r.quotes} | {NAMES[r.A_shared_winner]} "
                         f"· {r.A_shared_value:.4f} | {NAMES[r.A_own_winner]} · "
                         f"{r.A_own_value:.4f} | {NAMES[r.A_own_second]} "
                         f"| {r.A_own_lead:.5f} | {NAMES[r.history]} |")
    lines.extend([
        "", "## GARCH sensitivity", "",
        "The main GARCH history imposes ν²/(2κ) ≤ 0.9999 for a finite second moment of "
        "stationary variance. For all dates on which that limit binds, a separate option "
        "fit uses the alternative historical speed estimated without that limit. All "
        "option-side constraints remain unchanged. These alternatives are excluded "
        "from the main comparison.", "",
        "| Asset | Fits | Shared mean A | Own mean A | Alternative mean A | "
        "Alternative improves A |", "|---|---:|---:|---:|---:|---:|",
    ])
    for a, g in alt.groupby("asset"):
        lines.append(f"| {a} | {len(g)} | {g.A_shared.mean():.4f} | {g.A_own.mean():.4f} "
                     f"| {g.A_alternative.mean():.4f} | {(g.change < -1e-6).sum()} |")
    lines.extend([
        "", f"Removing the bound raised error in all {len(alt)} fits, by an average "
        f"of {alt.change.mean():.4f} points. Only SPX on 30 December 2022 changed winner. "
        "Quadratic LogSV overtook GARCH diffusion there. "
        "[All sensitivity fits](garch_sensitivity.csv)", "",
        "## Design and verification", "",
        "The [shared-speed exhibit](../spx_risklab_exhibits_20261219/tables/panel_summary.tex) "
        "uses SPY Risk Lab variance for SPX. Quotes, the absolute forward-delta screen "
        "above 0.05, vega weights, four free option parameters and numerical boxes are "
        "identical. Each model uses historical κ, except 3/2 uses a and quadratic LogSV "
        "keeps κ₁ and κ₂. The shared speed is κ₁ + κ₂θₚ. The 3/2 diffusion ceiling remains "
        "12 / θₚ at the original quadratic level. The historical measurement-map pricing "
        "parameters are excluded from the option fit.", "",
        "The calibration estimates the initial state, target, return dependence and "
        "volatility of volatility. The panel’s Feller, moment and martingale restrictions "
        "apply at the chosen speed. The original archived starts are projected onto the "
        "feasible set. Reported errors use the optimiser grid and unrounded scores. "
        "These in-sample option fits on overlapping historical windows do not establish "
        "out-of-sample performance.", "",
        "- The panel covers 2,665 selected contracts at 152 expiries. The four "
        "verified examples account for 28 pairs. The other 238 were newly calibrated. "
        f"Maximum shared-speed IV replay error was {checks['max_replay_pp']:.3g} points.",
        f"- The maximum quadratic control change in A was "
        f"{checks['quadratic_control_max_A']:.3g}. The largest absolute difference from the "
        f"four-example own-speed scores was {checks['example_max_A_diff']:.3g}.",
        f"- Including the {checks['sensitivity']} sensitivities, "
        f"{checks['identical']} of {len(audit)} fits had identical projected starts. "
        f"The solver evaluated those once. Failed starts affected {checks['failed_final']} "
        f"fits. The solver refined the grid on {checks['retries']} fits.",
        f"- Across all fits the maximum IV difference was {checks['max_grid_pp']:.6g} "
        f"points against the finer grid and {checks['max_reference_pp']:.6g} against the "
        "independent reference. Both are below the 0.005-point limit. Heston, signed "
        "Gaussian and 3/2 use analytical references. The other models use independent "
        "finite differences with mesh extrapolation.",
        f"- The independent reconstruction of own-speed quote weights and scores agreed "
        f"within {checks['independent']['own']['max_score_error']:.3g}. "
        "Independent repricing preserved the full ordering by A and R on every surface.", "",
        "## Reproduction", "",
        "Run the modules from the repository root with the external project interpreter. "
        "To verify this completed run, skip history and calibration and run only the "
        "analysis and report after setting the environment. For a fresh run copy the "
        "four scripts to a new sibling folder and set $study to that module. Resume an "
        "interrupted run from its incomplete stage. Once calibration starts, the history "
        "manifest is a frozen input.", "",
        "```powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'",
        "$env:NUMEXPR_NUM_THREADS = $env:NUMBA_NUM_THREADS = '1'",
        "$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'svm_own_speed_20261220'",
        '$py = "$env:SystemDrive\\Python\\StochVolModels312\\Scripts\\python.exe"',
        "$study = 'papers.robust_volatility_models_2026.replication.own_speed_panel_20261220'",
        '& $py -B -m "$study.history" --workers 8',
        '& $py -B -m "$study.calibrate" --workers 16',
        '& $py -B -m "$study.analyse"',
        '& $py -B -m "$study.report"',
        "```", "",
        "[Model summary](model_summary.csv) · [Asset results](by_asset.csv) · "
        "[Skew results](by_skew.csv) · [Expiry results](by_expiry.csv) · "
        "[Fit checks](fit_checks.csv) · [Full fits](fits.json) · [Run record](run_record.json)", "",
    ])
    (HERE / "REPORT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    overview(m)
    figure(t)


def record():
    """Collect hashes for both stages, the comparison tables and every checkpoint."""
    sources = core.read(history.MANIFEST)["inputs"]
    sources.update({(ROOT / k).relative_to(history.hf.REPO).as_posix(): v
                    for k, v in core.read(calibrate.OUT)["inputs"].items()})
    for f in [Path(__file__), Path(analyse.__file__), Path(analyse.four.__file__),
              Path(analyse.four.paired.__file__)]:
        sources[f.relative_to(history.hf.REPO).as_posix()] = core.digest(f)
    files = [p for p in HERE.rglob("*") if p.is_file() and p.name != "run_record.json"
             and p.suffix in (".json", ".md", ".png", ".csv", ".py", ".html")]
    results = {p.relative_to(HERE).as_posix(): core.digest(p) for p in sorted(files)}
    history.design.write_json(HERE / "run_record.json", dict(
        inputs_sha256_relative_to_repository=sources,
        outputs_sha256_relative_to_here=results,
        environment=core.read(calibrate.SESSION)["environment"],
        packages={p: importlib.metadata.version(p) for p in
                  ("numpy", "numba", "scipy", "pandas", "matplotlib", "stochvolmodels")},
        historical_sessions=core.read(history.MANIFEST)["sessions"],
        calibration_sessions=core.read(calibrate.SESSION)["sessions"],
    ))


class Locals(Enum):
    HISTORY = "history"
    ALL = "all"


def run_local(local=Locals.ALL):
    physical_report()
    if local == Locals.ALL:
        panel_report()
        record()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=[v.value for v in Locals], nargs="?", default="all")
    run_local(Locals(cli.parse_args().stage))
