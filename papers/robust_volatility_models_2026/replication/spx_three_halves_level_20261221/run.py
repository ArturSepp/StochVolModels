"""Build the SPX 3/2 level sensitivity report and verify its frozen inputs."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from enum import Enum
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from . import compare
from .fit import HERE, NAME, REPO, check, core, hf, read, write, cal
from .compare import CAPS, csv

MANIFEST = HERE / "run_record.json"
PLOT = HERE / "level_sensitivity.png"
REPORT = HERE / "REPORT.md"


def chart(profile, direct, hist, opt):
    navy, teal, orange, gray = "#183958", "#00867F", "#BD522D", "#536779"
    fig, axes = plt.subplots(
        1, 3, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.05, 1, 1.1]}
    )
    fig.subplots_adjust(left=0.052, right=0.975, top=0.72, bottom=0.215, wspace=0.42)
    fig.text(
        0.025, 0.92, "SPX   /   3/2 variance model", fontsize=16, fontweight="bold", color=navy
    )
    fig.text(
        0.025,
        0.845,
        "Nine expanding histories, 21 initial updates and the same option bounds on every rerun",
        color=gray,
        fontsize=11,
    )
    for ax, title in zip(
        axes, ["Historical fit by level", "Source of the gain", "Option RMSE change"], strict=True
    ):
        ax.set_title(title, loc="left", fontweight="bold", color=navy, fontsize=12, pad=11)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#C7D0D9")
        ax.tick_params(length=0, colors=gray, labelsize=9, pad=4)
        ax.set_axisbelow(True)
    ax = axes[0]
    grid = [0.75, 1.0, 1.5, 2.5, 5.0]
    mat = (
        profile.pivot(index="market", columns="level", values="gain")[grid]
        .join(direct.set_index("market").gain)
        .to_numpy()
    )
    ax.grid(axis="y", color="#E1E8ED")
    ax.plot(mat.T, color="#B5C7D1", lw=0.9)
    ax.plot(mat.mean(axis=0), "-o", color=teal, lw=2.4, ms=5)
    ax.set_xticks(range(6), ["0.75", "1", "1.5", "2.5", "5", "∞"])
    ax.set_xlabel("Physical level L", color=gray, fontsize=9)
    ax.set_ylabel("Log-score gain", color=gray, fontsize=9)
    ax.text(
        0.04,
        0.91,
        "Mean of nine",
        color=teal,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
    )
    ax = axes[1]
    vals = (
        hist[hist.cap == 2.5][["return", "rv_given_return", "vix_given_both", "log_gain"]]
        .mean()
        .to_numpy()
    )
    ax.bar(range(4), vals, color=[orange, orange, teal, navy], width=0.68)
    ax.axhline(0, color=gray, lw=0.8)
    ax.set_xticks(range(4), ["Return", "RV", "VIX", "Net"])
    ax.set_yticks([])
    ax.set_ylim(-6.5, 13)
    for i, v in enumerate(vals):
        ax.text(
            i,
            v + (0.45 if v > 0 else -0.45),
            f"{v:+.2f}",
            ha="center",
            va="bottom" if v > 0 else "top",
            fontsize=10,
            color=navy,
        )
    ax.set_xlabel("Mean log-score change at L = 2.50", color=gray, fontsize=9)
    ax = axes[2]
    ax.spines["bottom"].set_visible(False)
    ax.axvline(0, color="#B4C1C9", lw=0.9)
    ax.grid(axis="x", color="#E1E8ED")
    for cap, color, mark in [(2.5, teal, "o"), (5.0, orange, "|")]:
        frame = opt[opt.cap == cap].sort_values("date")
        ax.plot(
            frame.delta_rmse_pp,
            np.arange(9),
            ls="none",
            marker=mark,
            mew=1.6,
            ms=9 if cap == 5 else 5,
            mfc="white",
            color=color,
            label=f"L = {cap:.2f}",
        )
    ax.set_yticks(range(9), pd.to_datetime(frame.date).dt.strftime("%b %Y"))
    ax.set_ylim(9.7, -0.65)
    ax.legend(
        loc="lower center", frameon=False, ncol=2, fontsize=8, borderpad=0.1, handletextpad=0.15
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax.set_xlabel("Volatility points · right means worse", color=gray, fontsize=9)
    fig.text(
        0.025,
        0.035,
        "All changes use L = 0.75 as the baseline. The limit at infinity uses c = 0 for diagnosis only. The historical windows overlap.",
        fontsize=9,
        color=gray,
    )
    fig.savefig(PLOT, dpi=160, facecolor="white")
    plt.close(fig)


def md_table(headers, rows):
    return "\n".join(
        "| " + " | ".join(str(x) for x in row) + " |"
        for row in [headers, ["---"] + ["---:"] * (len(headers) - 1), *rows]
    )


def create():
    hist, direct, legacy = compare.validate_history()
    opt = csv("options.csv")
    summ = csv("model_summary.csv")
    rank = csv("rankings.csv")
    profile = csv("profile.csv")
    changes = opt[opt.cap > 0.75]
    sim = csv("spxw_innovations.csv")
    stress = sim.previous_vix >= 30
    q = summ[(summ.scope == "SPX") & (summ.model == NAME)].set_index("cap")
    allq = summ[(summ.scope == "All") & (summ.model == NAME)].set_index("cap")
    means = hist.groupby("cap").mean(numeric_only=True)
    w = hist[(hist.market == "SPXW") & (hist.cap == 2.5)].iloc[0]
    before = legacy[(legacy.market == "SPXW") & (legacy.cap == 2.5)].iloc[0]
    base = means.loc[0.75]
    new = means.loc[2.5]
    top = means.loc[5.0]
    chart(profile, direct, hist, opt)
    winners = rank[rank.rank_rmse_pp == 1].pivot(index="market", columns="cap", values="model")
    nc = int((winners.nunique(axis=1) > 1).sum())
    rank_changes = opt.pivot(index="market", columns="cap", values="rank_rmse_pp")
    number_changed = int((rank_changes.nunique(axis=1) > 1).sum())
    limits = opt.groupby("cap")[["level_cap", "rho_floor"]].sum()
    check(
        nc == number_changed == 0
        and (limits.rho_floor == 6).all()
        and limits.level_cap.tolist() == [6, 7, 7],
        "Rank or limit counts",
    )
    check(
        changes.loc[changes.delta_rmse_pp < 0, "date"].tolist() == ["2022-09-30"] * 2,
        "Improvement dates",
    )
    check(((opt.option_L > 5 - 0.00003) == (opt.date != "2022-09-30")).all(), "Pricing levels")
    check((q.model_rank == 6).all() and (allq.model_rank == 3).all(), "Panel results")
    groups = []
    for k in CAPS:
        b = means.loc[k]
        groups.append(
            [
                f"{k:.2f}",
                f"{b.a:.4f}",
                f"{b.c:.4f}",
                f"{b.nu:.4f}",
                f"{b.rho:.4f}",
                f"{100 * b.rms:.3f}%",
                f"{b.alpha:.5f}",
                f"{b.log_gain:+.3f}",
            ]
        )
    groups.append(
        [
            "Limit",
            f"{direct.a.mean():.4f}",
            "0",
            f"{direct.nu.mean():.4f}",
            f"{direct.rho.mean():.4f}",
            f"{100 * direct.rms.mean():.3f}%",
            "2.00000",
            f"{direct.gain.mean():+.3f}",
        ]
    )
    lines = [
        "# Why the historical SPX 3/2 level reaches its upper bound",
        "21 December 2026 · SPX sensitivity for *What Is a Robust Stochastic Volatility Model?*",
        f"All nine estimates reach both higher limits. At a common initial volatility scale the fitted quadratic drift coefficient goes to zero, including when all dates enter the score. VIX forecasts in high-volatility periods drive this result. Raising the historical ceiling from 0.75 to 2.50 changes mean option RMSE from {q.loc[0.75].rmse_pp:.4f} to {q.loc[2.5].rmse_pp:.4f} points. At 5.00 it is {q.loc[5.0].rmse_pp:.4f}.",
        "![Level, likelihood and option sensitivity](level_sensitivity.png)",
        "## What the ceiling controls",
        r"""For the physical variance process $dV=(aV-cV^2)dt+\nu V^{3/2}dZ$, the search coordinate $L=\sqrt{a/c}$ is the volatility where the variance drift vanishes. The log-variance drift and the stationary root mean square volatility are

$$
\mu_{\log V}(V)=a-(c+\nu^2/2)V,\qquad \sqrt{E[V]}=\sqrt{\frac{a}{c+\nu^2/2}}.
$$

The stationary variance law is inverse gamma with shape $\alpha=2+2c/\nu^2$ and scale $2a/\nu^2$. Thus $L\leq B$ imposes $c\geq a/B^2$. Allowing a higher level reduces the restoring drift at high variance. The large $\nu^2/2$ term limits the change in stationary RMS volatility. The second moment of variance is much more sensitive, since $\operatorname{Var}(V)/E[V]^2=1/(\alpha-2)$.""",
        md_table(
            [
                "Level ceiling",
                "Speed a",
                "Physical c",
                "ν",
                "ρ",
                "RMS vol.",
                "Shape α",
                "Score gain",
            ],
            groups,
        ),
        f"Entries are means of nine estimates, each using the full history available before the option date. The windows overlap. Each gain is a difference in total log scores after the first 21 updates, averaged over the nine windows. The speed changes by {100 * (new.a / base.a - 1):.2f}% at 2.50. Going from 2.50 to 5.00 adds only {top.log_gain - new.log_gain:.3f} score units and changes the mean RMS by {100 * (top.rms - new.rms):.3f} percentage points.",
        "## Why the boundary appears",
        f"**Direct fit.** I optimised in c with the other seven coordinates free, the same 21 updates, and a common initial level equal to the pre-date median VIX in decimal units. Both starts gave c = 0 on all nine samples. Raising c alone from zero to 0.01 gave right-hand slopes between {direct.dc.min():.3f} and {direct.dc.max():.3f} log-score units per unit of c. The fitted coefficient for the historical VIX map also stays at its own lower bound of 0.000001. The [profile](profile.csv) reoptimises the remaining parameters at each fixed L. Moving from 5.00 to the c = 0 limit adds just {direct.gain_over_5.min():.3f} to {direct.gain_over_5.max():.3f} units. This endpoint has infinite stationary second moment of variance and is excluded from the option exercise.",
        f"**Initialisation.** The previous estimator used mean 2 log L for the initial log variance and scored the first day. Its fitted levels lay between {legacy.legacy_level.min():.3f} and {legacy.legacy_level.max():.3f}. For July 2026 the 2.50 fit loses {abs(before.first21):.2f} units over the initial 21 sessions against that earlier fit, and gains {before.after21:.2f} on the remaining sessions. Holding the starting scale at median VIX removes that penalty. Scoring all days then gives c = 0 on all nine samples from both starts. With the warm-up, changing just the starting scale changes the total scored likelihood by at most {hist.fixed_initial_score_change.abs().max():.2g}.",
        "## Where the gain comes from",
        "Daily scores split into the log predictive density of returns, the log density of realised variance conditional on the return, and the log density of VIX after both updates. The split follows the order of the filter. It is an accounting of the joint score at the two fitted parameter vectors.",
        md_table(
            ["Comparison", "Returns", "Realised variance", "VIX", "Net"],
            [
                [
                    label,
                    *[
                        f"{v[f]:+.3f}"
                        for f in ["return", "rv_given_return", "vix_given_both", "log_gain"]
                    ],
                ]
                for label, v in [
                    ("2.50 vs 0.75, mean", new),
                    ("5.00 vs 0.75, mean", top),
                    ("2.50 vs 0.75, July 2026", w),
                ]
            ],
        ),
        f"The signs hold in every window. Lowering c alone to a/2.50² at the original speed produces {new.isolated_c_gain:.3f} of the {new.log_gain:.3f} average gain. With a smaller c, the filter allows high volatility to persist. The VIX improvement outweighs losses on returns and realised variance.",
        f"For July 2026 the {stress.sum():,} sessions after VIX closed at 30 or higher contribute {w.high_vix_gain:+.3f} to the net change, and the other {(~stress).sum():,} contribute {w.other_gain:+.3f}. On those high-VIX sessions the exponential of predicted log VIX rises by {sim.loc[stress, 'change_pred'].mean():.3f} index points on average. Mean log VIX forecast error falls from {sim.loc[stress, 'base_innovation'].mean():.4f} to {sim.loc[stress, 'test_innovation'].mean():.4f}. The split at 30 is descriptive. These sessions also account for the entire net gain in each of the eight earlier windows.",
        "## Option recalibration",
        f"Only the re-estimated a enters the option fit. The pricing level, initial volatility, correlation and loading are refitted. The option level keeps its own upper bound of 5.00. All three comparisons use the same {int(opt[opt.cap == 0.75].quotes.sum())} contracts, absolute delta above 0.05, four equally weighted expiries per date, and Black vega weights within expiry. The other six specifications and the 29 non-SPX surfaces retain their production scores.",
        md_table(
            [
                "Historical cap",
                "SPX RMSE",
                "Relative RMSE",
                "Coverage",
                "Mean rank",
                "SPX wins",
                "All 38 RMSE",
                "All 38 wins",
            ],
            [
                [
                    f"{k:.2f}",
                    f"{r.rmse_pp:.5f}",
                    f"{r.relative_pct:.3f}%",
                    f"{r.coverage_pct:.3f}%",
                    f"{r.mean_rank:.2f}",
                    int(r.wins),
                    f"{allq.loc[k].rmse_pp:.5f}",
                    int(allq.loc[k].wins),
                ]
                for k, r in q.iterrows()
            ],
        ),
        "Only 30 September 2022 improves at either higher ceiling. The 3/2 model retains its RMSE rank on all nine dates and there is no change in the winning specification. The model ranks sixth by mean SPX error and third across all 38 surfaces in each run.",
        f"The pricing-level ceiling of 5.00 is economically active on eight dates under every historical ceiling. On these dates the fitted pricing level is within 0.00003 of 5.00. The solver’s stricter binding tolerance flags {int(limits.loc[0.75, 'level_cap'])} dates at 0.75 and {int(limits.loc[2.5, 'level_cap'])} at each higher ceiling. The correlation floor binds on six dates in every run. September 2022 is the sole exception to the near-ceiling pattern.",
        md_table(
            [
                "Surface date",
                "Gain at 2.50",
                "Gain at 5.00",
                "RMSE 0.75",
                "RMSE 2.50",
                "RMSE 5.00",
                "Rank at each cap",
            ],
            [
                [
                    date,
                    *[
                        f"{v:.3f}"
                        for v in hist.loc[(hist.date == date) & (hist.cap > 0.75), "log_gain"]
                    ],
                    *[f"{v:.5f}" for v in g.rmse_pp],
                    " / ".join(str(int(v)) for v in g.rank_rmse_pp),
                ]
                for date, g in opt.sort_values(["date", "cap"]).groupby("date")
            ],
        ),
        "## Implications for the paper",
        "Retain the common 0.75 historical bound for the published comparison and disclose the nine SPX boundary estimates and the sensitivity. A larger ceiling alone cannot identify the level. For future estimation, fit c directly and state a positive margin on the inverse-gamma shape above two if stable second moments matter. Report a, c and stationary RMS volatility separately. Keep the option constraint distinct from the historical one.",
        "## Reproducibility and checks",
        f"The [historical comparison](history_comparison.csv), [direct c fits](direct_c.csv), [initialisation test](initialisation.csv), [VIX innovations](spxw_innovations.csv), [option fits and parameters](options.csv), [panel summary](model_summary.csv) and [individual ranks](rankings.csv) contain the underlying calculations. Old and new filter paths agree with the separate score implementation to {hist.replay_max_error.max():.2g} at identical parameters. The largest change in total log score from doubling the map resolution is {hist.fine_score_change.abs().max():.4f}.",
        f"All 18 new fits passed the shape checks. Both starting rules converged. Maximum IV discrepancies against the finer grid and analytical reference are {changes.grid_gap_pp.max():.7f} and {changes.reference_gap_pp.max():.7f} volatility points, below the 0.005 tolerance. All metrics were reconstructed from contract data. The [run record](run_record.json) links the input and output hashes. The production fits and manuscript remain unchanged.",
        r"""From the repository root, with the archived Bloomberg, SPY Risk Lab, design and option files in place, run the following in PowerShell. The fit commands reuse validated checkpoints in this folder.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONIOENCODING = 'utf-8'
$py = 'C:\Python\StochVolModels312\Scripts\python.exe'
$m = 'papers.robust_volatility_models_2026.replication.spx_three_halves_level_20261221'
& $py -B -m "$m.fit" --cap 2.5
& $py -B -m "$m.fit" --cap 5
& $py -B -m "$m.profile"
& $py -B -m "$m.prior"
& $py -B -m "$m.run" report
& $py -B -m "$m.run" verify
~~~""",
    ]
    REPORT.write_text("\n\n".join(lines) + "\n", encoding="utf-8")


class Locals(Enum):
    REPORT = "report"
    VERIFY = "verify"


def verify():
    record = read(MANIFEST)
    check(record.pop("payload_sha256") == hf.payload_hash(record), "Payload")
    for name, sha in (record["inputs"] | record["outputs"]).items():
        check(core.digest(REPO / name) == sha, name)
    compare.verification()
    print("Verified", len(record["inputs"]), "inputs and", len(record["outputs"]), "outputs")


def run_local(local=Locals.REPORT):
    if local == Locals.REPORT:
        compare.run_local()
        create()
        record = read(HERE / "comparison_record.json")
        extra = [
            p
            for p in HERE.rglob("*")
            if p.is_file() and p != MANIFEST and p.suffix in {".json", ".md", ".csv", ".png"}
        ]
        output = hf.digests(extra)
        record.update(
            created=datetime.now(timezone.utc).isoformat(),
            environment=cal.study.environment(),
            inputs={k: v for k, v in record["inputs"].items() if k not in output}
            | hf.digests(HERE.glob("*.py")),
            outputs=output,
        )
        record["payload_sha256"] = hf.payload_hash(record)
        write(MANIFEST, record)
    verify()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=[m.value for m in Locals])
    run_local(Locals(cli.parse_args().command))
