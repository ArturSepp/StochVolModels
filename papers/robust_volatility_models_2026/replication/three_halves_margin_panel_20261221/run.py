"""Write the matched 38-surface report and check every dependency and output."""

from __future__ import annotations
import argparse
from enum import Enum
from time import perf_counter


from . import fit
from .fit import HERE, ASSETS, NAME, DELTA, hf, write, utc, check
from .compare import frame, audit, NEW, OLD, PART
from .chart import NAMES, make_chart

REPORT = HERE / "REPORT.md"
MANIFEST = HERE / "run_record.json"
RECORDS = ["fit_record", "price_checks", "comparison_checks", "boundary_checks", "pricing_checks"]


def csv(name):
    return frame(HERE / (name + ".csv"))


def table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    )


def render(records):
    q = csv("options_comparison")
    a = csv("asset_summary")
    h = csv("history_summary")
    m = csv("model_summary")
    panel = csv("panel")
    ranks = csv("pricing_ranks")
    b = csv("boundary")
    check(len(q) == 38 and q.quotes.sum() == 2665 and len(b) == 34 and len(ranks) == 532, "Counts")
    check(
        q.old_below.sum() == 28 and q.bind.sum() == 29 and q.near.sum() == 33, "Moment diagnostics"
    )
    check(
        q.new_martingale_slack.min() >= -1.0e-12 and q.new_alpha.min() >= 2.01 - 1e-12,
        "Admissibility",
    )
    check((q.refit_change < 1.0e-5).all(), "Feasible projection")
    check(
        (ranks["rank"] == ranks.finer_rank).all()
        and (ranks["rank"] == ranks.independent_rank).all(),
        "Price rankings",
    )
    for col in ["historical_rank", "rank_rmse_pp", "rank_six", "rank_relative_pct"]:
        df = panel.pivot(index=["market", "model"], columns="scenario", values=col)
        check(df[OLD].equals(df[NEW]), col)
    for col in ["model_rank", "history_rank"]:
        df = m.pivot(index=["scope", "model"], columns="scenario", values=col)
        check(df[OLD].equals(df[NEW]), col)
    check(sum(q.old_rank_coverage_pct != q.new_rank_coverage_pct) == 2, "Coverage changes")
    check(
        sum(q.old_winning_rank_coverage_pct != q.new_winning_rank_coverage_pct) == 0,
        "Coverage winners",
    )
    check((b.d_rmse_dc > 0).all(), "Direction at equality")
    check(
        len(q[q.new_implied_level > 5]) == 6 and (q[q.new_implied_level > 5].asset == "BTC").all(),
        "Level",
    )
    base = a[a.scope == "All"].iloc[0]
    sel = m[(m.scenario == NEW) & (m.scope == "All")].sort_values("model_rank")
    middle = m[(m.scenario == PART) & (m.scope == "All") & (m.model == NAME)].iloc[0]
    prices = csv("pricing_summary")
    psa = prices[(prices.scenario == NEW) & (prices.model == NAME)].iloc[0]
    tlt = q[q.market == "TLT 2023-06-30"].iloc[0]
    large = q.loc[q.delta_rmse_pp.idxmax()]
    gain = q.loc[q.delta_rmse_pp.idxmin()]
    check(gain.market == "BTC 2024-03-28" and large.market == "SPX 2023-12-29", "Extremes")
    timings = records["fit_record"]["seconds"]
    ratio = 100 * q[q.asset == "SPX"].delta_rmse_pp.sum() / q.delta_rmse_pp.sum()
    med = q.groupby("asset", sort=False)[
        [
            "old_c",
            "new_c",
            "old_nu",
            "new_nu",
            "old_rho",
            "new_rho",
            "old_rms",
            "new_rms",
            "old_cv_variance",
            "new_cv_variance",
        ]
    ].median()
    make_chart()
    sections = [
        "# The 3/2 model with a stationary shape floor of 2.01",
        f"""**The seven models keep the same order on all 38 option surfaces and in all 38 historical fits.** The 3/2 model ranks third by mean IV RMSE in volatility points. Its mean rises from {base.old_rmse_pp:.6f} to {base.new_rmse_pp:.6f} volatility points ({100 * base.delta_rmse_pp / base.old_rmse_pp:+.2f}%). Updating SPX alone had taken it to {middle.rmse_pp:.6f}. Extending the rule to GLD, TLT and BTC adds {base.new_rmse_pp - middle.rmse_pp:.6f} to the 38-surface mean. SPX accounts for {ratio:.1f}% of the net increase.""",
        """**Use the same direct drift specification on all four assets.** The shape floor gives an interpretable restriction on the stationary variance tail. In 29 fits the estimated shape is at the floor to within 0.0000001. In 34 it is within 0.00005. For these fits the restriction largely determines the tail. At exact equality the stationary standard deviation of variance is still ten times its mean. Report the imposed floor and how often it matters.""",
        "![Option errors and model ranks](comparison.png)",
        "## Option comparison",
        "Arrows run from the [21-observation warm-up panel](../warmup_21_20261221/REPORT.md) to direct c. RMSE is in volatility points, relative RMSE is in percent and coverage is the vega-weighted percentage inside the bid–ask spread. The last three counts refer to old shapes below 2.01, new shapes within 0.0000001 of the floor, and new shapes within 0.00002 of it. The last count includes the preceding one.",
        table(
            [
                "Asset",
                "Surfaces",
                "Quotes",
                "RMSE",
                "Change",
                "Relative RMSE (%)",
                "Coverage (%)",
                "Below before",
                "At floor",
                "At or near",
            ],
            [
                [
                    r.scope,
                    r.n,
                    r.quotes,
                    f"{r.old_rmse_pp:.5f} → {r.new_rmse_pp:.5f}",
                    f"{r.delta_rmse_pp:+.5f}",
                    f"{r.old_relative_pct:.4f} → {r.new_relative_pct:.4f}",
                    f"{r.old_coverage_pct:.2f} → {r.new_coverage_pct:.2f}",
                    r.old_below,
                    r.binding,
                    r.near,
                ]
                for r in a.itertuples()
            ],
        ),
        f"""GLD and TLT lose a little accuracy on every surface. BTC gains slightly on average. Six BTC solutions have a derived level above the old ceiling of 5. The largest gain occurs on {gain.market} ({gain.delta_rmse_pp:+.6f} points), where that level reaches {gain.new_implied_level:.2f}. The largest loss occurs on {large.market} ({large.delta_rmse_pp:+.6f} points). The derived level can be very large even when the stationary RMS volatility is moderate.""",
        "## Seven-model comparison",
        "The table is sorted by mean surface RMSE. A win requires the smallest unrounded RMSE on that surface. The column for six models omits signed Gaussian. Historical ranks use the mean conditional log score on the matching pre-date sample, with higher scores preferred.",
        table(
            [
                "Rank",
                "Model",
                "Mean RMSE",
                "Relative (%)",
                "Coverage (%)",
                "Mean date rank",
                "Wins",
                "Wins among six",
                "Mean history rank",
                "History wins",
            ],
            [
                [
                    r.model_rank,
                    NAMES[r.model],
                    f"{r.rmse_pp:.5f}",
                    f"{r.relative_pct:.3f}",
                    f"{r.coverage_pct:.2f}",
                    f"{r.mean_rank:.2f}",
                    r.wins,
                    "–" if r.model == "Gaussian" else int(r.wins_six),
                    f"{r.mean_history_rank:.2f}",
                    r.history_wins,
                ]
                for r in sel.itertuples()
            ],
        ),
        "Quadratic LogSV has the smallest mean error for SPX, GLD and TLT. Signed Gaussian wins BTC and the most individual surfaces. The 3/2 model wins SPX on 30 September 2022, GLD on 28 March 2024 and BTC on 28 March 2024. It leads all ten TLT histories but wins no TLT option surface. It ranks third by mean RMSE, fourth by average within-surface rank and fifth by mean relative RMSE.",
        "All relative RMSE ranks also stay fixed. The 3/2 model’s bid–ask coverage rank changes on two SPX surfaces, from seventh to fifth on 29 December 2023 and from second to fifth on 15 July 2026. The coverage winner stays the same on each surface.",
        table(
            ["Model", *ASSETS],
            [
                [
                    NAMES[r.model],
                    *[
                        f"{x.rmse_pp:.4f} ({x.model_rank})"
                        for x in [
                            m[(m.scope == s) & (m.scenario == NEW) & (m.model == r.model)].iloc[0]
                            for s in ASSETS
                        ]
                    ],
                ]
                for r in sel.itertuples()
            ],
        ),
        "The numbers in parentheses give ranks by mean RMSE within each asset. All four columns retain the original order.",
        "## Historical fits",
        "Each row averages the fitted parameters over expanding histories for that asset. The change in total log score is averaged across histories. These samples overlap. The index coefficient enters the volatility-index measurement equation and is estimated independently of the coefficient in the option fit.",
        table(
            [
                "Asset",
                "Mean a",
                "Mean physical c",
                "Mean index c",
                "Stationary RMS vol (%)",
                "Min physical α",
                "Min index α",
                "Mean Δ log score",
                "Mean rank",
            ],
            [
                [
                    r.asset,
                    *[
                        f"{getattr(r, 'old_' + k):.5g} → {getattr(r, 'new_' + k):.5g}"
                        for k in ("a", "c", "c_Q")
                    ],
                    f"{100 * r.old_rms:.3f} → {100 * r.new_rms:.3f}",
                    f"{r.min_p_alpha:.4f}",
                    f"{r.min_index_alpha:.4f}",
                    f"{r.mean_gain:+.5g}",
                    f"{r.new_rank:.2f}",
                ]
                for r in h[h.asset != "All"].itertuples()
            ],
        ),
        f"""Only SPX hits the floor in both historical equations, on all nine dates. Across the other 29 samples, the largest absolute change in total log score is {h[h.asset.isin(["GLD", "TLT", "BTC"])].max_abs_gain.max():.2g}. The historical 3/2 model wins ten TLT and two BTC comparisons. See the [SPX controls](../spx_three_halves_margin_20261221/REPORT.md) for the effect of applying the margin separately to the physical equation.""",
        "## How the option parameters move",
        "Entries are marginal medians across surfaces. The last column measures stationary dispersion relative to the mean of variance. It shows why small changes in pricing error can accompany large changes in the implied tail.",
        table(
            ["Asset", "Pricing c", "ν", "ρ", "Stationary RMS vol (%)", "CV of variance"],
            [
                [
                    s,
                    *[
                        f"{r['old_' + k] * f:.3f} → {r['new_' + k] * f:.3f}"
                        for k, f in [
                            ("c", 1),
                            ("nu", 1),
                            ("rho", 1),
                            ("rms", 100),
                            ("cv_variance", 1),
                        ]
                    ],
                ]
                for s, r in med.iterrows()
            ],
        ),
        "The median stationary coefficient of variation of variance falls from 31.33 to 10 for GLD and from 28.40 to 10 for TLT. It rises from 6.32 to 10 for BTC because removing the old level ceiling relaxes the constraint for six BTC surfaces. The floor caps the coefficient at 10 by construction.",
        "### Repricing the old option parameters",
        "First replace only the historical speed. Next increase c just enough to meet the new floor if needed, holding the other parameters fixed. Finally refit all four option parameters. The columns give successive changes in mean RMSE in volatility points. This decomposition depends on the order. The refit step includes the effect of removing the former upper level bound.",
        table(
            ["Asset", "Change a", "Apply c floor", "Refit", "Total"],
            [
                [
                    r.scope,
                    *[
                        f"{x:+.7f}"
                        for x in (r.speed_change, r.floor_change, r.refit_change, r.delta_rmse_pp)
                    ],
                ]
                for r in a.itertuples()
            ],
        ),
        "### Examples from the paper",
        table(
            ["Asset", "Date", "Before", "After", "Rank", "Winner"],
            [
                [
                    r.asset,
                    r.date,
                    f"{r.old_rmse_pp:.6f}",
                    f"{r.new_rmse_pp:.6f}",
                    r.new_rank_rmse_pp,
                    NAMES[r.new_winning_rank_rmse_pp],
                ]
                for r in q[q.example].itertuples()
            ],
        ),
        "## Estimation and validation",
        r"""The variance process is $dV=(aV-cV^2)\,dt+\nu V^{3/2}\,dZ$. Its stationary inverse-gamma shape is $\alpha=2+2c/\nu^2$. The constraint $\alpha\geq2.01$ means $c\geq0.005\nu^2$. Under the pricing measure we also impose $c\geq\rho\nu-\nu^2/2$. The optimiser searches over the nonnegative distance to the applicable floor. Saved parameters contain actual $c$. The derived level $L=\sqrt{a/c}$ differs from stationary RMS volatility $\sqrt{a/(c+\nu^2/2)}$. The former upper limits on $L$ have been removed. The option solver retains the remote limit $L\geq0.01$.""",
        """The historical filter uses the sample median of the volatility index for initialisation, 21 updates before scoring, and data ending before each surface. BTC uses 365 days per year and the other assets use 252 sessions. Each option fit fixes only the historical speed a and re-estimates initial volatility, c, correlation and vol-of-vol. The study uses the same two starting rules and the same 2,665 contracts across four maturities per surface. Absolute Black delta must exceed 0.05. Each expiry receives one quarter of a surface’s weight, split in proportion to Black vega. Relative RMSE uses each quote’s IV error divided by its mid IV. All surface means give each surface equal weight.""",
        f"""The nine [SPX fits at 2.01](../spx_three_halves_margin_20261221/REPORT.md) were verified and reused. The 29 new historical fits and 29 option calibrations converged from both starts. The other 228 fits stayed fixed. The 29 new histories and associated checks took {timings["history"]:.1f} seconds and the option stage took {timings["option_stage"]:.1f} seconds with {records["fit_record"]["workers"]} worker processes. Both earlier rankings were reproduced. The new panel passed {records["comparison_checks"]["round_trips"]} coordinate and moment checks.""",
        f"""For the 38 updated fits, the largest contract IV gaps against the finer grid and the analytical 3/2 solution are {q.new_grid_gap_pp.max():.7f} and {q.new_reference_gap_pp.max():.7f} points, both below 0.005. Mean 3/2 RMSE is {psa.rmse_pp:.6f} on the calibration grid, {psa.finer:.6f} on the finer grid and {psa.independent:.6f} from analytical prices. Across both panels all 532 model-date ranks agree with the finer grid and with the independent analytical or PDE repricing.""",
        f"""The largest gap between the two optimisation starts is {q.new_start_gap.max():.7f} points on TLT, 30 June 2023. Its shape is {tlt.new_alpha:.8f}, just outside the 0.00002 band. A separate check covers all {len(b)} solutions within 0.00005. Fixing α exactly at 2.01 and refitting the three other parameters changes RMSE by at most {b.change.abs().max():.7f} points. A subsequent increase in c of 0.01 raises error in all {len(b)} cases. The reported ranking retains the better of the two original starts under the common calibration protocol.""",
        "## Files and reproduction",
        """[Historical estimates and score components](history_comparison.csv) · [Historical rankings](historical_ranks.csv) · [Option estimates and matched changes](options_comparison.csv) · [Expiry errors](expiries.csv) · [All models and dates](panel.csv) · [Model summaries](model_summary.csv) · [Fixed-parameter checks](fixed_prices.csv) · [Exact-floor checks](boundary.csv) · [Independent rankings](pricing_ranks.csv) · [Run record](run_record.json)""",
        """Run from the repository root using the local historical data, quote files, archived warm-up fits and SPX study listed in inputs.json. The fit step resumes completed checkpoints. The last command alone verifies the saved run. The three scenarios in panel.csv correspond to the warm-up baseline, SPX-only update and full direct-c update.""",
        r"""~~~powershell
$py = 'C:\Python\StochVolModels312\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONIOENCODING = 'utf-8'
$m = 'papers.robust_volatility_models_2026.replication.three_halves_margin_panel_20261221'
& $py -B -m "$m.fit" fit
& $py -B -m "$m.fixed_prices"
& $py -B -m "$m.compare"
& $py -B -m "$m.boundary"
& $py -B -m "$m.verify_prices"
& $py -B -m "$m.run" report
& $py -B -m "$m.run" verify
~~~""",
    ]
    REPORT.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


class Locals(Enum):
    REPORT = "report"
    VERIFY = "verify"


def run_local(local=Locals.REPORT):
    start = perf_counter()
    fit.run_local(fit.Locals.VERIFY)
    records = {k: audit.verify_hashes(HERE / (k + ".json")) for k in RECORDS}
    if local == Locals.REPORT:
        render(records)
        inputs = {}
        for v in records.values():
            inputs.update(v["inputs"])
        files = hf.digests(
            p
            for p in HERE.rglob("*")
            if p.is_file() and p != MANIFEST and p.suffix in {".md", ".csv", ".json", ".png"}
        )
        inputs = {k: v for k, v in inputs.items() if k not in files} | hf.digests(HERE.glob("*.py"))
        r = dict(
            created=utc(),
            margin=DELTA,
            environment=records["fit_record"]["environment"],
            inputs=inputs,
            outputs=files,
            seconds={k: v["seconds"] for k, v in records.items() if "seconds" in v}
            | dict(report=perf_counter() - start),
        )
        r["payload_sha256"] = hf.payload_hash(r)
        write(MANIFEST, r)
    r = audit.verify_hashes(MANIFEST)
    check(r.pop("payload_sha256") == hf.payload_hash(r), "Record payload")
    print("Verified", len(r["inputs"]), "inputs and scripts and", len(r["outputs"]), "outputs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=[s.value for s in Locals])
    run_local(Locals(cli.parse_args().command))
