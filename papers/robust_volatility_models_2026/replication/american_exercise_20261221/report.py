"""Verify W1 outputs against the original archives and preserve the pre-decision handoff."""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd

from .inputs import (
    HERE,
    REP,
    OLD,
    FUNDS,
    DESIGN,
    ORIGINAL,
    CASH,
    CURVE,
    CLOSE,
    OPTIONS,
    GMM,
    snapshot,
    require,
)
from .assemble import EXAMPLES, BRIEF, load_market, core, panel
from .convert import choose, select_quotes


def read(name):
    return pd.read_csv(HERE / f"{name}.csv", float_precision="round_trip")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(sk, sl, sp):
    fixed = set(DESIGN) - set(FUNDS)
    new = json.loads((HERE / "design.json").read_text())
    q = pd.read_csv(HERE / "quotes.csv", float_precision="round_trip")
    require(set(new) == set(DESIGN) == set(q.market) and len(fixed) == 19, "Coverage")
    require(len(sk) == len(sl) == 76 and len(sp) == 19, "Output sizes")
    require(
        not sl.fallback.any() and not sl.duplicated(["market", "expiry"]).any(), "Archive coverage"
    )
    require((sl.n_pairs == sl.valid_pairs).all() and (sl.n_pairs > 0).all(), "Pair coverage")
    require((sl.D < 1).all() and (sl.rate_date < sl.date).all(), "Funding")
    require(not q.duplicated(["market", "contract"]).any(), "Duplicate")
    require(all(DESIGN[k] == new[k] for k in fixed), "Control designs")
    pd.testing.assert_frame_equal(
        ORIGINAL[ORIGINAL.market.isin(fixed)].reset_index(drop=True),
        q[q.market.isin(fixed)].reset_index(drop=True),
        check_exact=True,
    )

    def unchanged(path):
        return [
            x
            for x in path.read_bytes().splitlines(keepends=True)
            if x.split(b",")[0].decode() in fixed
        ]

    require(unchanged(HERE / "quotes.csv") == unchanged(OLD / "quotes.csv"), "K5 quote rows")
    for m, rec in FUNDS.items():
        is_example = rec["sample"] != "panel"
        # Confirm the former GLD panel is exactly recoverable with these selection rules.
        if rec["asset"] == "GLD":
            z, _, _ = snapshot("GLD", rec["date"], is_example)
            before = dict(tuple(z.groupby("ttm")))
            ts = choose(z, is_example, lambda t: before[t])
            selected = select_quotes(before, ts, is_example)
            old = ORIGINAL.loc[ORIGINAL.market == m]
            require(list(selected.contract) == list(old.contract), f"Old grid {m}")
            np.testing.assert_allclose(
                selected[["forward_price", "discount", "bid_iv", "ask_iv"]],
                old[["forward_price", "discount", "bid_iv", "ask_iv"]],
                rtol=0,
                atol=1e-12,
            )
        folder, z, info = load_market(m)
        pairs = pd.read_csv(folder / "pairs.csv")
        require(pairs.valid.all() and pairs.price_residual.max() < 1e-7, "Pair price mismatch")
        med = pairs.groupby("expiry").spot.median().loc[info.expiry]
        np.testing.assert_allclose(med, info.S, rtol=0, atol=1e-10)
        np.testing.assert_allclose(z.american_mid - z.premium, z.mid_price, rtol=0, atol=1e-12)
        require((z.bid_price > 0).all() and (z.premium >= 0).all(), "Bad quote")
        surface = core.surface(HERE, m)
        require(
            (surface.selected.delta.abs() > 0.05).all()
            and len(surface.selected) == sum(new[m]["counts"]),
            m,
        )
        np.testing.assert_allclose(
            panel.skews(surface.quotes), new[m]["skew_pp"], atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            surface.selected.groupby("ttm").weight.sum(), 0.25, atol=1e-12, rtol=0
        )
    require(set(sp.loc[~sp.K2, "market"]) == {"TLT 2023-12-29"}, "Reassess K2")
    require(
        set(sk.query("asset=='GLD' and abs(gap_pp)>0.3").date)
        == {"2022-06-30", "2023-03-31", "2024-03-28"},
        "Reassess K3",
    )
    require(EXAMPLES == {"SPXW", "GLD 2024-03-28", "TLT+", "BTC Mar"}, "Examples")
    require(
        all(DESIGN[m]["skew_class"] == new[m]["skew_class"] for m in EXAMPLES), "Example change"
    )
    inputs = [
        BRIEF,
        OLD / "quotes.csv",
        OLD / "design.json",
        CASH,
        CLOSE,
        CURVE,
        OLD / "design.py",
        REP / "direct_c/results/historical.csv",
        REP / "one_factor_sv/study.py",
        REP / "cross_asset_physical_pricing_20261124/oca_inputs.py",
        *[
            GMM / "studies" / (x + ".py")
            for x in ("gld_treasury", "tlt_pilot", "tlt_exercise", "short_expiry_inputs")
        ],
    ]
    manifest = {
        p.relative_to(HERE.parents[2]).as_posix()
        if p.is_relative_to(HERE.parents[2])
        else "resources/options_data/" + p.relative_to(OPTIONS).as_posix(): digest(p)
        for p in inputs
    }
    for source in sl.source.unique():
        manifest["resources/options_data/" + source] = digest(OPTIONS / source)
    record = dict(
        status="Stopped after W1",
        source_sha256=manifest,
        output_sha256={
            p.name: digest(p)
            for p in sorted(HERE.iterdir())
            if p.suffix in (".csv", ".py") or p.name == "design.json"
        },
        runtime=sys.version.split()[0],
    )
    (HERE / "W1_checks.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    return new


def days(z):
    return " / ".join(str(round(t)) for t in z)


def run():
    sk, sl, sp = map(read, ("skews", "slices", "spots"))
    d = verify(sk, sl, sp)
    g = sk[sk.asset == "GLD"]
    f = sp.loc[~sp.K2].iloc[0]
    fine = read("k2_fine_pairs")
    diag = read("k3_diagnostics")
    sens = read("spx_sensitivity")
    common = read("spx_contracts")
    peak = common.loc[common.avg_change_pp.abs().idxmax()]
    largest = sens.loc[sens.difference_pp.abs().idxmax()]
    same = sk.merge(
        sk[["market", "old_expiry", "old_skew_pp"]].rename(
            columns={"old_expiry": "new_expiry", "old_skew_pp": "matched_old"}
        ),
        on=["market", "new_expiry"],
        validate="one_to_one",
    )
    same["change"] = same.matched_old - same.new_skew_pp
    flags = sk.drop_duplicates("market").sort_values(["asset", "date"])
    changed = flags.loc[flags.old_class != flags.new_class]
    L = [
        "# Early exercise in GLD and TLT options · 21 December 2026",
        "",
        "**Stopped after W1 under the brief’s stop rule.** TLT on 29 December 2023 exceeds the 0.2% pairwise spot tolerance. One of the 36 GLD control skews remains unexplained after matching the contracts, midpoint convention and rate source. These are diagnostic inputs pending review.",
        "",
        "## Effects on the skew",
        "",
        "Two of five previously positive GLD surfaces become mixed. The remaining three stay positive, including the 28 March 2024 example. TLT has two mixed-to-negative changes. All four paper examples retain their classes.",
        "",
        "The 25-delta skew is call IV less put IV at the closest listed absolute forward delta on each side. A positive fall means a lower skew after conversion. The first two columns compare the four ordered maturity slots on each date and use the rebuilt expiry for the bucket. The last two columns match the exact expiry and date where possible, even if a slice changes slots. All figures are in volatility points, with counts in parentheses.",
        "",
        "| Days | GLD fall | TLT fall | GLD same expiry | TLT same expiry |",
        "|---|---:|---:|---:|---:|",
    ]

    def metric(v):
        return f"{v.mean():+.3f} ({len(v)})" if len(v) else "—"

    for key in ["≤20", "(20,35]", "(35,70]", ">70"]:
        row = [
            metric(frame.loc[(frame.asset == asset) & (frame.bucket == key), col])
            for frame, col in [(sk, "fall_pp"), (same, "change")]
            for asset in ("GLD", "TLT")
        ]
        L.append("| " + key + " | " + " | ".join(row) + " |")
    L += [
        "",
        "All GLD expiries are unchanged. The old TLT grid contains no expiry beyond 70 days. The long TLT comparison combines the archive switch, exercise adjustment, strike selection and maturity extension. A pure exercise effect cannot be inferred from that difference.",
        "",
        "### Class changes",
        "",
        "Positive requires four strictly positive skews and negative requires four strictly negative skews. Each row below lists the four values in ascending maturity order.",
        "",
        "| Surface | Old class | New class | Old skews | Rebuilt skews |",
        "|---|---|---|---|---|",
    ]

    def skews(z):
        return " / ".join(f"{x:+.3f}" for x in z)

    for r in changed.itertuples():
        L.append(
            f"| {r.market} | {r.old_class} | {r.new_class} | {skews(DESIGN[r.market]['skew_pp'])} | {skews(d[r.market]['skew_pp'])} |"
        )
    L += ["", "| Paper example | Before | After |", "|---|---|---|"]
    for m in ["SPXW", "GLD 2024-03-28", "TLT+", "BTC Mar"]:
        L.append(f"| {m} ({d[m]['date']}) | {DESIGN[m]['skew_class']} | {d[m]['skew_class']} |")
    L += [
        "",
        "### TLT maturities in days",
        "",
        "The 400-day archive used by the monthly scan was available for all ten dates. No fallback or replacement was needed. Days below are rounded from archived times to maturity. [Exact expiries and strikes](skews.csv) are included.",
        "",
        "| Observation | Old | Rebuilt |",
        "|---|---|---|",
    ]
    for date, q in sk.loc[sk.asset == "TLT"].groupby("date"):
        L.append(f"| {date} | {days(q.old_days)} | {days(q.new_days)} |")
    L += [
        "",
        "## Checks",
        "",
        "### K1 · Pass",
        "",
        "Both requested test files passed in the external StochVolModels Python environment, 19 tests in total.",
        "",
        "### K2 · Fail on one date",
        "",
        f"All 19 medians are within 0.3% of the Bloomberg close. The largest absolute deviation is {sp.median_vs_close_pct.abs().max():.4f}%. The [spot checks](spots.csv) measure the full pairwise range as 100 × (maximum / minimum − 1). The only exception is **{f.market}** at **{f.range_pct:.6f}%**. Dividing the range by the median also fails at {f.range_over_median_pct:.6f}%. Its median spot is {f.S_median:.6f} against a close of {f.close:.2f} ({f.median_vs_close_pct:+.4f}%).",
        "",
        "The initial solve uses one common volatility and spot per call–put midpoint pair on the default cash grid. The independent numerical check inverts calls and puts separately using the same model on the fine grid, then solves for equality of their IVs. It covers both dates with a range above 0.19%.",
        "",
        "| Observation | Expiry | Pairs | PV of cash | Median spot | Fine-grid spot |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for date, h in fine.groupby("date"):
        for expiry, q in h.groupby("expiry"):
            x = sl[(sl.date == date) & (sl.expiry == expiry) & (sl.asset == "TLT")].iloc[0]
            L.append(
                f"| {date} | {expiry} | {len(q)} | {x.pv:.5f} | {x.S:.6f} | {q.fine_spot.median():.6f} |"
            )
    L += [""]
    for date, h in fine.groupby("date"):
        u = h.groupby("expiry").fine_spot.median()
        L.append(f"- {date} has a fine-grid spot range of {100 * (u.max() / u.min() - 1):.6f}%.")
    h = fine[fine.date == f.date].groupby("expiry").median(numeric_only=True)
    L += [
        "",
        f"On {f.date}, parity on unadjusted midpoints with the same funding and cash inputs implies a short-to-long spot difference of {h.no_exercise_spot.iloc[-1] - h.no_exercise_spot.iloc[0]:.5f}. Allowing early exercise raises it to {h.fine_spot.iloc[-1] - h.fine_spot.iloc[0]:.5f}. The two longer expiries use proxy distributions based on the last declared amount. The fine-grid result rules out grid resolution as the explanation for this breach. It does not identify the source of the maturity dependence. See [strike-level checks](k2_fine_pairs.csv).",
        "",
        "### K3 · 33 within tolerance, two explained, one unresolved",
        "",
        "The 36 old skews reproduce the printed controls to rounding. The comparison below uses the original GLD contracts, then restores the brief’s price-midpoint convention and same-date SPX funding. The last column independently checks these three expiries with the existing GMM prepaid-spot binomial tree at 600 and 601 steps, including a fresh spot inversion. No uncertainty about strike selection is absorbed into the target.",
        "",
        "| Observation | Expiry | Control | Rebuilt | Original grid | Original grid, mid | SPX, mid, FD | SPX, mid, tree |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in diag.itertuples():
        z = g[(g.date == a.date) & (g.new_expiry == a.expiry)].iloc[0]
        L.append(
            f"| {a.date} | {a.expiry} | {a.target:.2f} | {z.new_skew_pp:.4f} | {z.treasury_old_grid_pp:.4f} | {z.treasury_old_grid_mid_pp:.4f} | {a.spx_fd:.4f} | {a.spx_crr:.4f} |"
        )
    j = diag.loc[diag.required_spot.notna()].iloc[0]
    L += [
        "",
        "- On 30 June 2022 the selected put moves from 162 to 161. The call stays at 177. Reselecting the grid accounts for −0.2845 points of the −0.3082 gap.",
        "- On 31 March 2023 the closest call and put on the original converted grid are 195 and 177. The rebuilt grid selects 200 and 176. This accounts for +0.7850 of the +0.7948 gap.",
        f"- On 28 March 2024 both grids select the 212.5 call and 202.5 put. To recover 2.37 on these strikes at the SPX rate, the FD inversion would need a spot of {j.required_spot:.5f}. All four paired estimates lie between {j.lowest_pair_spot:.5f} and {j.highest_pair_spot:.5f}. The control’s exact intermediate inputs are unavailable. The discrepancy survives both pricing methods. Check the original spot, rate and contract pair for the 26 April expiry before using that control. See [diagnostics](k3_diagnostics.csv) and [contract detail](k3_contract_diagnostic.csv).",
        "",
        "### K4 · SPX-rate sensitivity, no refit",
        "",
        "The alternative curve uses −ln(D)/T from the four same-date SPX slices in the frozen panel, linearly interpolated in maturity with a flat end rate. The spot and exercise premia are recomputed before the selection is repeated.",
        "",
        f"- Across {len(common)} matched contracts, the largest absolute change in the midpoint of bid and ask IVs is **{abs(peak.avg_change_pp):.6f} points** on {peak.market}, `{peak.contract}`. It survives both five-delta screens. The largest change using IV of the price midpoint is {common.mid_iv_change_pp.abs().max():.6f} points.",
        f"- The maximum absolute skew shift is **{abs(largest.difference_pp):.6f} points** on {largest.market}, expiry {largest.expiry}. The call and put strikes move from {largest.treasury_call:g}/{largest.treasury_put:g} to {largest.spx_call:g}/{largest.spx_put:g}, and the skew moves from {largest.treasury_skew_pp:.4f} to {largest.spx_skew_pp:.4f}. Holding the original grid and using price mids, the maximum shift across all 36 slices is {g.rate_effect_pp.abs().max():.6f} points. See [rates and strike pairs](spx_sensitivity.csv) and [matched contracts](spx_contracts.csv).",
        "",
        "### K5 · Pass for W1",
        "",
        "The nine SPX and ten BTC input records have byte-identical quote rows and equal design entries. Their screened contracts, weights and deltas also agree. Existing calibration records were left in place.",
        "",
        "### K6 · Not run",
        "",
        "The stop rule precludes W2 and W3. No revised monthly counts, option calibrations, Monte Carlo comparisons, Tables 5–10, free-speed statistics or replacement macros were generated. The old estimates remain the last completed run.",
        "",
        "## Data and reproduction",
        "",
        f"The [panel](quotes.csv) and [design](design.json) contain 38 surfaces. The 76 [rebuilt slices](slices.csv) use {int(sl.valid_pairs.sum())} paired strikes. Of {int(sl.n_attempted.sum())} attempted quote conversions, {int(sl.dropped_quotes.sum())} failed exercise inversion and {int(sl.failed_black.sum())} had invalid Black inversions. The count excludes contracts eliminated before conversion by side, moneyness, positive-bid and uncrossed-price restrictions. Original GLD grid contracts were retained for controls.",
        "",
        "| Fund | Grid before | Grid after | Above five delta before | Above five delta after |",
        "|---|---:|---:|---:|---:|",
    ]
    for asset, x in sk.groupby("asset"):
        L.append(
            f"| {asset} | {x.old_n.sum()} | {x.new_n.sum()} | {x.old_selected.sum()} | {x.new_selected.sum()} |"
        )
    L += [
        "",
        "GLD retains the original quarterly and July pilot archives. TLT uses the dated OCA cache from the monthly study. The code reads no archived spot. For each expiry it uses positive-bid call–put pairs within 2% of the archived forward, the prior Treasury curve and the GMM distribution schedule for TLT. The forward equals the median spot less the present value of distributions, divided by the Treasury discount. The same fine-grid exercise premium is deducted from bid, mid and ask with a zero floor. [Converted quotes](converted_quotes.csv) record all three Black IVs. The calibration panel uses the original bid/ask IV convention.",
        "",
        "The quarterly selector uses the original 2.25 standard deviation cap. All surfaces retain the three-point spread cap, 0.15 absolute log-moneyness limit, deterministic grid and nearest-forward strike. The shortest expiry for the three single-date ETF examples lies in 7–14 days. The original GLD selector reproduces all nine archived contract lists before conversion.",
        "",
        "The manuscript matched the brief at the start (MD5 `dd2aa74262d71ba628cf92b3d97e6d77`). Its file changed independently during W1. No code here writes to the manuscript. [Checksums](W1_checks.json) identify the frozen inputs and the generated files.",
        "",
        "Run from the repository root with the local data and the GMM research modules present. Existing per-expiry files in `conversion/` are reused. Use an empty output directory for a fresh run if inputs change. The last command checks the recorded W1 exceptions and rebuilds this handoff.",
        "",
        "```powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        r"$env:ANALYTICS_RESOURCES = 'C:\path\to\analytics_resources'",
        "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMBA_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'",
        r"$py = 'C:\Python\StochVolModels312\Scripts\python.exe'",
        "$mod = 'papers.robust_volatility_models_2026.replication.american_exercise_20261221'",
        "& $py -B -m pytest -o addopts='' -q -p no:cacheprovider src/stochvolmodels/tests/test_tlt_pilot.py src/stochvolmodels/tests/test_gld_study.py",
        '& $py -B -m "$mod.convert" --workers 14',
        '& $py -B -m "$mod.refine"',
        '& $py -B -m "$mod.assemble"',
        '& $py -B -m "$mod.diagnose"',
        '& $py -B -m "$mod.report"',
        "```",
        "",
    ]
    (HERE / "W1.md").write_text("\n".join(L), encoding="utf-8", newline="\n")
    print(
        "W1 checked. K2 failure and K3 exception confirmed. See the acceptance decisions in audit.py and the final REPORT.md."
    )


if __name__ == "__main__":
    run()
