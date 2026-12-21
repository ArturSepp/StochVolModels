"""Attribute the two matched Classic USD Moderate expected return gains to the Q3 CMA inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from render_classic_frontier_exhibits import ARCHIVE, CONTROL, MAIN, ROOT, SLEEVES
from render_classic_matf_exposures import BUDGETS, CMA_BOOK, FACTOR_NAMES


REGIONAL = ["equity_regional_addon", "rates_regional_addon"]
OTHER = ["alpha", "cma_add_on", "mm_rf_diff", "rate_differential", "other_sp_alpha"]
SUMMARY = {"rf_rate": "USD cash base", "factor_sum": "Eleven factor premia",
           "regional_sum": "Regional adjustments", "brc_alpha": "BRC statistical alpha",
           "other_sum": "Other CMA items", "total": "Expected return"}


def asset_return_components(archive, workbook):
    estimates = archive.parent / "matf_rates_vol_nonpositive/annual_estimates.csv"
    manifest = json.loads((archive / "run.json").read_text())
    for path in (workbook, estimates):
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["input_sha256"][path.name]:
            raise ValueError(f"Input differs from the archived frontier run: {path.name}")
    assets = pd.read_csv(archive / "asset_inputs.csv", index_col="asset")
    book = pd.read_excel(workbook, sheet_name=["factor_attribution", "factor_cmas"], index_col=0)
    premia = book["factor_cmas"]["base"]
    factors = premia.index
    assert factors.is_unique and set(factors) == set(FACTOR_NAMES)

    ordinary = assets.index.difference(list(SLEEVES), sort=False)
    cma = book["factor_attribution"].loc[ordinary]
    # The frontier uses the conventional holdings' unshifted base CMAs.
    np.testing.assert_allclose(cma.total_cma, assets.loc[ordinary, "mu0"], rtol=0, atol=1e-12)
    conventional = cma[[*factors, "rf_rate", *REGIONAL, *OTHER[:-1]]].copy()
    conventional[["brc_alpha", "other_sp_alpha"]] = 0.0
    np.testing.assert_allclose(conventional.sum(axis=1), cma.total_cma, rtol=0, atol=1e-12)

    fit = pd.read_csv(estimates).query("holding_year == 2026 and beta_span == 120").set_index("series")
    fit = fit.loc[list(SLEEVES)]
    assert fit.index.is_unique and fit.fit_date.eq(manifest["sp_fit"]).all()
    sp = pd.DataFrame(0., index=fit.index, columns=conventional.columns)
    sp.loc[:, factors] = fit[factors].mul(premia, axis="columns")
    sp["rf_rate"] = manifest["usd_cash"]
    brc = "medium_70"
    sp.at[brc, "brc_alpha"] = fit.at[brc, "stat_alpha_120"]
    other_sp = fit.index.drop(brc)
    sp.loc[other_sp, "other_sp_alpha"] = fit.loc[other_sp, "stat_alpha_120"]
    np.testing.assert_allclose(sp.brc_alpha + sp.other_sp_alpha, assets.loc[sp.index, "sp_alpha"], atol=1e-12)

    components = pd.concat([conventional, sp]).loc[assets.index]
    assert np.isfinite(components.to_numpy()).all()
    np.testing.assert_allclose(components.sum(axis=1), assets.mu0 + assets.sp_alpha, atol=1e-12, rtol=0)
    return components, factors


def attribute_portfolios(archive, components, factors):
    keys = pd.MultiIndex.from_product([BUDGETS, [CONTROL, MAIN]], names=["point", "case"])
    def selected(filename):
        frame = pd.read_csv(archive / filename).query("risk_model == 'orthogonal'").set_index(["point", "case"])
        assert frame.index.is_unique
        return frame.loc[keys]

    weights = selected("matched_weights.csv")[components.index]
    results = selected("matched_results.csv")
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-8, rtol=0)
    by_source = 10000 * weights @ components
    summary = pd.DataFrame({
        "rf_rate": by_source.rf_rate, "factor_sum": by_source[factors].sum(axis=1),
        "regional_sum": by_source[REGIONAL].sum(axis=1), "brc_alpha": by_source.brc_alpha,
        "other_sum": by_source[OTHER].sum(axis=1),
    })
    summary["total"] = summary.sum(axis=1)
    np.testing.assert_allclose(summary.total, 10000 * results.expected_return, rtol=0, atol=1e-6)
    change = summary.total.xs(MAIN, level="case") - summary.total.xs(CONTROL, level="case")
    np.testing.assert_allclose(change, results.xs(MAIN, level="case").gain_bp, rtol=0, atol=1e-6)
    return pd.concat({"summary": summary, "factor_detail": by_source[factors],
                      "regional_detail": by_source[REGIONAL], "other_detail": by_source[OTHER]}, axis=1)


def signed_bp(x):
    return "0.00" if abs(x) < .005 else f"{x:+.2f}".replace("-", "−")


def render(data, figures, data_dir=None):
    data_dir = figures if data_dir is None else data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    before, after = (data.xs(case, level="case") for case in (CONTROL, MAIN))
    change = after - before
    exported = pd.concat([before.T, after.T, change.T], keys=["without_sps_bp", "with_sps_bp", "change_bp"],
                         names=["value", "view", "component"]).stack().unstack("value")
    exported.index = exported.index.set_names(["view", "component", "budget"])
    exported[["without_sps_bp", "with_sps_bp", "change_bp"]].to_csv(
        data_dir / "classic_matf_return_contributions.csv", float_format="%.9f")

    # Show a zero conventional/other-SP item only when it affects a displayed portfolio or gain.
    summary_names = list(SUMMARY)
    if max(data["summary", "other_sum"].abs().max(), change["summary", "other_sum"].abs().max()) < .005:
        summary_names.remove("other_sum")
    sections = [("summary", "Sources of expected annual return", summary_names, SUMMARY),
                ("factor_detail", "Breakdown of the eleven factor premia", list(data["factor_detail"].columns), FACTOR_NAMES)]
    scale = 2 * np.ceil(max(1, change[["summary", "factor_detail"]].abs().to_numpy().max()) / 2)
    ink, muted = "#173b52", "#455b67"
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.70), sharey="row",
                             gridspec_kw={"height_ratios": [len(summary_names), len(FACTOR_NAMES)]})
    fig.subplots_adjust(left=.217, right=.995, top=.835, bottom=.045, wspace=.105, hspace=.78)
    for panels, (section, title, names, labels) in zip(axes, sections):
        fig.text(.01, panels[0].get_position().y1 + .112, title + " (bp per year)",
                 color=ink, fontsize=11.8, weight="bold")
        y = np.arange(len(names))
        for ax, (point, budget) in zip(panels, BUDGETS.items()):
            ax.set_title(budget, loc="left", color=ink, weight="bold", fontsize=10.5, pad=22)
            for x, name in [(.145, "No SPs"), (.412, "With SPs"), (.756, "Change"), (.998, "Δ bp")]:
                ax.text(x, 1.026, name, transform=ax.get_xaxis_transform(), va="bottom", ha="right",
                        fontsize=8.5, weight="bold", color=muted)
            delta = change.loc[point, section].loc[names]
            center, radius = .654, .147
            ticks = [center-radius, center, center+radius]
            for i, name in enumerate(names):
                if section == "summary" and name in ("total", "brc_alpha"):
                    ax.axhspan(i-.46, i+.46, color="#e0eeea", lw=0)
                elif i % 2 == 0:
                    ax.axhspan(i-.46, i+.46, color="#f1f5f5", lw=0)
                strong = section == "summary" and name in ("factor_sum", "brc_alpha", "total")
                levels = (before.loc[point,(section,name)], after.loc[point,(section,name)])
                for x, v in zip((.145,.412),levels):
                    label = f"{0. if abs(v)<.005 else v:.2f}".replace("-", "−")
                    ax.text(x,i,label,ha="right",va="center",fontsize=9.0,color=ink,weight="bold" if strong else "normal")
                ax.text(.998,i,signed_bp(delta[name]),ha="right",va="center",fontsize=9.0,
                        color=ink,weight="bold" if strong else "normal")
            ax.vlines(ticks,-.48,len(names)-.52,colors=["#d9e0e2","#819298","#d9e0e2"],lw=[.6,.85,.6],zorder=1)
            ax.barh(y,delta*radius/scale,left=center,height=.37,color=["#13786d" if v>=0 else "#aa542c" for v in delta],zorder=2)
            ax.set(xlim=(-.035,1.01),ylim=(len(names)-.47,-.55),xticks=ticks,xticklabels=[f"−{scale:.0f}","0",f"+{scale:.0f}"])
            ax.tick_params(length=0,pad=3,labelsize=8.0,colors=muted)
            ax.spines[:].set_visible(False)
        panels[0].set_yticks(y, [labels[name] for name in names], fontsize=8.9, color=ink)
    fig.savefig(figures / "classic_matf_return_contributions.pdf", bbox_inches="tight", pad_inches=.045,
                metadata={"Title": "MATF expected return contributions with and without the BRC"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--cma-workbook", type=Path, default=CMA_BOOK)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    components, factors = asset_return_components(args.archive, args.cma_workbook)
    attribution = attribute_portfolios(args.archive, components, factors)
    render(attribution, args.paper / "figures", args.paper.parent / "replication" / "exhibit_data")
    print(attribution["summary"].round(4).to_string())
