"""Plot Classic USD Moderate MATF exposures and contributions to volatility and tracking error."""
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


CMA_BOOK = ROOT / "replication/rosaa_snapshot/resources/global_saa_universe_data_cmas_usd_2026q3.xlsx"
BUDGETS = {"policy_vol": "8.93% portfolio volatility", "S3_TE": "1.50% tracking error"}
FACTOR_NAMES = {
    "Equity": "Global equity", "Rates": "Government rates", "Credit IG": "Investment-grade credit",
    "Credit HY": "High-yield credit", "Credit EM": "Emerging-market credit", "Carry FX": "FX carry",
    "Inflation": "Inflation", "Commodities": "Commodities", "Private Equity": "Private equity",
    "Rates Vol": "Rates volatility", "Fx": "FX",
}


def portfolio_risk_analysis(archive, workbook):
    """Use the factor betas and orthogonal residual model from the archived frontier run."""
    manifest = json.loads((archive / "run.json").read_text())
    estimates = archive.parent / "matf_rates_vol_nonpositive/annual_estimates.csv"
    for path in (workbook, estimates):
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest["input_sha256"][path.name]:
            raise ValueError(f"Input differs from the archived frontier run: {path}")

    sheets = pd.read_excel(workbook, sheet_name=["x_covar", "y_betas"], index_col=0)
    factor_cov = sheets["x_covar"]
    factors = factor_cov.index
    assert factors.equals(factor_cov.columns) and set(factors) == set(FACTOR_NAMES)
    assets = pd.read_csv(archive / "asset_inputs.csv", index_col="asset")
    fit = pd.read_csv(estimates).query("holding_year == 2026 and beta_span == 120").set_index("series")
    fit = fit.loc[list(SLEEVES)]
    assert fit.index.is_unique and fit.fit_date.eq(manifest["sp_fit"]).all()
    ordinary = assets.index.difference(fit.index)
    betas = pd.concat([sheets["y_betas"].loc[ordinary, factors], fit[factors]]).loc[assets.index]
    residual = assets.residual_variance.to_numpy()
    covariance = pd.read_csv(archive / "covariance_annual.csv", index_col=0).loc[assets.index, assets.index]
    np.testing.assert_allclose(betas @ factor_cov @ betas.T + np.diag(residual), covariance, atol=1e-12)

    keys = pd.MultiIndex.from_product([BUDGETS, [CONTROL, MAIN]], names=["point", "case"])
    def portfolios(filename):
        frame = pd.read_csv(archive / filename).query("risk_model == 'orthogonal'").set_index(["point", "case"])
        assert frame.index.is_unique
        return frame.loc[keys]

    weights = portfolios("matched_weights.csv")[assets.index]
    results = portfolios("matched_results.csv")
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-8)
    exposures = weights @ betas
    contributions = {}
    for positions, risk_metric in [(weights, "volatility"), (weights.sub(assets.benchmark, axis=1), "tracking_error")]:
        loadings = positions @ betas
        component_variance = loadings * (loadings @ factor_cov)
        component_variance["Residual"] = positions.pow(2) @ residual
        sigma = np.sqrt(component_variance.sum(axis=1))
        np.testing.assert_allclose(sigma, results[risk_metric], atol=1e-9, rtol=0)
        assert sigma.gt(0).all()
        rc_bp = 10000 * component_variance.div(sigma, axis=0)
        rc_bp["Total"] = 10000 * sigma
        np.testing.assert_allclose(rc_bp.drop(columns="Total").sum(axis=1), rc_bp["Total"], atol=1e-9, rtol=0)
        contributions[risk_metric] = rc_bp
    for point in BUDGETS:
        change = exposures.loc[(point, MAIN)] - exposures.loc[(point, CONTROL)]
        np.testing.assert_allclose(change, (weights.loc[(point, MAIN)] - weights.loc[(point, CONTROL)]) @ betas,
                                   rtol=0, atol=1e-12)
    return exposures, results[["volatility", "tracking_error"]], pd.concat(contributions, names=["measure"])


def portfolio_exposures(archive, workbook):
    """Return the exposures and risk totals used in the original exposure exhibit."""
    exposures, risk, _ = portfolio_risk_analysis(archive, workbook)
    return exposures, risk


def beta_text(value, signed=False):
    if abs(value) < .0005:
        return "0.000"
    return format(value, "+.3f" if signed else ".3f").replace("-", "−")


def draw(exposures, output):
    colors = {"ink": "#173b52", "muted": "#475d69", "up": "#13786d", "down": "#aa542c"}
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 3.83), sharey=True)
    fig.subplots_adjust(left=.22, right=.992, top=.78, bottom=.16, wspace=.10)
    rows = np.arange(len(exposures.columns))
    differences = exposures.xs(MAIN, level="case") - exposures.xs(CONTROL, level="case")
    max_delta = max(.01, np.ceil(100 * differences.abs().to_numpy().max()) / 100)
    # Retain a common signed scale across both panels. The two left columns give the absolute betas.
    zero, half_width = .68, .163
    for ax, (point, heading) in zip(axes, BUDGETS.items()):
        before = exposures.loc[(point, CONTROL)]
        after = exposures.loc[(point, MAIN)]
        change = differences.loc[point]
        ax.set_title(heading, loc="left", pad=24, fontsize=11.3, color=colors["ink"], fontweight="bold")
        for x, heading_text in [(.125, "No SPs"), (.420, "With SPs"), (.775, "Change"), (.995, "Δβ")]:
            ax.text(x, 1.024, heading_text, transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                    color=colors["ink"], fontsize=9.1, fontweight="bold")
        for y in rows[::2]:
            ax.axhspan(y-.47, y+.47, color="#f0f5f5", lw=0, zorder=0)
        ticks = [zero-half_width, zero, zero+half_width]
        ax.vlines(ticks, -.48, len(rows)-.52, colors=["#d7e0e2", "#819298", "#d7e0e2"],
                  lw=[.6, .9, .6], zorder=1)
        ax.barh(rows, change.to_numpy() * half_width / max_delta, left=zero, height=.38,
                color=[colors["up"] if v > 0 else colors["down"] for v in change], zorder=2)
        for y, factor in enumerate(exposures.columns):
            ax.text(.125, y, beta_text(before[factor]), ha="right", va="center", fontsize=9.3, color=colors["muted"])
            ax.text(.420, y, beta_text(after[factor]), ha="right", va="center", fontsize=9.3, color=colors["ink"])
            ax.text(.995, y, beta_text(change[factor], signed=True), ha="right", va="center",
                    fontsize=9.3, color=colors["ink"])
        ax.set(xlim=(-.06, 1), ylim=(len(rows)-.45, -.55), xticks=ticks,
               xticklabels=[f"−{max_delta:.2f}", "0", f"+{max_delta:.2f}"])
        ax.tick_params(axis="both", length=0, pad=4, labelsize=8.4, colors=colors["muted"])
        ax.spines[:].set_visible(False)
    axes[0].set_yticks(rows, [FACTOR_NAMES[k] for k in exposures.columns], fontsize=9.2, color=colors["ink"])
    fig.savefig(output, bbox_inches="tight", pad_inches=.055,
                metadata={"Title": "MATF exposures with and without the BRC at matched risk"})
    plt.close(fig)


def risk_contribution_chart(components, figures, data_dir=None):
    """Display covariance-aware signed Euler contributions, in annual risk basis points."""
    data_dir = figures if data_dir is None else data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    before = components.xs(CONTROL, level="case")
    after = components.xs(MAIN, level="case")
    change = after - before
    export = pd.concat([before.stack(), after.stack(), change.stack()], axis=1)
    export.index.names = ["measure", "budget", "component"]
    export.columns = ["without_sps_bp", "with_sps_bp", "change_bp"]
    export.to_csv(data_dir / "classic_matf_risk_contributions.csv", float_format="%.8f")

    labels = {**FACTOR_NAMES, "Residual": "Residual risk", "Total": "Total risk"}
    names = list(components.columns)
    rows = np.arange(len(names), dtype=float)
    rows[-2:] += [.23, .50]
    limit = max(10, 10 * np.ceil(change.abs().to_numpy().max() / 10))
    ink, muted, positive, negative = "#173b52", "#455b67", "#13786d", "#aa542c"
    fig, axes = plt.subplots(2, 2, figsize=(7.50, 6.85), sharey=True)
    fig.subplots_adjust(left=.214, right=.993, top=.88, bottom=.036, wspace=.085, hspace=.48)
    headings = {"volatility": "Total portfolio volatility", "tracking_error": "Tracking error to policy"}
    for axis_row, (metric, heading) in zip(axes, headings.items()):
        fig.text(.012, axis_row[0].get_position().y1 + .086, heading + " (bp per year)",
                 color=ink, fontsize=12, weight="bold", va="bottom")
        for ax, (point, budget_heading) in zip(axis_row, BUDGETS.items()):
            key = (metric, point)
            delta = change.loc[key]
            ax.set_title(budget_heading + " budget", fontsize=9.8, color=ink, loc="left", pad=16, weight="bold")
            for x, text in [(.145, "No SPs"), (.422, "With SPs"), (.77, "Change"), (.995, "Δ bp")]:
                ax.text(x, 1.007, text, transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                        fontsize=8.0, color=muted, weight="bold")
            for y in rows[:11:2]:
                ax.axhspan(y-.47, y+.47, color="#f1f5f5", lw=0)
            ax.axhspan(rows[-2]-.49, rows[-2]+.49, color="#e3f0ec", lw=0)
            ax.axhline(rows[-1]-.62, color="#779099", lw=.65)
            center, radius = .665, .153
            ticks = [center-radius, center, center+radius]
            ax.vlines(ticks, -.49, rows[-1]+.46, colors=["#d8e2e2", "#7b8e91", "#d8e2e2"],
                      lw=[.6, .85, .6], zorder=1)
            ax.barh(rows, radius*delta.to_numpy()/limit, left=center, height=.38,
                    color=[positive if x >= 0 else negative for x in delta], zorder=2)
            for y, component in zip(rows, names):
                v0, v1, diff = before.at[key, component], after.at[key, component], delta[component]
                for x, value, show_sign in [(.145,v0,False),(.422,v1,False),(.995,diff,True)]:
                    if abs(value) < .05:
                        text = "0.0"
                    else:
                        text = format(value, "+.1f" if show_sign else ".1f").replace("-", "−")
                    ax.text(x, y, text, ha="right", va="center", fontsize=8.65, color=ink,
                            weight="bold" if component in ("Residual", "Total") else "normal")
            ax.set(xlim=(-.035,1.005), ylim=(rows[-1]+.55,-.55), xticks=ticks,
                   xticklabels=[f"−{limit:.0f}", "0", f"+{limit:.0f}"])
            ax.tick_params(axis="both", length=0, pad=2.5, labelsize=7.7, colors=muted)
            ax.spines[:].set_visible(False)
        axis_row[0].set_yticks(rows, [labels[name] for name in names], fontsize=8.65, color=ink)
        for label in axis_row[0].get_yticklabels()[-2:]:
            label.set_fontweight("bold")
    fig.savefig(figures / "classic_matf_risk_contributions.pdf", bbox_inches="tight", pad_inches=.06,
                metadata={"Title": "MATF and residual contributions to portfolio volatility and tracking error"})
    plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--cma-workbook", type=Path, default=CMA_BOOK)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper")
    args = parser.parse_args()
    exposures, risk, components = portfolio_risk_analysis(args.archive, args.cma_workbook)
    draw(exposures, args.paper / "figures/classic_matf_exposures.pdf")
    risk_contribution_chart(components, args.paper / "figures", args.paper.parent / "replication" / "exhibit_data")
    print(exposures.T.round(4).to_string())
    print((100*risk).round(3).to_string())
