"""Exhibits of the FMF draft of "What Is a Robust Stochastic Volatility Model?" on the calibration grid.

Copy of ``fmf_exhibits_20261217/make_exhibits.py`` for the decision of 19 December: the reported
implied volatilities and scores are those of the calibration grid on which the optimiser ran.
``fits.json`` and ``heston_feller_cost.csv`` come from this folder (written by ``reprice.py``,
W1). Quotes, the screen, the GLD dependence scan and the historical panel come from
``calibration_panel_20261217`` and ``cross_asset_physical_pricing_20261124`` as before. Writes
the LaTeX fragments and macros that the manuscript inlines to ``tables/``, the macro values to
``exhibit_values.json`` and the smile figure to ``figures/``.

Scores are taken as stored in ``fits.json``: A is the vega-weighted implied-volatility RMSE in
volatility points, R is the relative RMSE in percent, both on the calibration grid. Parameters
and limit labels are those of the records. The stationary probability of a negative state of
signed Gaussian volatility is Phi(-theta * sqrt(2 * kappa) / nu).

The solver-accuracy table reports two gaps per specification: Finer grid, the calibration grid
against the finer check grid (``grid_gap_pp``), and Reference, the calibration grid against the
independent reference (``reference_gap_pp``). The coarser check grid and the macro
``searchGapMax`` are no longer reported. ``Locals.OLD_INPUTS`` (check K4) runs this module on the
17 December inputs and compares the result byte for byte with ``fmf_exhibits_20261217``.

Entry point: ``run_local``. Nothing is refitted or repriced here. Fits, pricing and quote
selection do not belong in this module.
"""
# packages
import filecmp
import json
import tempfile
from enum import Enum
from math import erf, log, sqrt
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = ROOT / "calibration_panel_20261217"
FITS = HERE  # fits.json and heston_feller_cost.csv on the calibration grid
OLD = ROOT / "fmf_exhibits_20261217"
HISTORY = ROOT / "cross_asset_physical_pricing_20261124" / "quarterly_panel" / "date_results.csv"
OUT = HERE / "tables"

MODELS: List[str] = ["Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves"]
NAMES: Dict[str, str] = {"Heston": "Heston", "Gaussian": "Signed Gaussian", "ExpOU": "Exponential OU",
                         "Linear": "Linear LogSV", "Quadratic": "Quadratic LogSV",
                         "GARCH": "GARCH diffusion", "ThreeHalves": "3/2"}
POSITIVE_STATE: List[str] = [m for m in MODELS if m != "Gaussian"]
EXAMPLES: Dict[str, Tuple[str, str]] = {"SPXW": ("SPXW", "15 Jul 2026"),
                                        "GLD 2024-03-28": ("GLD", "28 Mar 2024"),
                                        "TLT+": ("TLT", "2 Aug 2024"),
                                        "BTC Mar": ("BTC", "4 Mar 2024")}
LIMIT_NAMES: Dict[Tuple[str, str], str] = {("feller_usage.upper", "feller"): "Feller",
                                           ("usage.upper", "moment"): "moment",
                                           ("beta.upper", "martingale"): "zero leverage",
                                           ("rho.upper", "martingale"): "zero leverage",
                                           ("target_vol.lower", "box"): "level floor",
                                           ("theta.lower", "box"): "level floor",
                                           ("target_vol.upper", "box"): "coordinate cap",
                                           ("rho.lower", "correlation"): "correlation floor",
                                           ("rho.upper", "box"): "correlation cap",
                                           ("volvol.lower", "box"): "loading floor"}


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def load_fits(fits_dir: Path = FITS) -> pd.DataFrame:
    """One row per fit with scores, parameters, historical inputs and limit labels."""
    with open(fits_dir / "fits.json", encoding="utf-8") as file:
        fits = json.load(file)["fits"]
    rows = []
    for record in fits.values():
        row = dict(market=record["market"], model=record["model"], asset=record["asset"],
                   skew_class=record["skew_class"], A=record["rmse_pp"], R=record["relative_pct"],
                   method=record["method"], grid_gap=record["grid_gap_pp"],
                   reference_gap=record["reference_gap_pp"],
                   rms_vol=record["stationary_rms_vol"],
                   limits=[LIMIT_NAMES[(key, value)] for key, value in (record["active_limits"] or {}).items()])
        row.update({"p_" + key: value for key, value in record["parameters"].items()})
        row.update({"h_" + key: value for key, value in record["physical"].items()})
        rows.append(row)
    return pd.DataFrame(rows)


def number(value: float, digits: int = 3) -> str:
    """Fixed-point text of a value, with a math minus for negative numbers."""
    text = f"{abs(value):.{digits}f}"
    return f"$-{text}$" if value < 0 and float(text) != 0.0 else text


def write(name: str, text: str, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text, encoding="utf-8", newline="\n")


def examples_scores(frame: pd.DataFrame, screen: pd.DataFrame) -> str:
    """Scores and ranks of the seven specifications on the four examples."""
    a = frame.pivot(index="market", columns="model", values="A")[MODELS]
    r = frame.pivot(index="market", columns="model", values="R")[MODELS]
    rank_a, rank_r = a.rank(axis=1, method="min").astype(int), r.rank(axis=1, method="min").astype(int)
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{label}, {date}}}" for label, date in EXAMPLES.values())
    rules = " ".join(f"\\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(EXAMPLES)))
    lines = ["\\begin{tabular}{@{}l" + "rr" * len(EXAMPLES) + "@{}}\\toprule", " & " + head + "\\\\", rules,
             "Specification" + " & $A$ & $R$" * len(EXAMPLES) + "\\\\\\midrule"]
    for model in MODELS:
        cells = []
        for market in EXAMPLES:
            for table, rank, digits in ((a, rank_a, 3), (r, rank_r, 2)):
                text = number(table.loc[market, model], digits)
                text = f"\\textbf{{{text}}}" if rank.loc[market, model] == 1 else text
                cells.append(f"{text} ({rank.loc[market, model]})")
        lines.append(NAMES[model] + " & " + " & ".join(cells) + "\\\\")
    quotes = screen.set_index("market").selected
    lines.append("\\midrule Quotes" + "".join(f" & \\multicolumn{{2}}{{c}}{{{int(quotes[m])}}}" for m in EXAMPLES) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def panel_summary(frame: pd.DataFrame) -> str:
    """Errors, first places and binding limits of each specification over the panel."""
    a = frame.pivot(index="market", columns="model", values="A")[MODELS]
    first_all = a.idxmin(axis=1).value_counts()
    first_six = a[POSITIVE_STATE].idxmin(axis=1).value_counts()
    lines = ["\\begin{tabular}{@{}lrrrrrl@{}}\\toprule",
             " & \\multicolumn{2}{c}{$A$ over the panel} & \\multicolumn{2}{c}{Lowest $A$ among} & Interior & \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Specification & Mean & Median & seven & six & fits & Limits that bind (fits)\\\\\\midrule"]
    for model in MODELS:
        part = frame[frame.model == model]
        counts = pd.Series([name for names in part.limits for name in names]).value_counts()
        binding = ", ".join(f"{name} {count}" for name, count in counts.head(2).items()) if len(counts) else "none"
        six = str(int(first_six.get(model, 0))) if model in POSITIVE_STATE else "---"
        lines.append(" & ".join([NAMES[model], number(a[model].mean()), number(a[model].median()),
                                 str(int(first_all.get(model, 0))), six,
                                 str(int((part.limits.str.len() == 0).sum())), binding]) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def examples_parameters(frame: pd.DataFrame) -> str:
    """Fitted and historical parameters of quadratic LogSV on the four examples."""
    part = frame[frame.model == "Quadratic"].set_index("market")
    lines = ["\\begin{tabular}{@{}lrrrrrrrrrr@{}}\\toprule",
             "Example & $\\sigma_0$ & $\\theta_P$ & $\\theta$ & $\\kappa_1$ & $\\kappa_2$ & $\\beta_P$ & $\\beta$ & "
             "$\\varepsilon_P$ & $\\varepsilon$ & RMS\\\\\\midrule"]
    for market, (label, date) in EXAMPLES.items():
        row = part.loc[market]
        cells = [number(row.p_sigma0), number(row.h_theta), number(row.p_theta), number(row.p_kappa1, 2),
                 number(row.p_kappa2, 2), number(row.h_beta), number(row.p_beta), number(row.h_epsilon),
                 number(row.p_volvol), number(row.rms_vol)]
        lines.append(f"{label}, {date} & " + " & ".join(cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def feller_cost(frame: pd.DataFrame, fits_dir: Path = FITS) -> Tuple[str, pd.DataFrame]:
    """Heston error with and without the Feller condition on the surfaces with a reference."""
    cost = pd.read_csv(fits_dir / "heston_feller_cost.csv")
    quadratic = frame[frame.model == "Quadratic"].set_index("market").A
    cost["quadratic"] = cost.market.map(quadratic)
    labels = {"SPXW": "SPXW", "GLD": "GLD Jul", "TLT": "TLT Jul", "TLT+": "TLT Aug", "BTC Nov": "BTC Nov",
              "BTC Mar": "BTC Mar", "GLD 2024-03-28": "GLD Mar"}
    lines = ["\\begin{tabular}{@{}l" + "r" * len(cost) + "@{}}\\toprule",
             " & " + " & ".join(labels[m] for m in cost.market) + "\\\\\\midrule",
             "Heston without Feller & " + " & ".join(number(v) for v in cost.without_feller_pp) + "\\\\",
             "Heston with Feller & " + " & ".join(number(v) for v in cost.with_feller_pp) + "\\\\",
             "Increase & " + " & ".join(number(v) for v in cost.difference_pp) + "\\\\",
             "\\midrule Quadratic LogSV & " + " & ".join(number(v) for v in cost.quadratic) + "\\\\",
             "\\bottomrule\\end{tabular}"]
    return "\n".join(lines) + "\n", cost


def solver_accuracy(frame: pd.DataFrame) -> str:
    """Largest implied-volatility gaps of the calibration grid against the finer check grid and references."""
    reference = {"Analytical": "closed-form transform", "PDE": "finite differences"}
    lines = ["\\begin{tabular}{@{}llrrr@{}}\\toprule",
             "Specification & Independent reference & Fits & Finer grid & Reference\\\\\\midrule"]
    for model in MODELS:
        part = frame[frame.model == model]
        gaps = [1e4 * part.grid_gap.max(), 1e4 * part.reference_gap.max()]
        cells = [number(gap, 2) if gap >= 0.005 else "$<0.01$" for gap in gaps]
        lines.append(" & ".join([NAMES[model], reference[part.method.iloc[0]], str(len(part))] + cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def macros(frame: pd.DataFrame, screen: pd.DataFrame, cost: pd.DataFrame, panel: Path = PANEL,
           history: Path = HISTORY, fits_dir: Path = FITS) -> Dict[str, str]:
    """Numbers quoted in the text, as LaTeX macros."""
    a = frame.pivot(index="market", columns="model", values="A")[MODELS]
    r = frame.pivot(index="market", columns="model", values="R")[MODELS]
    meta = frame.drop_duplicates("market").set_index("market")[["asset", "skew_class"]]
    values: Dict[str, str] = {}
    values["panelSurfaces"] = str(len(a))
    values["panelQuotesRaw"] = f"{int(screen.raw.sum()):,}"
    values["panelQuotesKept"] = f"{int(screen.selected.sum()):,}"
    values["panelFits"] = str(len(frame))
    with open(fits_dir / "fits.json", encoding="utf-8") as file:
        reused = sum(bool(fit.get("reused")) for fit in json.load(file)["fits"].values())
    values["panelFitsReused"] = str(reused)  # calibrations taken over from calibration_delta_20261217
    values["panelFitsNew"] = str(len(frame) - reused)
    first, first_r = a.idxmin(axis=1), r.idxmin(axis=1)
    six, six_r = a[POSITIVE_STATE].idxmin(axis=1), r[POSITIVE_STATE].idxmin(axis=1)
    values["logsvFirstAll"] = str(int((first == "Quadratic").sum()))
    values["logsvFirstAllRel"] = str(int((first_r == "Quadratic").sum()))
    values["gaussFirstAll"] = str(int((first == "Gaussian").sum()))
    values["gaussFirstAllRel"] = str(int((first_r == "Gaussian").sum()))
    values["logsvFirstSix"] = str(int((six == "Quadratic").sum()))
    values["logsvFirstSixRel"] = str(int((six_r == "Quadratic").sum()))
    values["expouFirstSix"] = str(int((six == "ExpOU").sum()))
    values["logsvBelowHeston"] = str(int((a.Quadratic < a.Heston).sum()))
    values["logsvBelowGauss"] = str(int((a.Quadratic < a.Gaussian).sum()))
    for model, key in (("Quadratic", "logsv"), ("Gaussian", "gauss"), ("ExpOU", "expou"), ("Heston", "heston")):
        values[key + "MeanA"] = number(a[model].mean())
    interior = frame[frame.limits.str.len() == 0].groupby("model").size()
    values["logsvInterior"] = str(int(interior.get("Quadratic", 0)))
    count = lambda model, name: int(sum(name in names for names in frame[frame.model == model].limits))
    values["hestonFellerBinds"] = str(count("Heston", "Feller"))
    values["linearMomentBinds"] = str(count("Linear", "moment"))
    values["garchMomentBinds"] = str(count("GARCH", "moment"))
    values["threeHalvesCapBinds"] = str(count("ThreeHalves", "coordinate cap"))
    values["gaussFloorBinds"] = str(count("Gaussian", "level floor"))
    gauss = frame[frame.model == "Gaussian"].set_index("market")
    negative = pd.Series({m: normal_cdf(-row.p_theta * sqrt(2.0 * row.p_kappa) / row.p_volvol) for m, row in gauss.iterrows()})
    wins = negative[first == "Gaussian"]
    values["gaussNegMin"] = str(int(round(100 * wins.min())))
    values["gaussNegMax"] = str(int(round(100 * wins.max())))
    values["gaussNegMedian"] = str(int(round(100 * wins.median())))
    values["gaussFirstAtFloor"] = str(int(sum("level floor" in gauss.loc[m, "limits"] for m in wins.index)))
    values["gaussNegExampleMin"] = str(int(round(100 * negative[list(EXAMPLES)].min())))
    values["gaussNegExampleMax"] = str(int(round(100 * negative[list(EXAMPLES)].max())))
    positive = meta.index[meta.skew_class == "positive"]
    values["posSkewSurfaces"] = str(len(positive))
    for model, key in (("ExpOU", "posSkewExpou"), ("Linear", "posSkewLinear"), ("GARCH", "posSkewGarch")):
        values[key] = number(a.loc[positive, model].mean(), 2)
    values["posSkewBest"] = number(a.loc[positive, ["Heston", "Gaussian", "Quadratic", "ThreeHalves"]].min(axis=1).mean(), 2)
    values["posSkewLogsvFirstSix"] = str(int((six[positive] == "Quadratic").sum()))
    values["fellerRefSurfaces"] = str(len(cost))
    values["fellerCostMin"] = number(cost.difference_pp.min(), 2)
    values["fellerCostMax"] = number(cost.difference_pp.max(), 2)
    values["logsvBelowHestonFree"] = str(int((cost.quadratic < cost.without_feller_pp).sum()))
    gap = a.Quadratic - a.drop(columns="Quadratic").min(axis=1)
    btc = meta.asset == "BTC"
    values["btcLossCount"] = str(int((gap[btc] > 0.1).sum()))
    values["btcLossMin"] = number(gap[btc][gap[btc] > 0.1].min(), 2)
    values["btcLossMax"] = number(gap[btc].max(), 2)
    values["otherSurfaces"] = str(int((~btc).sum()))
    values["otherLossMax"] = number(gap[~btc].max(), 2)
    values["btcPositiveSurfaces"] = str(int((btc & (meta.skew_class == "positive")).sum()))
    quad = frame[frame.model == "Quadratic"].set_index("market")
    ratio = np.sqrt(quad.p_beta ** 2 + quad.p_volvol ** 2) / np.sqrt(quad.h_beta ** 2 + quad.h_epsilon ** 2)
    values["loadingRatioMedian"] = number(ratio.median(), 1)
    values["loadingRatioMin"] = number(ratio.min(), 1)
    values["loadingRatioMax"] = number(ratio.max(), 1)
    values["betaSignAgree"] = str(int((np.sign(quad.p_beta) == np.sign(quad.h_beta)).sum()))
    values["logsvMarginMin"] = number((quad.p_kappa2 - quad.p_beta).min(), 2)
    values["gridGapMax"] = number(1e4 * frame.grid_gap.max(), 1)
    values["referenceGapMax"] = number(1e4 * frame.reference_gap.max(), 1)
    for market, key in (("SPXW", "quotesSPXW"), ("GLD 2024-03-28", "quotesGLD"), ("TLT+", "quotesTLT"), ("BTC Mar", "quotesBTC")):
        values[key] = str(int(screen.set_index("market").selected[market]))
    values["tltLevelRms"] = number(100 * quad.loc["TLT+", "rms_vol"], 1)
    values["tltLevelHistorical"] = number(100 * quad.loc["TLT+", "h_theta"], 1)
    examples = list(EXAMPLES)
    values["gldGapGauss"] = number(a.loc["GLD 2024-03-28", "Quadratic"] - a.loc["GLD 2024-03-28", "Gaussian"], 2)
    values["btcGapGauss"] = number(a.loc["BTC Mar", "Quadratic"] - a.loc["BTC Mar", "Gaussian"], 2)
    values["btcGapHeston"] = number(a.loc["BTC Mar", "Quadratic"] - a.loc["BTC Mar", "Heston"], 2)
    zero_leverage = a.loc[examples[1:], ["ExpOU", "Linear", "GARCH"]]
    values["zeroLeverageExampleMin"] = number(zero_leverage.min().min(), 1)
    values["zeroLeverageExampleMax"] = number(zero_leverage.max().max(), 1)
    btc_positive = meta.index[btc & (meta.skew_class == "positive")]
    values["btcPositiveHestonBelow"] = str(int((a.loc[btc_positive, "Heston"] < a.loc[btc_positive, "Quadratic"]).sum()))
    values["gldExampleBetaP"] = number(quad.loc["GLD 2024-03-28", "h_beta"])
    values["gldExampleBeta"] = number(quad.loc["GLD 2024-03-28", "p_beta"], 2)
    values["loadingRatioExampleMin"] = number(ratio[examples].min(), 1)
    values["loadingRatioExampleMax"] = number(ratio[examples].max(), 1)
    gld = pd.read_csv(panel / "gld_dependence.csv")
    classes = gld["class"].value_counts()
    values["gldMonths"] = str(int(len(gld) - classes.get("unavailable", 0)))
    values["gldPositive"] = str(int(classes["positive"]))
    values["gldNegative"] = str(int(classes["negative"]))
    by_year = gld[gld["class"] == "positive"].groupby(gld.date.str[:4]).size()
    for year, key in (("2019", "gldPositiveNineteen"), ("2023", "gldPositiveTwentyThree"),
                      ("2024", "gldPositiveTwentyFour"), ("2025", "gldPositiveTwentyFive")):
        values[key] = str(int(by_year.get(year, 0)))
    example = gld[gld.date == "2024-03-28"].iloc[0]
    values["gldExampleSlope"] = number(example.beta, 2)
    values["gldExampleSlopeLow"] = number(example.low, 2)
    old = pd.read_csv(history)
    speed = old.kappa1_unrestricted + old.kappa2_unrestricted * old.theta_unrestricted
    values["unrestrictedFits"] = str(len(old))
    values["unrestrictedSpeedBound"] = str(int((old.kappa1_unrestricted >= 29.9).sum()))  # within 0.1 of the bound of 30
    values["unrestrictedShortHalfLife"] = str(int((365.0 * log(2.0) / speed < 15.0).sum()))
    return values


SMILE_MODELS: Dict[str, Tuple[str, str, float, str]] = {"Quadratic": ("#1F4E9A", "-", 1.6, "Quadratic LogSV"),
                                                         "Heston": ("#6B6B6B", "--", 1.1, "Heston with Feller"),
                                                         "Gaussian": ("#B35806", ":", 1.5, "Signed Gaussian")}


def selected_quotes(panel: Path = PANEL) -> pd.DataFrame:
    """Quotes after the five-delta screen, in the order of the stored model implied volatilities."""
    quotes = pd.read_csv(panel / "quotes.csv")
    quotes["mid"] = 0.5 * (quotes.bid_iv + quotes.ask_iv)
    quotes["k"] = quotes.strike / quotes.forward_price
    total = quotes.mid * np.sqrt(quotes.ttm)
    cdf = ((-np.log(quotes.k) + 0.5 * total ** 2) / total).map(normal_cdf)
    quotes["delta"] = np.where(quotes.optiontype == "C", cdf, cdf - 1.0)
    return quotes[quotes.delta.abs() > 0.05].sort_values(["market", "ttm"], kind="stable")


def smile_figure(markets: Tuple[str, str] = ("SPXW", "BTC Mar"), panel: Path = PANEL,
                 out: Path = HERE / "figures", fits_dir: Path = FITS) -> plt.Figure:
    # Shows: Fitted smiles of two examples: implied volatility (%) against strike over forward, four expiries per row,
    #        quoted bid to ask as grey bars, lines for quadratic LogSV, Heston with Feller and signed Gaussian.
    # Methods:
    # 1. Quotes of SPXW (15 Jul 2026) and BTC (4 Mar 2024) after the five-delta screen of the panel scan.
    # 2. Model implied volatilities are the stored calibration-grid values of the calibrated fits in fits.json
    #    (reprice.py, W1), with no repricing here.
    # 3. Each calibration has four free parameters under the conditions of the scorecard.
    # 4. Bars span the quoted bid and ask implied volatilities of each retained contract.
    """Fitted smiles of two example surfaces against the quoted bid and ask implied volatilities."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    with open(fits_dir / "fits.json", encoding="utf-8") as file:
        fits = json.load(file)["fits"]
    quotes = selected_quotes(panel=panel)
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(6.3, 4.3), sharey="row")
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.17, wspace=0.10, hspace=0.62)
    for row, market in enumerate(markets):
        part = quotes[quotes.market == market]
        ivs = {model: np.asarray(fits[f"{market}/{model}"]["iv"], dtype=float) for model in SMILE_MODELS}
        if any(len(values) != len(part) for values in ivs.values()):
            raise ValueError(f"stored implied volatilities do not match the screened quotes of {market!r}")
        for column, ttm in enumerate(sorted(part.ttm.unique())):
            ax, mask = axes[row, column], (part.ttm == ttm).values
            order = np.argsort(part.k.values[mask])
            k = part.k.values[mask][order]
            ax.vlines(k, 100 * part.bid_iv.values[mask][order], 100 * part.ask_iv.values[mask][order],
                      color="#B0B0B0", linewidth=2.2, label="Quotes, bid to ask")
            for model, (color, style, width, name) in SMILE_MODELS.items():
                ax.plot(k, 100 * ivs[model][mask][order], color=color, linestyle=style, linewidth=width, label=name)
            ax.set_title(f"{int(round(365 * ttm))} days")
            ax.margins(0.05)
        label, date = EXAMPLES[market]
        axes[row, 0].set_ylabel("Implied volatility (%)")
        fig.text(axes[row, 0].get_position().x0, axes[row, 0].get_position().y1 + 0.058, f"{label}, {date}",
                 ha="left", va="bottom", fontsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, columnspacing=1.6, handlelength=2.4)
    fig.supxlabel("Strike / forward", fontsize=9, y=0.075)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "example_smiles.png")
    return fig


def old_inputs_check(out: Path = HERE) -> Dict[str, object]:
    """K4. Run this module on the 17 December inputs and compare with fmf_exhibits_20261217 byte for byte.

    The expected differences are the headers of the solver-accuracy table and the dropped macro
    ``searchGapMax``. Every other byte of the tables and the macros must agree. The figure is
    compared as well and reported with the Matplotlib version recorded in each PNG.
    """
    import difflib
    from PIL import Image

    def software(path: Path) -> str:
        with Image.open(path / "figures" / "example_smiles.png") as image:
            return str(image.info.get("Software"))

    allowed = ("Check grids", "Finer grid", "searchGapMax")
    files = [Path("tables") / p.name for p in sorted((OLD / "tables").glob("*.tex"))]
    files += [Path("exhibit_values.json"), Path("figures") / "example_smiles.png"]
    result: Dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmp:
        new = Path(tmp)
        run_local(Locals.TABLES, fits_dir=PANEL, out=new)
        run_local(Locals.FIGURE, fits_dir=PANEL, out=new)
        for name in files:
            a, b = OLD / name, new / name
            entry: Dict[str, object] = {"identical": filecmp.cmp(a, b, shallow=False)}
            if not entry["identical"] and name.suffix != ".png":
                lines = difflib.unified_diff(a.read_text(encoding="utf-8").splitlines(),
                                             b.read_text(encoding="utf-8").splitlines(), lineterm="", n=0)
                entry["diff"] = [line for line in lines if line[:1] in "+-" and line[:3] not in ("+++", "---")]
            result[name.as_posix()] = entry
        versions = [software(path) for path in (OLD, new)]
    # K4 covers the tables and macros. The figure is compared too and reported separately, because a PNG
    # also records the Matplotlib version and the tight bounding box that version computes.
    expected = all(entry["identical"] or ("diff" in entry and all(any(word in line for word in allowed)
                                                                  for line in entry["diff"]))
                   for name, entry in result.items() if not name.endswith(".png"))
    check = {"K4": bool(expected), "inputs": "calibration_panel_20261217/fits.json, heston_feller_cost.csv",
             "reference": "fmf_exhibits_20261217", "files": result,
             "figure_software": dict(zip(("fmf_exhibits_20261217", "this run"), versions))}
    (out / "k4.json").write_text(json.dumps(check, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(check, indent=1))
    return check


class Locals(Enum):
    TABLES = 1
    FIGURE = 2
    OLD_INPUTS = 3


def run_local(local: Locals = Locals.TABLES, fits_dir: Path = FITS, out: Path = HERE) -> Dict[str, object]:
    if local == Locals.TABLES:
        frame = load_fits(fits_dir=fits_dir)
        screen = pd.read_csv(PANEL / "screen.csv")
        tables = out / "tables"
        write("examples_scores.tex", examples_scores(frame=frame, screen=screen), out=tables)
        write("panel_summary.tex", panel_summary(frame=frame), out=tables)
        write("examples_parameters.tex", examples_parameters(frame=frame), out=tables)
        table, cost = feller_cost(frame=frame, fits_dir=fits_dir)
        write("feller_cost.tex", table, out=tables)
        write("solver_accuracy.tex", solver_accuracy(frame=frame), out=tables)
        values = macros(frame=frame, screen=screen, cost=cost, fits_dir=fits_dir)
        write("panel_macros.tex", "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()),
              out=tables)
        (out / "exhibit_values.json").write_text(json.dumps(values, indent=1) + "\n", encoding="utf-8")
        return values
    if local == Locals.FIGURE:
        plt.close(smile_figure(fits_dir=fits_dir, out=out / "figures"))
        return {}
    if local == Locals.OLD_INPUTS:
        return old_inputs_check()
    raise ValueError(local)


if __name__ == "__main__":
    run_local(local=Locals.TABLES)
    run_local(local=Locals.FIGURE)
    run_local(local=Locals.OLD_INPUTS)
