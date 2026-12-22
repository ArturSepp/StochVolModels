"""Smile figure with quote midpoints, and the numbers of the text that no generated table states.

The module reads stored results only. No model is fitted and no price is computed.
- FIGURE: quoted implied volatilities of SPXW (15 July 2026) and BTC (4 March 2024) after the five-delta screen, at the
  midpoint of bid and ask, with the stored implied volatilities of four calibrations.
- STATISTICS: the RMSE difference between quadratic LogSV and signed Gaussian volatility, the errors on the surfaces with
  positive skew, the limits of the free-speed fits, the solver gaps of the 3/2 model, the Monte Carlo ranks, the smallest
  historical C_P - beta of quadratic LogSV, the longest expiry by asset, and the month-ends without four eligible skews.
Since 22 December 2026 the module reads ``american_exercise_20261221``, whose GLD and TLT quotes exclude the early-exercise
premium. The SPX and BTC records are those of ``direct_c``, so the figure is unchanged. The earlier numbers are in
statistics_before_american_exercise.json.
Implied volatilities and errors are in volatility points, and expiries are in calendar days.
Changes to calibrations, quotes and historical estimates do not belong here.

Run from the repository root: python -m papers.robust_volatility_models_2026.replication.final_revision_20261221.revision
"""
# packages
import json
from enum import Enum
from math import erf, sqrt
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = ROOT / "american_exercise_20261221"
QUOTES = PANEL / "quotes.csv"
FITS = PANEL / "results" / "fits.json"
HISTORY = PANEL / "results" / "historical.csv"
SPEEDS = PANEL / "results" / "speeds_new.csv"
SIMULATION = PANEL / "results" / "monte_carlo" / "surfaces.csv"
MONTHS = {"SPXW": ROOT / "skew_panel_20261220" / "results", "GLD": PANEL / "monthly", "TLT": PANEL / "monthly",
          "BTC": ROOT / "skew_panel_20261220" / "results"}
SPECIFICATIONS = ["Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves"]

EXAMPLES = {"SPXW": "SPXW, 15 Jul 2026", "BTC Mar": "BTC, 4 Mar 2024"}
# colour, line style, width, label
MODELS: Dict[str, Tuple[str, str, float, str]] = {
    "Quadratic": ("#1F4E9A", "-", 1.5, "Quadratic LogSV"),
    "Heston": ("#6B6B6B", "--", 1.2, "Heston with Feller"),
    "Gaussian": ("#B35806", ":", 1.5, "Signed Gaussian"),
    "ThreeHalves": ("#A12F52", "-.", 1.2, "3/2"),
}


def load_fits() -> Dict[str, dict]:
    """Calibrations of the seven specifications, keyed by market and model."""
    return json.loads(FITS.read_text(encoding="utf-8"))["fits"]


def screened_quotes() -> pd.DataFrame:
    """Quotes above five delta, in the order of the stored model implied volatilities."""
    quotes = pd.read_csv(QUOTES)
    quotes["mid"] = 0.5 * (quotes.bid_iv + quotes.ask_iv)
    quotes["k"] = quotes.strike / quotes.forward_price
    total = quotes.mid * np.sqrt(quotes.ttm)
    d1 = (-np.log(quotes.k) + 0.5 * total ** 2) / total
    cdf = d1.map(lambda x: 0.5 * (1.0 + erf(x / sqrt(2.0))))
    quotes["delta"] = np.where(quotes.optiontype == "C", cdf, cdf - 1.0)
    return quotes[quotes.delta.abs() > 0.05].sort_values(["market", "ttm"], kind="stable")


def smile_figure(out: Path = HERE / "figures") -> plt.Figure:
    """Fitted smiles of the two examples against the quoted midpoints and the bid-ask range."""
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                         "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight"})
    fits, quotes = load_fits(), screened_quotes()
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(6.3, 4.3), sharey="row")
    fig.subplots_adjust(left=0.085, right=0.995, top=0.90, bottom=0.17, wspace=0.10, hspace=0.62)
    for row, (market, title) in enumerate(EXAMPLES.items()):
        part = quotes[quotes.market == market].reset_index(drop=True)
        for model in MODELS:
            part[model] = np.asarray(fits[f"{market}/{model}"]["iv"], dtype=float)  # raises if the lengths differ
        for ax, (ttm, group) in zip(axes[row], part.groupby("ttm")):
            group = group.sort_values("k")
            ax.vlines(group.k, 100 * group.bid_iv, 100 * group.ask_iv, color="#BDBDBD", linewidth=1.8, zorder=1,
                      label="Quotes, bid to ask")
            ax.plot(group.k, 100 * group.mid, linestyle="none", marker="o", markersize=2.6, markerfacecolor="white",
                    markeredgecolor="black", markeredgewidth=0.6, zorder=2, label="Quotes, midpoint")
            for model, (color, style, width, name) in MODELS.items():
                ax.plot(group.k, 100 * group[model], color=color, linestyle=style, linewidth=width, zorder=3, label=name)
            ax.set_title(f"{int(round(365 * ttm))} days")
            ax.margins(0.06)
        axes[row, 0].set_ylabel("Implied volatility (%)")
        box = axes[row, 0].get_position()
        fig.text(box.x0, box.y1 + 0.058, title, ha="left", va="bottom", fontsize=9)
    handles, names = axes[0, 0].get_legend_handles_labels()
    order = [names.index(x) for x in ["Quotes, midpoint", "Quotes, bid to ask", *[m[3] for m in MODELS.values()]]]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="lower center", ncol=3, columnspacing=1.6,
               handlelength=2.8)
    fig.supxlabel("Strike / forward", fontsize=9, y=0.085)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "example_smiles.png")
    return fig


def free_speed_counts(floor_tolerance: float = 1e-4) -> Dict[str, object]:
    """Limits of the quadratic LogSV fits with free speeds.

    The run records a limit at a relative tolerance of its optimiser. The TLT fit of 30 June 2023 has kappa_2 = 0.000109
    against the floor of 0.0001 and is not recorded there. Here a speed is at its floor within floor_tolerance.
    """
    speeds = pd.read_csv(SPEEDS)
    at_floor = speeds.kappa2 - (speeds.beta.clip(lower=0.0) + 1e-4) < floor_tolerance
    speed_limit = speeds.speed_limit | at_floor
    small = (speeds.fixed - speeds.rmse).abs() < 0.05
    factor = np.maximum(np.maximum(speeds.kappa1 / speeds.old_kappa1, speeds.old_kappa1 / speeds.kappa1),
                        np.maximum(speeds.kappa2 / speeds.old_kappa2, speeds.old_kappa2 / speeds.kappa2))
    gain = speeds.fixed - speeds.rmse
    return {"mean_fixed_pp": speeds.fixed.mean(), "mean_free_pp": speeds.rmse.mean(), "gain_pp": gain.mean(),
            "btc_share_pct": 100 * gain[speeds.asset == "BTC"].sum() / gain.sum(), "speed_limit": int(speed_limit.sum()),
            "no_active_limit": int((speeds.active.isna() & ~at_floor).sum()), "kappa2_floor": int(at_floor.sum()),
            "kappa2_at_beta": int((at_floor & (speeds.beta > 0)).sum()), "half_life_below_15": int((speeds.half < 15).sum()),
            "half_life_below_15_fixed": int((speeds.fixed_short).sum()), "change_below_005": int(small.sum()),
            "of_which_speed_moved_by_two": int((small & (factor > 2)).sum()),
            "not_recorded_by_the_run": speeds.market[at_floor & ~speeds.k2_floor].tolist()}


def panel_statistics() -> Dict[str, object]:
    """Errors on the positive-skew surfaces, start agreement, solver gaps of the 3/2 model and Monte Carlo ranks."""
    fits = load_fits()
    rmse = pd.DataFrame({model: {fit["market"]: fit["rmse_pp"] for fit in fits.values() if fit["model"] == model}
                         for model in SPECIFICATIONS})
    six = [model for model in SPECIFICATIONS if model != "Gaussian"]
    positive = [fit["market"] for fit in fits.values() if fit["model"] == "Quadratic" and fit["skew_class"] == "positive"]
    starts = {key: [100 * sqrt(run["loss"]) for run in fit["attempts"][-1]["runs"]] for key, fit in fits.items()}
    gaps = {key: max(values) - min(values) for key, values in starts.items()}
    three = [fit for fit in fits.values() if fit["model"] == "ThreeHalves"]
    floor = [1e4 * fit["reference_gap_pp"] for fit in three if "alpha.lower" in fit["active_limits"]]
    free = [1e4 * fit["reference_gap_pp"] for fit in three if "alpha.lower" not in fit["active_limits"]]
    simulation = pd.read_csv(SIMULATION)
    mc = simulation.pivot(index="market", columns="model", values="mc_fit_pp")[SPECIFICATIONS]
    first = rmse.idxmin(axis=1)
    return {
        "first_of_seven": first.value_counts().to_dict(), "first_of_six": rmse[six].idxmin(axis=1).value_counts().to_dict(),
        "positive_skew": {"surfaces": len(positive), "mean_rmse_pp": rmse.loc[positive].mean().to_dict(),
                          "first_of_seven": first[positive].value_counts().to_dict(),
                          "first_of_six": rmse.loc[positive, six].idxmin(axis=1).value_counts().to_dict()},
        "largest_gap_between_starts_pp": {"value": max(gaps.values()), "fit": max(gaps, key=gaps.get)},
        "three_halves_reference_gap_1e4": {"at_floor": len(floor), "median_at_floor": float(np.median(floor)),
                                           "others": len(free), "largest_of_others": max(free), "largest": max(floor + free)},
        "monte_carlo": {"same_first_of_seven": int((mc.idxmin(axis=1) == first.reindex(mc.index)).sum()),
                        "first_of_six": mc[six].idxmin(axis=1).value_counts().to_dict(),
                        "quadratic_below_heston": int((mc.Quadratic < mc.Heston).sum()),
                        "outside_3se": simulation.groupby("model").outside_3se.sum().to_dict(),
                        "affected_surfaces": int(simulation[simulation.outside_3se > 0].market.nunique()),
                        "affected_contracts": int(simulation[simulation.outside_3se > 0].quotes.sum()),
                        "prices": int(simulation.quotes.sum())},
    }


def statistics(out: Path = HERE / "statistics.json") -> Dict[str, object]:
    """Numbers of the revised text that no earlier record states."""
    fits = load_fits()
    markets = sorted({fit["market"] for fit in fits.values()})
    gap = np.array([fits[f"{m}/Quadratic"]["rmse_pp"] - fits[f"{m}/Gaussian"]["rmse_pp"] for m in markets])
    history = pd.read_csv(HISTORY).query("model == 'Quadratic'")
    margin = (history.C - history.beta).set_axis(history.market)
    quotes = pd.read_csv(QUOTES)
    longest = (365 * quotes.groupby("market").ttm.max()).groupby(lambda market: market[:3]).agg(["min", "max"])
    result: Dict[str, object] = {
        "quadratic_minus_gaussian": {"surfaces": len(gap), "mean_pp": gap.mean(), "quadratic_lower": int((gap < 0).sum()),
                                     "standard_error_pp": gap.std(ddof=1) / sqrt(len(gap))},
        "historical_C_minus_beta": {"minimum": margin.min(), "market": margin.idxmin()},
        "longest_expiry_days": longest.round(2).to_dict("index"),
    }
    months: Dict[str, dict] = {}
    for symbol in ("SPXW", "GLD", "TLT", "BTC"):
        frame = pd.read_csv(MONTHS[symbol] / f"{symbol}_3pp.csv")
        lost = frame["class"] == "unavailable"
        gap_2020 = lost & frame.date.between("2020-08-01", "2021-12-31")
        months[symbol] = {"month_ends": len(frame), "without_four_skews": int(lost.sum()),
                          "of_which_aug2020_dec2021": int(gap_2020.sum()), "last_available": frame.date[~lost].max(),
                          "reasons": frame.reason[lost].value_counts().to_dict()}
    result["month_ends"] = months
    result["free_speeds"] = free_speed_counts()
    result["panel"] = panel_statistics()
    example = fits["TLT+/Quadratic"]
    result["tlt_example"] = {**example["parameters"], "stationary_rms_vol": example["stationary_rms_vol"],
                             "rmse_behind_three_halves_pp": example["rmse_pp"] - fits["TLT+/ThreeHalves"]["rmse_pp"]}
    out.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    return result


class Locals(Enum):
    FIGURE = 1
    STATISTICS = 2


def run_local(local: Locals = Locals.FIGURE) -> None:
    if local == Locals.FIGURE:
        plt.close(smile_figure())
    elif local == Locals.STATISTICS:
        statistics()


if __name__ == "__main__":
    for case in Locals:
        run_local(local=case)
