"""Rebuild the fixed-speed pilot tables and smile panels from saved fits only."""
from __future__ import annotations

from enum import Enum
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run_fits import (
    CASES, FIELDS, HERE, Record, Surface, fit_path, flat, load_chain, read, score,
)


def checked_fit(surface: Surface, model: str, checks: Record) -> Record:
    """Refuse stale input files or partial fits and recompute scores from saved IVs."""
    case = surface.case
    fit = read(fit_path(case, model))
    if (fit["snapshot"] != case.label or fit["date"] != case.date
            or fit["model"] != model or fit["input_hashes"] != surface.hashes
            or fit["environment"] != checks["environment"]
            or fit["expiry_ids"] != list(surface.chain.ids)
            or fit["physical"] != surface.hist or len(fit["runs"]) != 2):
        raise ValueError(f"Stale or incomplete {case.label} {model} record")
    if fit.get("status") not in ("completed", "check convergence"):
        raise ValueError(f"Incomplete {case.label} {model} record")
    winner = min((r for r in fit["runs"] if r["valid"]), key=lambda r: r["rmse_pp"])
    if winner["id"] != fit["winning_start"]:
        raise ValueError(f"Inconsistent winner for {case.label} {model}")
    if model == "LogSV":
        refit = fit["refinement"]
        np.testing.assert_equal(refit["start"], winner["x"])
        np.testing.assert_equal(refit["settings"], winner["settings"])
        np.testing.assert_equal(refit["parameters"], fit["parameters"])
        np.testing.assert_allclose(fit["final"]["rmse_pp"], refit["rmse_pp"])
    blocks = ("final", "pde") if model == "LogSV" else ("final",)
    for block in blocks:
        saved = fit[block]
        np.testing.assert_equal([len(iv) for iv in saved["ivols"]], fit["quote_counts"])
        for key, value in score(surface, flat(saved["ivols"])).items():
            if key != "ivols":
                np.testing.assert_allclose(
                    actual=saved[key],
                    desired=value,
                    rtol=0,
                    atol=1e-10,
                )
    return fit


def parameter_row(fit: Record) -> Record:
    """Keep Heston variance coordinates distinct from LogSV volatility levels."""
    p = fit["parameters"]
    hist = fit["physical"]
    return {
        "market": fit["snapshot"],
        "date": fit["date"],
        "model": fit["model"],
        "winning_start": fit["winning_start"],
        "kappa1": p.get("kappa1"),
        "kappa2": p.get("kappa2"),
        "theta_P": hist["theta"],
        "kappa": p.get("kappa"),
        "v0": p.get("v0"),
        "sigma0": p.get("sigma0"),
        "theta": p["theta"],
        "rho": p.get("rho"),
        "beta_P": hist["beta"],
        "beta": p.get("beta"),
        "epsilon_P": hist["epsilon"],
        "volvol": p["volvol"],
        "at_bound": bool(fit["active_bounds"]),
        "active_bounds": "|".join(fit["active_bounds"]),
        "starts_agree": fit["K4"]["passed"],
    }


def start_rows(fit: Record) -> list[Record]:
    """Show both terminal vectors, including unsuccessful or rejected starts."""
    return [{
        "market": fit["snapshot"],
        "model": fit["model"],
        "start": run["id"],
        "winner": run["id"] == fit["winning_start"],
        "success": run["success"],
        "K4": fit["K4"]["passed"],
        "optimizer_rmse_pp": run["rmse_pp"],
        "refined_rmse_pp": (fit["refinement"]["rmse_pp"]
                            if fit["model"] == "LogSV" and run["id"] == fit["winning_start"]
                            else None),
        **run["parameters"],
        "active_bounds": "|".join(run["active_bounds"]),
        "seconds": run["seconds"],
        "nfev": run["nfev"],
        "invalid_calls": run["invalid_calls"],
        "termination": run["message"],
    } for run in fit["runs"]]


def comparisons(
    surface: Surface,
    heston: Record,
    logsv: Record,
) -> tuple[list[Record], list[Record]]:
    """Table 9 and Table 10 in ascending maturity order, including archived fits."""
    case = surface.case
    old_h = read(case.archive / f"{case.ticker.lower()}_pde_checks.json")["Heston"]
    old_l = surface.old_logsv
    rows = [
        ("Heston", heston["final"], heston["runtime_seconds"]),
        ("LogSV expansion", logsv["final"], logsv["runtime_seconds"]),
        ("LogSV PDE reprice", logsv["pde"], None),
        ("Heston archived", old_h, old_h["archived_runtime_seconds"]),
        ("LogSV archived PDE", old_l["final"], old_l["runtime_seconds"]),
    ]
    pooled, maturities = [], []
    for model, block, seconds in rows:
        values = score(surface, flat(block["ivols"]))
        np.testing.assert_allclose(
            actual=values["rmse_pp"],
            desired=block["rmse_pp"],
            rtol=0.,
            atol=1e-10,
        )
        rmse = values["per_slice_rmse_pp"]
        inside = values["per_slice_inside_percent"]
        pooled.append({
            "market": case.label,
            "model": model,
            "iv_rmse_pp": values["rmse_pp"],
            "shortest_iv_rmse_pp": rmse[0],
            "within_bidask_percent": values["within_bidask_percent"],
            "optimizer_seconds": seconds,
        })
        maturities.append({
            "market": case.label,
            "model": model,
            **{f"rmse_{i}_pp": x for i, x in enumerate(rmse, 1)},
            **{f"inside_{i}_pct": x for i, x in enumerate(inside, 1)},
        })
    return pooled, maturities


def quote_results(surface: Surface, heston: Record, logsv: Record) -> pd.DataFrame:
    columns = ["contract", "exchange_time", "mat_id", "expiry", "ttm", "strike",
               "optiontype", "forward_price", "discount", "bid_iv", "ask_iv"]
    q = pd.concat(surface.groups, ignore_index=True)[columns].copy()
    q.insert(0, "market", surface.case.label)
    q.insert(1, "slice", np.repeat(np.arange(1, 5), heston["quote_counts"]))
    q["mid_iv"] = surface.mid
    np.testing.assert_allclose(q.mid_iv, .5 * (q.bid_iv + q.ask_iv))
    q["heston_iv"] = flat(heston["final"]["ivols"])
    q["logsv_expansion_iv"] = flat(logsv["final"]["ivols"])
    q["logsv_pde_iv"] = flat(logsv["pde"]["ivols"])
    q["signed_gap_pp"] = 100 * (q.logsv_expansion_iv - q.logsv_pde_iv)
    q["above_005_pp"] = q.signed_gap_pp.abs() > .05
    if q.above_005_pp.sum() != len(logsv["pde"]["above_005_pp"]):
        raise ValueError(f"{surface.case.label} inconsistent exception count")
    return q


def gap_rows(q: pd.DataFrame, logsv: Record) -> list[Record]:
    """Locate the largest absolute error even for maturities that pass C3."""
    rows = []
    for i, frame in q.groupby("slice"):
        worst = frame.loc[frame.signed_gap_pp.abs().idxmax()]
        maximum = abs(worst.signed_gap_pp)
        np.testing.assert_allclose(maximum, logsv["pde"]["per_slice_max_abs_gap_pp"][i - 1])
        rows.append({
            "market": worst.market,
            "slice": i,
            "expiry": worst.expiry,
            "days": 365 * worst.ttm,
            "quotes": len(frame),
            "above_005_pp": frame.above_005_pp.sum(),
            "max_abs_gap_pp": maximum,
            "signed_gap_pp": worst.signed_gap_pp,
            "strike": worst.strike,
            "optiontype": worst.optiontype,
        })
    return rows


def smiles(q: pd.DataFrame, label: str, date: str, stem: str) -> None:
    """Use the paper's four-panel axes and colours for the two new fits."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(9, 6),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(f"{label}   ·   {pd.Timestamp(date):%d %B %Y}", fontsize=13)
    for ax, (ttm, g) in zip(axes.flat, q.groupby("ttm"), strict=True):
        x = 100 * np.log(g.strike / g.forward_price)
        ax.fill_between(
            x, 100 * g.bid_iv, 100 * g.ask_iv,
            color="#b9c3cb",
            alpha=.55,
            label="Bid–ask",
        )
        ax.plot(
            x, 100 * g.mid_iv, "o",
            color="#253340",
            markersize=2.7,
            label="Market midpoint",
        )
        ax.plot(
            x, 100 * g.heston_iv,
            color="#7b3fa0",
            ls="--",
            lw=1.7,
            label="Heston",
        )
        ax.plot(
            x, 100 * g.logsv_expansion_iv,
            color="#266ba2",
            lw=1.8,
            label="LogSV expansion",
        )
        expiry = pd.Timestamp(g.expiry.iloc[0]).strftime("%d %b")
        ax.set_title(
            f"{expiry} ({365 * ttm:.0f} days)",
            loc="left",
            fontsize=10,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncols=4,
        frameon=False,
        fontsize=9,
    )
    for ax in axes[-1]:
        ax.set_xlabel("Log-moneyness (%)")
    fig.supylabel("Black implied volatility (%)")
    fig.savefig(HERE / f"{stem}_smiles.png", dpi=180)
    plt.close(fig)


class Locals(Enum):
    EXHIBITS = 1


def run_local(local: Locals) -> None:
    if local is not Locals.EXHIBITS:
        raise ValueError(f'Unknown local case: {local}')
    checks = read(HERE / "checks.json")
    pooled, maturities, params, starts, gaps, exceptions = [], [], [], [], [], []
    for case in CASES.values():
        surface = load_chain(case)
        fits = {key: checked_fit(surface, key, checks) for key in FIELDS}
        for fit in (fits["Heston"], fits["LogSV"]):
            params.append(parameter_row(fit))
            starts.extend(start_rows(fit))
        table9, table10 = comparisons(surface, fits["Heston"], fits["LogSV"])
        pooled.extend(table9)
        maturities.extend(table10)
        q = quote_results(surface, fits["Heston"], fits["LogSV"])
        gaps.extend(gap_rows(q, fits["LogSV"]))
        exceptions.append(q.loc[q.above_005_pp, [
            "market", "slice", "expiry", "strike", "optiontype", "contract",
            "logsv_expansion_iv", "logsv_pde_iv", "signed_gap_pp",
        ]])
        q.to_csv(HERE / f"{case.stem}_quote_results.csv", index=False)
        smiles(q, case.label, case.date, case.stem)
        print(f"{case.label}  {len(q)} quotes, {q.above_005_pp.sum()} above 0.05 pp")
    for name, rows in (
        ("comparison_table", pooled),
        ("maturity_comparison", maturities),
        ("fitted_parameters", params),
        ("start_comparison", starts),
        ("pde_comparison", gaps),
    ):
        pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False)
    pd.concat(exceptions).to_csv(HERE / "pde_exceptions.csv", index=False)


if __name__ == '__main__':
    run_local(local=Locals.EXHIBITS)
