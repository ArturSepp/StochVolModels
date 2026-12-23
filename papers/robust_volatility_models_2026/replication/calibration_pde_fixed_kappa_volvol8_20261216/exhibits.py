"""Compare fixed-speed PDE calibrations with volvol caps of 3 and 8."""
from __future__ import annotations

from enum import Enum
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..calibration_expansion_20261216 import exhibits as prior
from .run_fits import (
    BOUNDS, FIELDS, HERE, MEDIUM, Record, active_bounds, fit_path, inputs, pilot, previous,
)

# Keys denote the parameter source as well as the valuation method.
STYLES = {
    "heston": ("Heston", "#7b3fa0", "--", "s"),
    "expansion": ("LogSV expansion", "#63798c", ":", "D"),
    "repriced": ("Expansion fit via PDE", "#647382", ":", "D"),
    "cap3": ("LogSV PDE, cap 3", "#be6214", "-.", "^"),
    "cap8": ("LogSV PDE, cap 8", "#126799", "-", "o"),
}


def check(surface: pilot.Surface, fit: Record, exp: Record) -> None:
    """Require exact matches on data, historical speeds, boxes and starts."""
    case = surface.case
    if (fit["snapshot"] != case.label or fit["date"] != case.date
            or fit["input_hashes"] != surface.hashes or fit["physical"] != surface.hist
            or fit["quote_counts"] != exp["quote_counts"] or fit["expiry_ids"] != exp["expiry_ids"]
            or fit["status"] not in ("completed", "check convergence")):
        raise ValueError(f"Input mismatch or incomplete record for {case.label}")
    for name, value in fit["benchmark_hashes"].items():
        if pilot.digest(pilot.fit_path(case, name)) != value:
            raise ValueError(f"{name} record changed since {case.label} calibration")
    if pilot.digest(previous.fit_path(case)) != fit["cap3_sha256"]:
        raise ValueError("Prior PDE calibration changed")
    np.testing.assert_equal(fit["bounds"], [x.tolist() for x in BOUNDS])
    np.testing.assert_equal(fit["parameter_order"], list(FIELDS))
    for run, old in zip(fit["runs"], exp["runs"], strict=True):
        np.testing.assert_equal(run["start"], old["start"])
    for key in ("kappa1", "kappa2"):
        np.testing.assert_equal(fit["parameters"][key], surface.hist[key])
    x = np.array([fit["parameters"][key] for key in FIELDS])
    if np.any(x < BOUNDS[0]) or np.any(x > BOUNDS[1]):
        raise ValueError(f"{case.label} outside bounds")
    np.testing.assert_equal(fit["active_bounds"], active_bounds(x))
    np.testing.assert_equal(fit["refinement"]["x"], x)
    np.testing.assert_equal(fit["medium"]["grid"], asdict(MEDIUM))
    np.testing.assert_equal(fit["final"]["grid"], exp["pde"]["grid"])
    for block in ("medium", "final"):
        saved = fit[block]
        iv = pilot.flat(saved["ivols"])
        np.testing.assert_equal([len(a) for a in saved["ivols"]], fit["quote_counts"])
        np.testing.assert_allclose(
            pilot.invert(surface.chain, [np.array(a) for a in saved["prices"]]), iv,
            rtol=0,
            atol=1e-10,
        )
        recomputed = pilot.score(surface, iv)
        for key, value in recomputed.items():
            if key != "ivols":
                np.testing.assert_allclose(
                    saved[key], value,
                    rtol=0,
                    atol=1e-10,
                )


def comparison_rows(
    surface: pilot.Surface,
    heston: Record,
    exp: Record,
    cap3: Record,
    pde: Record,
) -> tuple[list[Record], list[Record]]:
    blocks = {
        "heston": (heston["final"], heston["runtime_seconds"]),
        "expansion": (exp["final"], exp["runtime_seconds"]),
        "repriced": (exp["pde"], None),
        "cap3": (cap3["final"], cap3["runtime_seconds"]),
        "cap8": (pde["final"], pde["runtime_seconds"]),
    }
    case = surface.case
    pooled, slices = [], []
    for key, (values, seconds) in blocks.items():
        pooled.append({
            "market": case.label,
            "date": case.date,
            "model": STYLES[key][0],
            "quotes": len(surface.mid),
            "iv_rmse_pp": values["rmse_pp"],
            "shortest_iv_rmse_pp": values["per_slice_rmse_pp"][0],
            "inside_count": values["inside_count"],
            "within_bidask_percent": values["within_bidask_percent"],
            "optimizer_seconds": seconds,
        })
    for i, group in enumerate(surface.groups):
        row = {
            "market": case.label,
            "date": case.date,
            "slice": i + 1,
            "expiry": group.expiry.iloc[0],
            "days": pde["days"][i],
            "quotes": len(group),
        }
        for key, (values, _) in blocks.items():
            row[f"{key}_rmse_pp"] = values["per_slice_rmse_pp"][i]
            row[f"{key}_inside_pct"] = values["per_slice_inside_percent"][i]
        for key in ("heston", "expansion", "repriced", "cap3"):
            row[f"cap8_minus_{key}_pp"] = row["cap8_rmse_pp"] - row[f"{key}_rmse_pp"]
        row["max_abs_medium_fine_pp"] = pde["grid_check"]["per_slice_max_iv_change_pp"][i]
        slices.append(row)
    return pooled, slices


def quotes(
    surface: pilot.Surface,
    heston: Record,
    exp: Record,
    cap3: Record,
    pde: Record,
) -> pd.DataFrame:
    q = prior.quote_results(surface, heston, exp).rename(columns={
        "logsv_pde_iv": "logsv_expansion_repriced_iv",
        "signed_gap_pp": "expansion_minus_repriced_pp",
        "above_005_pp": "expansion_gap_above_005_pp",
    })
    q["logsv_cap3_iv"] = pilot.flat(cap3["final"]["ivols"])
    q["logsv_cap8_iv"] = pilot.flat(pde["final"]["ivols"])
    q["cap8_minus_cap3_pp"] = 100 * (q.logsv_cap8_iv - q.logsv_cap3_iv)
    q["medium_minus_fine_pp"] = 100 * (pilot.flat(pde["medium"]["ivols"]) - q.logsv_cap8_iv)
    np.testing.assert_allclose(
        q.medium_minus_fine_pp.abs().max(), pde["grid_check"]["max_iv_change_pp"],
        rtol=0,
        atol=1e-10,
    )
    return q


def finish_figure(fig: plt.Figure, axes: np.ndarray, output: str, ncols: int) -> None:
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="outside lower center",
        ncols=ncols,
        frameon=False,
        fontsize=9,
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
    fig.savefig(HERE / output, dpi=180)
    plt.close(fig)


def plot_smiles(case: pilot.Case, q: pd.DataFrame) -> None:
    """Compare the three actual fits at each expiry, keeping the band visible."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(9.5, 6.4),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(f"{case.label}   ·   {pd.Timestamp(case.date):%d %B %Y}", fontsize=13)
    for ax, (ttm, g) in zip(axes.flat, q.groupby("ttm"), strict=True):
        x = 100 * np.log(g.strike / g.forward_price)
        ax.fill_between(
            x, 100 * g.bid_iv, 100 * g.ask_iv,
            color="#b9c3cb",
            alpha=.5,
            label="Bid–ask",
        )
        ax.plot(
            x, 100 * g.mid_iv, "o",
            color="#253340",
            markersize=2.8,
            zorder=4,
            label="Midpoint",
        )
        for key, values in (("heston", g.heston_iv), ("cap3", g.logsv_cap3_iv),
                            ("cap8", g.logsv_cap8_iv)):
            name, colour, style, _ = STYLES[key]
            ax.plot(
                x, 100 * values,
                color=colour,
                ls=style,
                lw=1.8 if key == "cap8" else 1.55,
                label=name,
            )
        expiry = pd.Timestamp(g.expiry.iloc[0]).strftime("%d %b")
        ax.set_title(
            f"{expiry} ({365 * ttm:.0f} days)",
            loc="left",
            fontsize=10,
        )
    for ax in axes[-1]:
        ax.set_xlabel("Log-moneyness (%)")
    fig.supylabel("Black implied volatility (%)")
    finish_figure(fig, axes, f"{case.stem}_smiles.png", 5)


def plot_maturities(table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(10, 6.1),
        layout="constrained",
    )
    fig.suptitle("Fit by maturity with historical mean reversion", fontsize=14)
    for ax, case in zip(axes.flat, pilot.CASES.values(), strict=True):
        frame = table.loc[table.market == case.label]
        for key, (name, colour, style, marker) in STYLES.items():
            if key == "repriced":
                continue
            ax.plot(
                frame.days, frame[f"{key}_rmse_pp"],
                color=colour,
                ls=style,
                lw=1.75,
                marker=marker,
                markersize=5,
                label=name,
            )
        ax.set_xticks(frame.days, [f"{x:.0f}" for x in frame.days])
        ax.set_ylim(bottom=0.)
        ax.set_title(
            f"{case.label}   ·   {pd.Timestamp(case.date):%d %b %Y}",
            loc="left",
            fontsize=11,
        )
    for ax in axes[-1]:
        ax.set_xlabel("Days to expiry")
    fig.supylabel("Black IV RMSE (percentage points)")
    finish_figure(fig, axes, "maturity_rmse.png", 4)


class Locals(Enum):
    EXHIBITS = 1


def run_local(local: Locals) -> None:
    if local is not Locals.EXHIBITS:
        raise ValueError(f'Unknown local case: {local}')
    pooled, maturities, parameters, starts, changes = [], [], [], [], []
    for case in pilot.CASES.values():
        surface, heston, expansion, cap3 = inputs(case.label)
        fit = pilot.read(fit_path(case))
        check(surface, fit, expansion)
        table, slices = comparison_rows(surface, heston, expansion, cap3, fit)
        pooled.extend(table)
        maturities.extend(slices)
        for key, record in (("heston", heston), ("expansion", expansion),
                            ("cap3", cap3), ("cap8", fit)):
            params = prior.parameter_row(record)
            params["model"] = STYLES[key][0]
            params["status"] = record["status"]
            parameters.append(params)
        starts.extend(prior.start_rows(fit))
        changes.append({
            "market": case.label,
            "cap8_rmse_pp": fit["final"]["rmse_pp"],
            "cap3_rmse_pp": cap3["final"]["rmse_pp"],
            "cap8_minus_cap3_pp": fit["rmse_change_pp"]["vs_cap3"],
            "improvement_pct": -100 * fit["rmse_change_pp"]["vs_cap3"] / cap3["final"]["rmse_pp"],
            "volvol_cap3": cap3["parameters"]["volvol"],
            "volvol_cap8": fit["parameters"]["volvol"],
            "theta_cap3": cap3["parameters"]["theta"],
            "theta_cap8": fit["parameters"]["theta"],
            "cap8_minus_repriced_pp": fit["rmse_change_pp"]["vs_expansion_repriced"],
            "cap8_minus_expansion_pp": fit["rmse_change_pp"]["vs_expansion"],
            "cap8_minus_heston_pp": fit["rmse_change_pp"]["vs_heston"],
            **{
                f"lower_vs_{key}": sum(row[f"cap8_minus_{key}_pp"] < -.0001 for row in slices)
                for key in ("heston", "expansion", "repriced", "cap3")
            },
            "ties_vs_cap3": sum(abs(row["cap8_minus_cap3_pp"]) <= .0001 for row in slices),
            "bounds": "|".join(fit["active_bounds"]),
            "medium_to_fine_rmse_pp": fit["grid_check"]["rmse_change_pp"],
            "max_abs_medium_fine_pp": fit["grid_check"]["max_iv_change_pp"],
        })
        q = quotes(surface, heston, expansion, cap3, fit)
        q.to_csv(HERE / f"{case.stem}_quote_results.csv", index=False)
        plot_smiles(case, q)
        print(case.label, len(q), "quotes, PDE RMSE", fit["final"]["rmse_pp"])
    for name, rows in (
        ("comparison_table", pooled),
        ("maturity_comparison", maturities),
        ("fitted_parameters", parameters),
        ("pde_starts", starts),
        ("rmse_changes", changes),
    ):
        pd.DataFrame(rows).to_csv(HERE / f"{name}.csv", index=False)
    plot_maturities(pd.DataFrame(maturities))


if __name__ == '__main__':
    run_local(local=Locals.EXHIBITS)
