"""Compare the fixed-bound TLT expansion solutions, PDE restarts and Heston."""
from __future__ import annotations

from enum import Enum
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run_expansion import (
    BOUNDS, FIELDS, HERE, LABELS, Record, active_bounds, inputs, path, pilot, reference, vector,
)

STYLES = {
    "heston": ("Heston", "#7b3fa0", "--"),
    "expansion": ("Expansion", "#c76912", "-."),
    "repriced": ("Same vector via PDE", "#566972", ":"),
    "warm": ("PDE refit", "#126799", "-"),
}


def check_record(s: pilot.Surface, r: Record, direct: Record) -> None:
    if (r["snapshot"] != s.case.label or r["input_hashes"] != s.hashes
            or pilot.digest(reference.fit_path(s.case)) != r["pde_sha256"]
            or r["environment"] != direct["environment"]
            or r["benchmark_hashes"] != direct["benchmark_hashes"]
            or r["physical"] != s.hist or r["bounds"] != direct["bounds"]):
        raise ValueError(f"Stale inputs for {s.case.label}")
    for name in ("kappa1", "kappa2"):
        np.testing.assert_equal(r["parameters"][name], s.hist[name])
    x = vector(r)
    if np.any(x < BOUNDS[0]) or np.any(x > BOUNDS[1]):
        raise ArithmeticError(f"Bounds violated for {s.case.label}")
    np.testing.assert_equal(active_bounds(x), r["active_bounds"])
    np.testing.assert_equal(r["refinement"]["x"], x)
    if "source" in r:
        seed = (pilot.fit_path(s.case, "LogSV") if r["source"] == "saved"
                else path(s.case.label, "expansion_fit"))
        np.testing.assert_equal(pilot.digest(seed), r["seed_sha256"])
        np.testing.assert_equal(r["coarse"]["start"], vector(pilot.read(seed)))
    np.testing.assert_equal(r.get("pde", r["final"])["grid"], direct["final"]["grid"])


def rows(
    s: pilot.Surface,
    quotes: pd.DataFrame,
    key: str,
    values: Record,
) -> tuple[Record, list[Record]]:
    iv = pilot.flat(values["ivols"])
    result = pilot.score(s, iv)
    for field in ("rmse_pp", "per_slice_rmse_pp", "inside_count", "within_bidask_percent"):
        np.testing.assert_allclose(
            result[field], values[field],
            rtol=0,
            atol=1e-10,
        )
    quotes[key + "_iv"] = iv
    common = {"market": s.case.label, "date": s.case.date, "valuation": key}
    summary = {
        **common,
        "quotes": len(iv),
        "iv_rmse_pp": result["rmse_pp"],
        "shortest_iv_rmse_pp": result["per_slice_rmse_pp"][0],
        "inside_count": result["inside_count"],
        "inside_pct": result["within_bidask_percent"],
    }
    maturities = [{
        **common,
        "expiry": g.expiry.iloc[0],
        "days": 365 * g.ttm.iloc[0],
        "quotes": len(g),
        "iv_rmse_pp": result["per_slice_rmse_pp"][i],
        "inside_pct": result["per_slice_inside_percent"][i],
    } for i, g in enumerate(s.groups)]
    return summary, maturities


def parameter_row(label: str, key: str, fit: Record) -> Record:
    return {
        "market": label,
        "fit": key,
        **fit["parameters"],
        "theta_min": fit["bounds"][0][FIELDS.index("theta")],
        "volvol_max": fit["bounds"][1][FIELDS.index("volvol")],
        "active_bounds": "|".join(fit["active_bounds"]),
        "status": fit["status"],
    }


def run_row(label: str, name: str, run: Record) -> Record:
    return {
        "market": label,
        "engine": name,
        "stage": run["id"],
        **{f"start_{k}": v for k, v in zip(FIELDS, run["start"], strict=True)},
        **run["parameters"],
        "initial_rmse_pp": run["start_rmse_pp"],
        "terminal_rmse_pp": run["rmse_pp"],
        "nfev": run["nfev"],
        "calls": run["calls"],
        "invalid_calls": run["invalid_calls"],
        "converged": run["success"],
        "termination": run["message"],
    }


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
    """Compare expansion, PDE revaluation and refit against the market and Heston."""
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(10.5, 6.5),
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    fig.suptitle(
        f"{case.label}   ·   {pd.Timestamp(case.date):%d %B %Y}   ·   "
        "θ floor 0.01, ε cap 5",
        fontsize=12,
    )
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
        for key, (name, colour, style) in STYLES.items():
            values = g[key + "_iv"]
            ax.plot(
                x, 100 * values,
                color=colour,
                ls=style,
                lw=1.8 if key == "warm" else 1.55,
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
    finish_figure(fig, axes, f"{case.stem}_smiles.png", 6)


class Locals(Enum):
    EXHIBITS = 1


def run_local(local: Locals) -> None:
    if local is not Locals.EXHIBITS:
        raise ValueError(f'Unknown local case: {local}')
    pooled, slices, params, runs, diagnostics = [], [], [], [], []
    for label in LABELS:
        s, heston, old, direct = inputs(label)
        selected = pilot.read(path(label, "expansion_fit"))
        saved = pilot.read(path(label, "pde_from_saved"))
        matched = pilot.read(path(label, "pde_from_matched"))
        for fit in (selected, saved, matched):
            check_record(s, fit, direct)
        cross = pilot.read(path(label, "expansion_at_pde"))
        if cross["pde_sha256"] != pilot.digest(reference.fit_path(s.case)):
            raise ValueError("Repeat the cross-pricing diagnostic")
        q = pd.concat(s.groups, ignore_index=True)[[
            "contract", "expiry", "ttm", "strike", "forward_price", "optiontype",
            "discount", "bid_iv", "ask_iv",
        ]].copy()
        q.insert(0, "market", label)
        q["mid_iv"] = s.mid
        cases = {
            "heston": heston["final"],
            "old_expansion": old["final"],
            "old_repriced": old["pde"],
            "expansion": selected["final"],
            "repriced": selected["pde"],
            "direct_pde": direct["final"],
            "saved_warm": saved["final"],
            "warm": matched["final"],
        }
        for key, values in cases.items():
            line, maturities = rows(s, q, key, values)
            pooled.append(line)
            slices.extend(maturities)
        for name, fit in (("old_expansion", old), ("expansion", selected),
                          ("direct_pde", direct), ("saved_warm", saved), ("warm", matched)):
            params.append(parameter_row(label, name, fit))
        for run in selected["runs"] + [selected["refinement"]]:
            runs.append(run_row(label, "expansion", run))
        for name, fit in (("saved_warm", saved), ("warm", matched)):
            for run in (fit["coarse"], fit["refinement"]):
                runs.append(run_row(label, name, run))
        q["expansion_minus_pde_pp"] = 100 * (q.expansion_iv - q.repriced_iv)
        q["restart_minus_direct_pp"] = 100 * (q.warm_iv - q.direct_pde_iv)
        q["above_005_pp"] = q.expansion_minus_pde_pp.abs() > .05
        if q.above_005_pp.sum() != len(selected["pde"]["above_005_pp"]):
            raise ValueError(f"{label} exception count changed")
        q.to_csv(HERE / f"{s.case.stem}_quote_results.csv", index=False)
        plot_smiles(s.case, q)
        diagnostics.append({
            "market": label,
            "quotes": len(q),
            "expansion_winner": selected["winning_start"],
            "original_starts_agree": selected["original_starts_agree"]["passed"],
            "expansion_rmse_pp": selected["final"]["rmse_pp"],
            "same_vector_pde_rmse_pp": selected["pde"]["rmse_pp"],
            "gaps_over_005_pp": q.above_005_pp.sum(),
            "max_abs_gap_pp": q.expansion_minus_pde_pp.abs().max(),
            "worst_contract": q.loc[q.expansion_minus_pde_pp.abs().idxmax(), "contract"],
            "matched_restart_minus_direct_rmse_pp": matched["rmse_vs_direct_pp"],
            "saved_restart_minus_direct_rmse_pp": saved["rmse_vs_direct_pp"],
            "max_abs_restart_minus_direct_iv_pp": q.restart_minus_direct_pp.abs().max(),
            "expansion_failed_ivs_at_direct_pde": cross.get("invalid_iv_count", 0),
            "nonfinite_premiums_at_direct_pde": cross["nonfinite_premiums"],
            "outside_bounds_at_direct_pde": cross["outside_price_bounds"],
        })
        print(label, diagnostics[-1], flush=True)
    for name, records in (("comparison_table", pooled), ("maturity_comparison", slices),
                          ("fitted_parameters", params), ("optimizer_runs", runs),
                          ("pricing_checks", diagnostics)):
        pd.DataFrame(records).to_csv(HERE / f"{name}.csv", index=False)


if __name__ == '__main__':
    run_local(local=Locals.EXHIBITS)
