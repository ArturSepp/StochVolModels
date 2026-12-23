"""Build IV, parameter and runtime comparisons from saved full-chain valuations."""
from __future__ import annotations

from dataclasses import asdict
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmarks import BOUNDS, HERE, LABELS, MODEL, load, output, pilot

NAMES = {"heston": "Heston", "pde": "LogSV PDE", "chebyshev": "LogSV Chebyshev"}


def validated(s, method):
    """Check calibration metadata, objective, starts and timers against raw outputs."""
    record = pilot.read(output(s.case.label, method))
    assert record["input_hashes"] == s.hashes and record["physical"] == s.hist
    assert record["status"] == "completed" and record["agreement"]["passed"]
    assert record["market"] == s.case.label and record["method"] == method
    h = method == "heston"
    starts = pilot.start_vectors(s, "Heston" if h else MODEL)
    for r in record.get("initial", record["runs"]):
        np.testing.assert_equal(r["start"], starts[r["id"]])
    runs = record.get("initial", [])+record["runs"]
    if h:
        assert record["parameters"]["kappa"] == s.hist["kappa"]
    else:
        for key in ("kappa1", "kappa2"):
            np.testing.assert_equal(record["parameters"][key], s.hist[key])
        np.testing.assert_equal(record["bounds"], [b.tolist() for b in BOUNDS])
        best = min(record["runs"], key=lambda a: a["rmse_pp"])
        np.testing.assert_equal(record["refinement"]["start"], best["x"])
        runs.append(record["refinement"])
        assert record["refinement"]["parameters"] == record["parameters"]
        block = record["final"] if method == "pde" else record["pde"]
        assert block["grid"] == asdict(pilot.GRID)
    for run in runs:
        x = np.array(run["x"])
        assert np.all(x >= record["bounds"][0]) and np.all(x <= record["bounds"][1])
        if run.get("grid", {}).get("degree") == 64:
            assert run["max_nfev"] == 4
        else:
            assert run["valid"] and run["success"]
    assert record["calls"] == sum(r["calls"] for r in runs)
    assert record["optimizer_seconds"] == sum(r["seconds"] for r in runs)
    return record


def timing(label, method, r):
    """Stage durations include all solver calls but exclude validation and warm-ups."""
    def times(key):
        return sum(o["seconds"] for o in r.get(key, []))

    stages = r.get("initial", []) + r["runs"]
    if "refinement" in r:
        stages.append(r["refinement"])
    return dict(
        market=label, method=NAMES[method], calls=r["calls"], winner=r["winning_start"],
        start_agreement=r["agreement"]["passed"],
        invalid_calls=sum(o["invalid_calls"] for o in stages),
        direct_nodes=sum(o.get("direct_nodes", 0) for o in stages),
        initial_sec=times("initial"), search_sec=times("runs"),
        refine_sec=r.get("refinement", {}).get("seconds", 0.),
        optimizer_sec=r["optimizer_seconds"],
        mean_ms_per_call=1e3*r["optimizer_seconds"]/r["calls"],
        validation_sec=r["validation_seconds"],
        spectral_checks_sec=r.get("spectral_checks_seconds", 0.),
        pde_repricing_sec=r.get("pde", {}).get("seconds", 0.),
        optimizer_plus_checks_sec=r["optimizer_seconds"]+r["validation_seconds"],
    )


def score(s, key, block, q):
    """Rebuild the pooled and maturity results from the same per-quote IVs."""
    iv = pilot.flat(block["ivols"])
    q[key+"_iv"] = iv
    q[key+"_price"] = pilot.flat(block["prices"])
    stats = pilot.score(s, iv)
    for k in ("rmse_pp", "per_slice_rmse_pp", "inside_count", "within_bidask_percent"):
        np.testing.assert_allclose(stats[k], block[k], atol=1e-10, rtol=0)
    return stats


def plot(s, q, out):
    """Plot quoted spreads and residuals so nearly identical LogSV fits are legible."""
    fig, axes = plt.subplots(
        2, 4, figsize=(13, 5.4), height_ratios=[3, 1.25], sharex="col", layout="constrained",
    )
    fig.suptitle(
        f"{s.case.label}   ·   {pd.Timestamp(s.case.date):%d %B %Y}   ·   "
        "Fixed historical mean reversion", fontsize=14,
    )
    for i, (ttm, g) in enumerate(q.groupby("ttm")):
        ax, lower = axes[:, i]
        x = 100*np.log(g.strike / g.forward_price)
        ax.fill_between(x, g.bid_iv*100, g.ask_iv*100, color="#dde3e7", label="Bid–ask")
        ax.plot(x, g.mid_iv*100, ".", ms=5, color="#1b2938", label="Midpoint", zorder=5)
        ax.plot(x, g.heston_iv*100, "--", color="#b36321", lw=1.6, label="Heston")
        ax.plot(x, g.chebyshev_iv*100, color="#12648e", lw=2, label="LogSV Chebyshev")
        ax.plot(x, g.pde_iv*100, "o", mfc="white", mec="#16624c", markevery=2, ms=4,
                label="LogSV PDE")
        ax.set_title(f"{pd.Timestamp(g.expiry.iloc[0]):%d %b} ({365*ttm:.0f} days)",
                     fontsize=11, loc="left")
        lower.axhline(0, color="#6d7983", lw=.9)
        lower.plot(x, g.pricing_gap_bp, color="#65468c", lw=1.3,
                   label="Chebyshev − PDE at Chebyshev parameters (bp)")
        lower.set_xlabel("Log-moneyness (%)", fontsize=9)
        if i == 0:
            ax.set_ylabel("Black IV (%)")
            lower.set_ylabel("IV gap (bp)")
        ax.tick_params(labelbottom=False)
        for plot_ax in (ax, lower):
            plot_ax.spines[["top", "right"]].set_visible(False)
            plot_ax.grid(axis="y", alpha=.2)
            plot_ax.tick_params(labelsize=9)
            plot_ax.ticklabel_format(axis="y", useOffset=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    extra, desc = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles+extra, labels+desc, ncols=6, fontsize=9,
               loc="outside lower center", frameon=False)
    fig.savefig(out, dpi=170)
    plt.close(fig)

class Locals(Enum):
    SUMMARY = 1


def run_local(local: Locals = Locals.SUMMARY):
    """Compare the two pricing algorithms at identical and separately fitted parameters."""
    if local is not Locals.SUMMARY:
        raise ValueError(local)
    tables, slices, params, times, diagnostics, frames = [], [], [], [], [], []
    for label in LABELS:
        s, _ = load(label)
        data = {m: validated(s, m) for m in NAMES}
        c, d = data["chebyshev"], data["pde"]
        for a, b in zip(c["initial"], d["runs"], strict=True):
            np.testing.assert_equal(a["start"], b["start"])
        q = pd.concat(s.groups, ignore_index=True)[[
            "contract", "ttm", "expiry", "strike", "forward_price", "discount",
            "optiontype", "bid_iv", "ask_iv",
        ]].copy()
        q.insert(0, "market", label)
        q["mid_iv"] = s.mid
        results = {k: score(s, k, v["final"], q) for k, v in data.items()}
        results["repriced"] = score(s, "repriced", c["pde"], q)
        q["pricing_gap_bp"] = 1e4*(q.chebyshev_iv-q.repriced_iv)
        q["fit_gap_bp"] = 1e4*(q.repriced_iv-q.pde_iv)
        frames.append(q)
        plot(s, q, HERE / f"{s.case.stem}_comparison.png")
        shared = dict(market=label, date=s.case.date)
        for key, r in data.items():
            assert r["environment"] == d["environment"]
            times.append(timing(label, key, r))
            params.append(dict(
                **shared, method=NAMES[key], **r["parameters"],
                active_bounds="|".join(r["active_bounds"]),
            ))
        tables.append(dict(
            **shared, quotes=len(q),
            **{name+"_pp": v["rmse_pp"] for name, v in results.items()},
            **{name+"_inside": v["inside_count"] for name, v in results.items()},
            improvement_pct=100*(1-results["chebyshev"]["rmse_pp"]/results["heston"]["rmse_pp"]),
            **{k+"_sec": v["optimizer_seconds"] for k, v in data.items()},
            speedup=d["optimizer_seconds"]/c["optimizer_seconds"],
        ))
        for i, (t, block) in enumerate(q.groupby("ttm")):
            slices.append(dict(
                **shared, days=t*365, expiry=block.expiry.iloc[0], quotes=len(block),
                **{name+"_pp": v["per_slice_rmse_pp"][i] for name, v in results.items()},
                **{name+"_inside_pct": v["per_slice_inside_percent"][i]
                   for name, v in results.items()},
                max_pricing_gap_pp=block.pricing_gap_bp.abs().max()/100,
            ))
        changes = {f: c["parameters"][f]-d["parameters"][f] for f in c["parameter_order"]}
        diagnostics.append(dict(
            **shared, **{k+"_gap_pp": v for k, v in c["max_gap_pp"].items()},
            max_independent_fit_iv_pp=q.fit_gap_bp.abs().max()/100,
            max_price_gap_bp_forward=1e4*(q.chebyshev_price-q.repriced_price).abs().max(),
            max_relative_parameter_pct=100*max(
                abs(diff/d["parameters"][key]) for key, diff in changes.items()
            ),
            **{"delta_"+k: v for k, v in changes.items()},
            market_rmse_delta_pp=c["final"]["rmse_pp"]-d["final"]["rmse_pp"],
            pde_refit_delta_pp=c["pde"]["rmse_pp"]-d["final"]["rmse_pp"],
            worst_pricing_contract=q.loc[q.pricing_gap_bp.abs().idxmax(), "contract"],
        ))
    for stem, records in [
        ("comparison_table", tables), ("maturity_comparison", slices),
        ("fitted_parameters", params), ("runtime", times), ("validation", diagnostics),
    ]:
        pd.DataFrame(records).to_csv(HERE / f"{stem}.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(HERE / "quote_results.csv", index=False)
    print(pd.DataFrame(tables).to_string(index=False))


if __name__ == '__main__':
    run_local(local=Locals.SUMMARY)

