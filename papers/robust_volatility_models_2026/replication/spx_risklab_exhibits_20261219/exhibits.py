"""Assemble calibration-grid figures and tables with only SPX replaced."""

from __future__ import annotations

from enum import Enum, auto

import numpy as np
import pandas as pd

from ..calibration_grid_report_20261219 import make_exhibits as exhibits
from ..calibration_panel_20261217 import select
from ..spx_risklab_calibration_20261219 import calibrate as spx
from .revalue import HERE, KEY, core, design, grid, source

MC = HERE / "monte_carlo"


def prepare() -> tuple[dict, dict]:
    """Join on the dated market/model keys. Keep the free Heston fit out of the ranking."""
    fresh = source()
    updated = core.read(HERE / "spx_grid.json")
    h = core.read(HERE / "spxw_heston.json")
    core.require(updated["input_sha256"] == h["input_sha256"] == core.digest(spx.OUT),
                 "New SPX sources")
    core.require(updated["mc_sha256"] == core.digest(HERE / "spx_mc.csv"), "MC data changed")
    data = core.read(grid.HERE / "fits.json")
    archived = core.read(grid.HERE / "archived_references.json")["fits"]
    changed = updated["fits"]
    core.require(set(changed) == {k for k, r in data["fits"].items() if r["asset"] == "SPX"},
                 "SPX replacement")
    for key, r in changed.items():
        core.require(r["x"] == fresh["fits"][key]["x"], key)
        core.require(r["quotes"] == data["fits"][key]["quotes"], key)
    core.require(changed[KEY] == h["constrained"], "SPXW constrained record")
    data["fits"].update(changed)
    archived[KEY] = h["free"]
    cost = grid.feller_cost(data["fits"], data["reference"], archived)
    cost.loc[cost.market == "SPXW", "reference"] = "new"
    core.require(len(cost) == 7 and cost.K5.all(), "Feller checks")
    np.testing.assert_allclose(cost.loc[cost.market == "SPXW", "difference_pp"],
                               h["cost_pp"], rtol=0, atol=1e-14)
    cost.to_csv(HERE / "heston_feller_cost.csv", index=False)
    data["reference"].update(archived)
    data["spx_update"] = dict(changed=sorted(changed), updated_reference=KEY,
                              input_sha256=core.digest(spx.OUT), environment=h["environment"])
    core.require(len(data["fits"]) == 266 and len(data["reference"]) == 7, "Fit accounting")
    error, ranks = select.quote_audit(data)
    all_rows = [*data["fits"].values(), *data["reference"].values()]
    maxima = {k: max(r[k] for r in all_rows) for k in ("reference_gap_pp", "grid_gap_pp")}
    core.require(max(maxima.values()) < design.TOL, "Pricing tolerance")
    panel = data["fits"]
    starts = [v["attempts"][-1]["runs"] for v in panel.values() if not v["reused"]]
    checks = dict(maxima=maxima, reference_rank_changes=ranks, score_check=error,
                  new=len(starts), reused=len(panel)-len(starts),
                  identical=sum(pair[1]["identical"] for pair in starts),
                  max_loss_difference=max(abs(x["loss"]-y["loss"]) for x, y in starts))
    core.require(all(r["success"] for pair in starts for r in pair), "Failed start")
    design.write_json(HERE / "fits.json", data)
    return data, checks


def monte_carlo(fits: dict) -> dict:
    """Recompute every panel statistic with the 63 fresh paired simulations."""
    MC.mkdir(exist_ok=True)
    original = pd.read_csv(grid.MC_OUT / "quotes.csv", float_precision="round_trip")
    new = pd.read_csv(HERE / "spx_mc.csv", float_precision="round_trip")
    key = ["market", "model", "contract"]
    expected = original.loc[original.asset == "SPX"].set_index(key).sort_index()
    actual = new.set_index(key).sort_index()
    pd.testing.assert_frame_equal(expected[["ttm", "bid_iv", "ask_iv", "weight"]],
                                  actual[["ttm", "bid_iv", "ask_iv", "weight"]], check_exact=True)
    quotes = pd.concat([original.loc[original.asset != "SPX"], new], ignore_index=True)
    inputs = {k: (np.asarray(r["prices"]), np.asarray(r["iv"]), r["rmse_pp"])
              for k, r in fits.items()}
    cases, quotes = grid.mc_surfaces(quotes, inputs)
    models = grid.summarise(cases)
    core.require(len(cases) == 266 and len(quotes) == 18655, "MC completeness")
    core.require((models.surfaces == 38).all() and (models.quotes == 2665).all(), "Counts")
    core.require(not new.outside_3se.any(), "Additional exceptions need finer simulation")
    checks = grid.selection(cases)
    checks["outside"] = quotes.loc[quotes.outside_3se, key].to_dict("records")
    checks["simulation"] = core.read(HERE / "spx_grid.json")["simulation"]
    quotes.to_csv(MC / "quotes.csv", index=False)
    cases.to_csv(MC / "surfaces.csv", index=False)
    models.to_csv(MC / "models.csv", index=False)
    design.write_json(MC / "section_7_5.json", checks)
    rows = [name + " & " + " & ".join(values) + r"\\" for name, values
            in grid.printed_mc(models).items()]
    exhibits.write("mc_rows.tex", "\n".join(rows) + "\n", out=HERE / "tables")
    return checks


def plot(free: dict) -> None:
    """Overlay the matched unconstrained Heston fit only in the SPXW panels."""
    folder = HERE / "figures"
    fig = exhibits.smile_figure(fits_dir=HERE, out=folder)
    q = exhibits.selected_quotes()
    q = q.loc[q.market == "SPXW"].reset_index(drop=True)
    s = core.surface(design.HERE, "SPXW")
    core.require(q.contract.tolist() == s.selected.contract.tolist(), "SPXW order")
    q["free"] = 100 * np.asarray(free["iv"])
    for ax, (_, g) in zip(fig.axes[:4], q.groupby("ttm"), strict=True):
        g = g.sort_values("k")
        ax.plot(g.k, g.free, color="#00776C", lw=1.2, linestyle=(0, (4, 1.4, 1, 1.4)),
                label="Heston without Feller (SPXW)")
    fig.legends[0].remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=.192)
    fig.supxlabel("Strike / forward", fontsize=9, y=.103)
    fig.legend(handles, labels, loc="lower center", ncol=3, columnspacing=1.4,
               handlelength=2.8, fontsize=7.5)
    fig.savefig(folder / "example_smiles.png")
    exhibits.plt.close(fig)



def spx_diagnostics(data: dict) -> dict:
    """Compute within-expiry errors and each expiry's contribution to the Feller cost."""
    fitted = data["fits"]
    q = core.surface(design.HERE, "SPXW").selected.copy()
    cases = {"without": data["reference"][KEY], "with": fitted[KEY],
             "quadratic": fitted["SPXW/Quadratic"]}
    for name, r in cases.items():
        q[name] = q.weight * (100 * (np.asarray(r["iv"]) - q.mid_iv)) ** 2
        np.testing.assert_allclose(q[name].sum(), r["rmse_pp"] ** 2, atol=1e-12, rtol=0)
    grouped = q.groupby("ttm")
    mse = grouped[list(cases)].sum()
    change = mse["with"] - mse["without"]
    errors = np.sqrt(mse.div(grouped.weight.sum(), axis=0))
    errors.insert(0, "days", 365 * errors.index)
    errors.insert(1, "quotes", grouped.size())
    errors["mse_change"] = change
    errors["share"] = change / change.sum()
    errors.to_csv(HERE / "spxw_expiries.csv", index=False)
    a = {k: r["rmse_pp"] for k, r in cases.items()}
    values = pd.DataFrame([dict(market=r["market"], model=r["model"], A=r["rmse_pp"])
                           for r in fitted.values() if r["asset"] == "SPX"])
    scores = values.pivot(index="market", columns="model", values="A")
    return dict(mean=scores.mean().to_dict(), quarterly=scores.drop("SPXW").mean().to_dict(),
                share_longest=float(errors["share"].iloc[-2:].sum()),
                share_of_gap=(a["with"]-a["without"])/(a["with"]-a["quadratic"]))


class Locals(Enum):
    BUILD = auto()


def run_local(local: Locals = Locals.BUILD) -> None:
    if local != Locals.BUILD:
        raise ValueError(local)
    data, checks = prepare()
    values = exhibits.run_local(fits_dir=HERE, out=HERE)
    checks["spx"] = spx_diagnostics(data)
    checks["mc"] = monte_carlo(data["fits"])
    # The text gives an upper bound. Round up at the precision of the solver table.
    upper = np.ceil(1e6 * max(r["reference_gap_pp"] for r in data["fits"].values())) / 100
    values["referenceGapMax"] = f"{upper:.2f}"
    exhibits.write("panel_macros.tex", "".join(
        f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in values.items()
    ), out=HERE / "tables")
    design.write_json(HERE / "exhibit_values.json", values)
    plot(data["reference"][KEY])
    checks["hashes"] = {}
    inputs = [grid.HERE / "fits.json", grid.HERE / "archived_references.json",
              grid.MC_OUT / "quotes.csv", design.HERE / "quotes.csv", spx.OUT]
    for p in inputs + sorted(HERE.rglob("*")):
        if p.is_file() and p.name != "checks.json" and "__pycache__" not in p.parts:
            checks["hashes"][p.relative_to(HERE.parent).as_posix()] = core.digest(p)
    design.write_json(HERE / "checks.json", checks)
    old = core.read(grid.HERE / "exhibit_values.json")
    print("Macro changes", {k: (old[k], v) for k, v in values.items() if old[k] != v})
    print("MC", checks["mc"]["same_winner"], checks["mc"]["disagreements"])


if __name__ == "__main__":
    run_local()
