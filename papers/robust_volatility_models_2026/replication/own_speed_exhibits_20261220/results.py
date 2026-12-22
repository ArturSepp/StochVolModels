"""Produce the model-specific results used in the manuscript from the matched panel."""

from __future__ import annotations

from enum import Enum
import argparse
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from papers.robust_volatility_models_2026.replication.calibration_grid_report_20261219 import (
    make_exhibits as ex,
)
from papers.robust_volatility_models_2026.replication.spx_risklab_exhibits_20261219 import (
    exhibits as prev,
)

if __package__:
    from .revalidate import BASE, OLD, SIM, core, design, grid
else:
    from revalidate import BASE, OLD, SIM, core, design, grid

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
OUT = HERE / "monte_carlo"


def fragment(name, data):
    TABLES.mkdir(exist_ok=True)
    (TABLES / (name + ".tex")).write_text(data.rstrip() + "\n", encoding="utf8", newline="\n")


def tables(fits):
    reference = {}
    for k in core.read(OLD / "fits.json")["reference"]:
        record = core.read(HERE / "references" / (k.replace("/", "_") + ".json"))
        assert record["inputs"] == core.digest(BASE / "fits.json")
        reference[k] = record["fit"]
    cost = grid.feller_cost(fits, reference, reference)
    cost["reference"] = "new"
    assert cost.K5.all() and len(cost) == 7
    cost.to_csv(HERE / "heston_feller_cost.csv", index=False)
    frame = ex.load_fits(BASE)
    screen = pd.read_csv(ex.PANEL / "screen.csv")
    feller, c = ex.feller_cost(frame, HERE)
    fragment("feller_cost", feller)
    # Keep the two original four-date quadratic tables in their existing precision.
    hist = pd.read_csv(BASE / "historical.csv", float_precision="round_trip")
    quad = hist.loc[hist.model == "Quadratic"].set_index("market")
    historical = []
    fitted = []
    for market, line in zip(
        ex.EXAMPLES, ex.examples_parameters(frame).splitlines()[2:6], strict=True
    ):
        cells = line.removesuffix(r"\\").split(" & ")
        h = quad.loc[market]
        sample = " to ".join(
            pd.Timestamp(day).strftime("%d %b %Y").lstrip("0") for day in (h.start, h.end)
        )
        historical.append(
            " & ".join([cells[0], sample] + [cells[j] for j in [2, 4, 5, 6, 8]]) + r"\\"
        )
        fitted.append(" & ".join(cells[j] for j in [0, 1, 3, 4, 5, 7, 9, 10]) + r"\\")
    fragment("example_history_rows", "\n".join(historical))
    fragment("example_parameter_rows", "\n".join(fitted))
    fragment("examples_scores", ex.examples_scores(frame, screen))
    fragment("panel_summary", ex.panel_summary(frame))
    lines = ex.solver_accuracy(frame).splitlines()
    lines[0] = lines[0].replace("llrrr", "llrr")
    lines[1] = r"Specification & Independent reference & Fits & Largest gap\\\midrule"
    for i in range(2, 9):
        pieces = lines[i].split(" & ")
        lines[i] = " & ".join(pieces[:3] + pieces[-1:])
    fragment("solver_accuracy", "\n".join(lines))
    v = ex.macros(frame, screen, c, fits_dir=BASE)
    v["referenceGapMax"] = f"{np.ceil(1.0e6 * frame.reference_gap.max()) / 100:.2f}"
    gld = frame[frame.market == "GLD 2024-03-28"].set_index("model").A
    v["gldGapThree"] = f"{gld['Quadratic'] - gld['ThreeHalves']:.2f}"
    # Compute range endpoints before rounding, using the same precision as the cost table.
    v["fellerCostMin"] = f"{c.difference_pp.min():.3f}"
    v["fellerCostMax"] = f"{c.difference_pp.max():.3f}"
    errors = frame.pivot(index="market", columns="model", values="A")
    quad_fit = frame.loc[frame.model == "Quadratic"].set_index("market")
    margin = quad_fit.p_kappa2 - quad_fit.p_beta
    v["logsvMarginMin"] = f"{margin.min():.3f}"
    loss = errors.Quadratic - errors.min(axis=1)
    non_btc = quad_fit.index[quad_fit.asset != "BTC"]
    v["otherLossMax"] = f"{loss.loc[non_btc].max():.3f}"
    ratio = np.hypot(quad_fit.p_beta, quad_fit.p_volvol) / quad.v
    for name, value in (("Min", ratio.min()), ("Median", ratio.median()), ("Max", ratio.max())):
        v["loadingRatio" + name] = f"{value:.2f}"
    # Only months with all four expiries enter the annual denominator.
    months = pd.read_csv(ex.PANEL / "gld_dependence.csv")
    eligible = (months.year == 2025) & (months["class"] != "unavailable")
    v["gldAvailableTwentyFive"] = str(int(eligible.sum()))
    # Preserve the archived calibration and quote records.
    with patch.object(prev, "HERE", HERE):
        diag = prev.spx_diagnostics(dict(fits=fits, reference=reference))
    v["spxFellerShare"] = f"{diag['share_of_gap'] * 100:.0f}"
    fig = ex.smile_figure(fits_dir=BASE, out=HERE / "figures")
    quotes = ex.selected_quotes().query("market=='SPXW'").reset_index(drop=True)
    assert quotes.contract.tolist() == core.surface(design.HERE, "SPXW").selected.contract.tolist()
    quotes["free"] = 100 * np.asarray(reference["SPXW/Heston"]["iv"])
    for ax, (_, g) in zip(fig.axes[:4], quotes.groupby("ttm"), strict=True):
        g = g.sort_values("k")
        ax.plot(
            g.k,
            g.free,
            color="#00776C",
            lw=1.2,
            linestyle=(0, (4, 1.4, 1, 1.4)),
            label="Heston without Feller (SPXW)",
        )
    fig.legends[0].remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.192)
    fig.supxlabel("Strike / forward", fontsize=9, y=0.103)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        columnspacing=1.4,
        handlelength=2.8,
        fontsize=7.5,
    )
    fig.savefig(HERE / "figures/example_smiles.png")
    ex.plt.close(fig)
    fragment("panel_macros", "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in v.items()))
    design.write_json(HERE / "exhibit_values.json", v)
    reference_old = core.read(OLD / "exhibit_values.json")
    print({k: (reference_old.get(k), val) for k, val in v.items() if reference_old.get(k) != val})


def simulate(fits):
    sha = core.digest(BASE / "fits.json")
    parts = []
    rows = []
    for k in fits:
        slug = k.replace("/", "_")
        f = HERE / "validation" / (slug + ".csv")
        item = core.read(f.with_suffix(".json"))
        assert item["inputs"] == sha and item["sha"] == core.digest(f)
        parts.append(pd.read_csv(f, float_precision="round_trip"))
        rows.append(item["row"])
    cheb = {k: (np.array(r["prices"]), np.array(r["iv"]), r["rmse_pp"]) for k, r in fits.items()}
    cases, quotes = grid.mc_surfaces(pd.concat(parts, ignore_index=True), cheb)
    assert len(cases) == 266 and len(quotes) == 18655
    cols = ["price_rmse_bp", "rms_se_bp", "outside_3se", "iv_rmse_pp", "cheb_fit_pp", "mc_fit_pp"]
    np.testing.assert_allclose(cases[cols], pd.DataFrame(rows)[cols], rtol=0, atol=1.0e-9)
    models = grid.summarise(cases)
    results = grid.selection(cases)
    OUT.mkdir(exist_ok=True)
    for name, df in (("models", models), ("surfaces", cases), ("quotes", quotes)):
        df.to_csv(OUT / (name + ".csv"), index=False)
    outliers = quotes.loc[
        quotes.outside_3se, ["market", "model", "contract", "optiontype", "error_bp", "se_bp"]
    ]
    results["simulation"] = asdict(SIM)
    results["outliers"] = outliers.to_dict("records")
    design.write_json(OUT / "results.json", results)
    fragment(
        "mc_rows",
        "\n".join(
            name + " & " + " & ".join(values) + r"\\"
            for name, values in grid.printed_mc(models).items()
        ),
    )
    print(
        results["same_winner"],
        "shared winners,",
        len(results["outliers"]),
        "quotes beyond 3 SE",
        flush=True,
    )


class Locals(Enum):
    TABLES = "tables"
    SIMULATE = "simulate"


def run_local(local=Locals.TABLES):
    data = core.read(BASE / "fits.json")["fits"]
    assert len(data) == 266 and all(r["status"] == "validated" for r in data.values())
    {Locals.TABLES: tables, Locals.SIMULATE: simulate}[local](data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["tables", "simulate"])
    run_local(Locals(parser.parse_args().task))
