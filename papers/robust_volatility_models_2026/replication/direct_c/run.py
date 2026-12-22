"""Current 38-surface paper workflow. Build or check outputs without changing paper/."""

from __future__ import annotations
import argparse
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import panel, exhibits, optimise
from .panel import (
    fit,
    NAME,
    HERE,
    PAPER,
    FLOOR,
    DELTA,
    FITS,
    TOL,
    BASE,
    sim,
    check,
    read,
    write,
    csv,
    hf,
    compare,
    historical,
    validate3,
)
from .exhibits import TAB, save, text

RECORD = HERE / "run_record.json"


def native_summary(data):
    """Independently match each historical equation and the surface to its own nu and c."""
    records = []
    for k, x in data["fits"].items():
        if x["model"] != NAME:
            continue
        p = validate3(x)
        h = read(historical(x["asset"], x["date"], NAME))
        z = h["parameters"]
        check(h["speed"] == p.a and h["end"] < x["date"] and h["n_scored"] == h["n"] - 21, k)
        row = dict(
            asset=x["asset"],
            market=x["market"],
            date=x["date"],
            a=p.a,
            nu_P=z["nu"],
            rho_P=z["rho"],
            nu_Q=p.volvol,
            rho_Q=p.rho,
            sigma0=np.sqrt(p.v0),
            rmse_pp=x["rmse_pp"],
            relative_pct=x["relative_pct"],
            coverage_pct=x["coverage_pct"],
        )
        for side, c, nu, rho, stat in [
            ("P", z["c"], z["nu"], None, h["stationary"]),
            ("index", z["c_Q"], z["nu"], z["rho"], h["index_stationary"]),
            ("Q", p.c, p.volvol, p.rho, x["stationary"]),
        ]:
            alpha = 2 + 2 * c / nu**2
            limit = max(0.005 * nu**2, 0.0 if rho is None else rho * nu - 0.5 * nu**2)
            check(c >= limit - 1.0e-11 and alpha >= FLOOR - 1.0e-12, (k, side))
            np.testing.assert_allclose(
                [alpha, np.sqrt(p.a / (c + 0.5 * nu**2)), 1 / np.sqrt(alpha - 2)],
                [stat[t] for t in ("alpha", "rms", "cv_variance")],
                rtol=1.0e-11,
            )
            row.update(
                {
                    "c_" + side: c,
                    "alpha_" + side: alpha,
                    "rms_" + side: stat["rms"],
                    "cv_" + side: stat["cv_variance"],
                    "floor_" + side: alpha <= FLOOR + TOL,
                }
            )
        records.append(row)
    df = pd.DataFrame(records)
    check(df.asset.value_counts().to_dict() == fit.ASSETS, "Asset coverage")
    check(
        df.floor_P.sum() == df.floor_index.sum() == 9 and df.floor_Q.sum() == 29, "Boundary counts"
    )
    check((df.alpha_Q <= FLOOR + 0.00005).sum() == 34, "Near-boundary fits")
    return df


def native_table(df):
    df.to_csv(TAB / "three_halves.csv", index=False)
    rows = []
    for label, (asset, _) in exhibits.res.ex.EXAMPLES.items():
        x = df[df.market == label].iloc[0]
        vals = [
            asset,
            x.date,
            f"{x.a:.3f}",
            f"{x.c_P:.4f}",
            f"{x.c_index:.4f}",
            f"{x.c_Q:.4f}",
            f"{x.alpha_P:.4f}",
            f"{x.alpha_index:.4f}",
            f"{x.alpha_Q:.4f}",
        ]
        rows.append(" & ".join(vals) + r"\\")
    save(
        TAB / "three_halves_examples.tex",
        r"""\begin{tabular}{@{}llrrrrrrr@{}}\toprule
Asset & Date & $a$ & $c_P$ & $c_{Q,h}$ & $c_Q$ & $\alpha_P$ & $\alpha_{Q,h}$ & $\alpha_Q$\\\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"\bottomrule\end{tabular}",
    )


def regression():
    """Guard the native decoder and check both pricing engines against the matched baselines."""
    data = read(FITS)
    df = native_summary(data)
    original = read(BASE / "fits.json")
    check(all(data[s] == original[s] for s in ("unrestricted", "sensitivity")), "Changed controls")
    for k, r in data["fits"].items():
        if r["model"] != NAME:
            check(r == original["fits"][k], k)
        else:
            actual = panel.paper_parameters(NAME, r["physical"], r["x"])
            check(vars(actual) == r["parameters"] and r["margin"] == DELTA, k)
            for attempt in r["attempts"]:
                for run in attempt["runs"]:
                    for vec in [run["x"], run["initial"]]:
                        panel.paper_parameters(NAME, r["physical"], vec)
    for rho, nu in ((-0.7, 3.0), (0.8, 0.4)):
        floor = fit.lower_c(nu, DELTA, rho)
        p = panel.paper_parameters(NAME, {"kappa": 5.0}, [0.2, floor, rho, nu])
        check(p.c == floor, "Boundary equality")
        try:
            panel.paper_parameters(NAME, {"kappa": 5.0}, [0.2, floor * 0.99, rho, nu])
        except (ValueError, AssertionError, RuntimeError):
            pass
        else:
            raise AssertionError("Rejected domain accepted")
    with (
        patch.multiple(exhibits.diag, BASE=HERE, HERE=HERE),
        patch.object(sim, "STAMP", panel.SIMULATED),
    ):
        q, d = exhibits.diag.mc_check(HERE)
        d = exhibits.diag.panel(HERE, q, d)
    check(not d["failures"] and len(d["agreements"]) == 38, "MC")
    check(len(d["reruns"]) == 18 and sum(a["contracts"] for a in d["reruns"]) == 1166, "Fine grid")
    # The unchanged six must reproduce every previous conditional Monte Carlo path summary.
    prev = csv(sim.HERE / "monte_carlo/surfaces.csv")
    mc = csv(HERE / "monte_carlo/surfaces.csv")

    def common(frame):
        return (
            frame[frame.model != NAME]
            .set_index(["market", "model"])
            .sort_index()[["cheb_fit_pp", "mc_fit_pp", "iv_rmse_pp", "outside_3se"]]
        )

    pd.testing.assert_frame_equal(common(prev), common(mc), rtol=0, atol=1.0e-11)
    check(len(common(mc)) == 228, "Common controls")
    # Independent analytical or PDE checks are for the same signed IVs used here.
    reference = csv(fit.HERE / "pricing_ranks.csv")
    ranks = reference[reference.scenario == compare.NEW]
    check(
        len(ranks) == 266
        and (ranks["rank"] == ranks.independent_rank).all()
        and (ranks["rank"] == ranks.finer_rank).all(),
        "Reference ranks",
    )
    gap = max(
        abs(r.rmse_pp - data["fits"][r.market + "/" + r.model]["rmse_pp"])
        for r in ranks.itertuples()
    )
    check(gap < 1.0e-10, "Independent ranking source")
    macros = read(HERE / "exhibit_values.json")["macros"]
    check(
        macros["threeHalvesShapeBinds"] == "29" and "threeHalvesCapBinds" not in macros,
        "Retired macro",
    )
    check("shape floor 29, correlation floor 4" in text(TAB / "panel_summary.tex"), "Limit labels")
    check(all("coordinate cap" not in text(p) for p in TAB.glob("*.tex")), "Stale limits")
    check((df.rmse_pp > 0).all() and len(df) == 38, "3/2 fits")
    return df


def inputs():
    compare.audit.verify_hashes(fit.HERE / "pricing_checks.json")
    compare.audit.verify_hashes(fit.HERE / "boundary_checks.json")
    paths = [
        Path(__file__),
        Path(optimise.__file__),
        Path(exhibits.__file__),
        Path(panel.__file__),
        PAPER,
        panel.INDEX,
        panel.SIMULATED,
        exhibits.RECORD,
        fit.HERE / "pricing_checks.json",
        fit.HERE / "boundary_checks.json",
        sim.HERE / "monte_carlo/surfaces.csv",
        fit.HERE / "pricing_ranks.csv",
        fit.HERE / "options_comparison.csv",
        fit.HERE / "boundary.csv",
    ]
    return hf.digests(paths)


class Locals(Enum):
    BUILD = "build"
    VERIFY = "verify"


def run_local(local=Locals.BUILD, workers=10):
    if local == Locals.BUILD:
        # exhibits.run_local verifies a completed simulation before reading it.
        # A figure rebuild must not resimulate or replace the original timing record.
        if not panel.SIMULATED.is_file():
            panel.run_local(panel.Locals.MC, workers)
        exhibits.run_local()
    else:
        panel.run_local(panel.Locals.VERIFY)
        exhibits.run_local(exhibits.Locals.VERIFY)
    df = regression()
    if local == Locals.BUILD:
        native_table(df)
        r = dict(
            created=fit.utc(),
            environment=fit.study.environment(),
            model=NAME,
            option_fields=fit.spx.Q_FIELDS,
            shape_floor=FLOOR,
            alpha_tolerance=TOL,
            generic_usage_margin=read(FITS)["margin"],
            three_halves_shape_margin=DELTA,
            pricing_martingale="c >= rho*nu - nu**2/2",
            warmup=21,
            inputs=inputs(),
            outputs=hf.digests([p for p in HERE.rglob("*") if p.is_file() and p != RECORD]),
        )
        r["payload_sha256"] = hf.payload_hash(r)
        write(RECORD, r)
    r = compare.audit.verify_hashes(RECORD)
    check(r["inputs"] == inputs(), "Source drift")
    check(r.pop("payload_sha256") == hf.payload_hash(r), "Payload drift")
    pd.testing.assert_frame_equal(csv(TAB / "three_halves.csv"), df, check_exact=True)
    print(
        "Verified 38 native drift vectors, 266 matched ranks, 228 unchanged controls,",
        "18,655 Monte Carlo pairs, 18 refinements and",
        len(r["outputs"]),
        "files.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=[x.value for x in Locals])
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    run_local(Locals(args.command), args.workers)
