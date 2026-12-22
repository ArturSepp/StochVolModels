"""Paper panel. Adopt the verified direct-c histories, rebuild prices and simulate in native units."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ..three_halves_margin_panel_20261221 import fit, compare
from ..three_halves_margin_panel_20261221.fit import (
    spx,
    NAME,
    DELTA,
    BASE,
    core,
    read,
    write,
    check,
    case_file,
    hf,
)
from ..warmup_exhibits_20261221 import simulation as sim

ROOT = Path(__file__).resolve().parent
HERE = ROOT / "results"
PAPER = ROOT.parents[1] / "paper/robust_volatility_models.tex"
HISTORY = HERE / "histories"
FITS = HERE / "fits.json"
INDEX = HERE / "panel_record.json"
SIMULATED = HERE / "simulation_record.json"
TOL = 1.0e-7
FLOOR = 2 + DELTA
csv = compare.frame
legacy_parameters = sim.rv.mc.core.parameters


def historical(asset, date, model):
    folder = HISTORY if model == NAME else BASE / "histories"
    return folder / asset.lower() / date / model / "history.json"


def validate3(record):
    check(
        record["model"] == NAME and record["fields"] == list(spx.Q_FIELDS),
        "Expected initial vol, c, rho, volvol",
    )
    params = spx.parameters(NAME, record["physical"], record["x"])
    check(
        vars(params) == record["parameters"] and params.a == record["own_speed"], record["market"]
    )
    check(
        params.c >= spx.lower_c(params.volvol, DELTA, params.rho) - 1.0e-11,
        "3/2 moment or martingale limit",
    )
    return params


def paper_parameters(model, physical, x):
    """The second fitted coordinate is c. Other model vectors keep their original meaning."""
    if model != NAME:
        return legacy_parameters(model, physical, x)
    p = spx.parameters(model, physical, x)
    check(p.c >= spx.lower_c(p.volvol, DELTA, p.rho) - 1e-11, "Infeasible direct c")
    return p


def panel_inputs():
    fit.run_local(fit.Locals.VERIFY)
    return sim.warm_inputs() | hf.digests(
        [
            Path(__file__),
            fit.RECORD,
            fit.INPUTS,
            BASE / "fits.json",
            *[
                case_file(label, stage)
                for label in fit.h.old.roster()
                for stage in ("history", "options")
            ],
        ]
    )


def prepare():
    """Keep all 228 unaffected pairs, Heston controls and GARCH sensitivities unchanged."""
    signed = panel_inputs()
    table = csv(BASE / "historical.csv")
    data = read(BASE / "fits.json")
    out = []
    pairs = []
    check([len(data[x]) for x in ["fits", "unrestricted", "sensitivity"]] == [266, 38, 19], "Panel")
    for row in table.itertuples():
        k = row.market + "/" + row.model
        file = historical(row.asset, row.date, row.model)
        if row.model == NAME:
            hp = case_file(row.market, "history")
            rec = read(hp)
            q = read(case_file(row.market, "options"))
            spx.validate(q, DELTA, rec, core.digest(hp), data["fits"][k])
            validate3(q)
            check(
                rec["stationary"]["alpha"] >= FLOOR - 1e-12
                and rec["index_stationary"]["alpha"] >= FLOOR - 1e-12,
                k,
            )
            check(rec["map_margin"] == rec["margin"] == DELTA and rec["warmup"] == 21, k)
            p = rec["parameters"]
            check(rec["fields"] == list(spx.P_FIELDS) and rec["speed"] == p["a"], k)
            old = read(BASE / "histories" / row.asset.lower() / row.date / NAME / "history.json")
            rec.update(
                stationary_rms_vol=rec["stationary"]["rms"],
                year=old["year"],
                selected_start=1 + int(np.argmax([r["score"] for r in rec["runs"]])),
                history_source_sha256=core.digest(hp),
            )
            file.parent.mkdir(parents=True, exist_ok=True)
            write(file, rec)
            out.append(file)
            q.update(
                history_end=rec["end"],
                panel_history_sha256=core.digest(file),
                optimizer_coordinate="c",
                section="fits",
            )
            data["fits"][k] = q
        r = read(file)
        opt = data["fits"][k]
        check(
            opt["own_speed"] == r["speed"]
            and opt["date"] == r["date"] == row.date
            and r["end"] < row.date,
            k,
        )
        check(r["n_scored"] == row.scored == row.n - 21 and r["model"] == row.model, k)
        pairs.append(
            dict(
                market=row.market,
                asset=row.asset,
                date=row.date,
                model=row.model,
                example=row.example,
                start=row.start,
                scored_from=row.scored_from,
                end=row.end,
                n=row.n,
                scored=row.scored,
                speed=r["speed"],
                mean_score=r["mean_score"],
                historical_rms=r["stationary_rms_vol"],
                history_file=sim.relative(file),
                **r["parameters"],
            )
        )
    write(FITS, data)
    hist = pd.DataFrame(pairs)
    hist["rank"] = hist.groupby("market").mean_score.rank(ascending=False, method="min").astype(int)
    dest = HERE / "historical.csv"
    hist.to_csv(dest, index=False)
    out.extend([dest, FITS])
    write(INDEX, dict(inputs=signed, outputs=hf.digests(out), shape_floor=FLOOR))
    print(
        "Prepared",
        len(hist),
        "histories,",
        len(data["fits"]),
        "main fits, 38 Heston controls and 19 GARCH controls.",
        flush=True,
    )


def verify():
    check(panel_inputs() == read(INDEX)["inputs"], "Panel dependencies changed")
    compare.audit.verify_hashes(INDEX)
    return read(FITS)


def job(key, r):
    if r["model"] == NAME:
        validate3(r)
    with (
        patch.multiple(sim.rv, HERE=HERE, BASE=HERE),
        patch.object(sim.rv.mc.core, "parameters", paper_parameters),
    ):
        return sim.rv.run_one(key, r, False)


def fine(key, r, seed):
    if r["model"] == NAME:
        validate3(r)
    with (
        patch.multiple(sim.refine, HERE=HERE, BASE=HERE, OUT=HERE / "monte_carlo"),
        patch.object(sim.rv.mc.core, "parameters", paper_parameters),
    ):
        return sim.refine.repeat(key, seed, r)


@contextmanager
def simulation():
    """Use the common simulation policy and isolate all generated files from signed inputs."""
    original = sim.inputs

    def dependencies():
        with patch.object(sim, "BASE", BASE):
            return original() | hf.digests([Path(sim.__file__), Path(__file__), INDEX, FITS])

    with patch.multiple(
        sim,
        HERE=HERE,
        BASE=HERE,
        OUT=HERE / "monte_carlo",
        STAMP=SIMULATED,
        inputs=dependencies,
        job=job,
        fine=fine,
    ):
        yield


class Locals(Enum):
    BUILD = "build"
    MC = "mc"
    VERIFY = "verify"
    FIT = "fit"


def run_local(local=Locals.MC, workers=10):
    if local == Locals.FIT:
        # Resume the native optimiser from its own checkpoints, including the signed SPX stage.
        if not fit.RECORD.exists():
            fit.run_local(fit.Locals.FIT, workers)
        local = Locals.BUILD
    if local != Locals.VERIFY:
        prepare()
    verify()
    if local != Locals.BUILD:
        with simulation():
            sim.run_local(sim.Locals.VERIFY if local == Locals.VERIFY else sim.Locals.MC, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[x.value for x in Locals])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run_local(Locals(args.task), args.workers)
