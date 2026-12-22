"""Conditional Monte Carlo for the 133 converted main fits, including both refinement seeds."""

from __future__ import annotations
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import pandas as pd
import numpy as np

from .calibrate import HERE, OUT, WORK, BASE, dc, core, path, FUNDS, reprice, require, free
from ..calibration_panel_20261217 import monte_carlo as mc, design
from ..own_speed_exhibits_20261220 import refine

VALID = OUT / "validation"
MC = OUT / "monte_carlo"
DONE = WORK / "checks"
SIM = dc.sim.SIM


def slug(key):
    return key.replace("/", "_")


def one(key):
    token = slug(key)
    record = path("fits", key)
    sha = core.digest(record)
    stamp = DONE / (token + ".json")
    target = VALID / (token + ".csv")
    if stamp.exists():
        saved = core.read(stamp)
        require(saved["calibration"] == sha and saved["sha"] == core.digest(target), key)
        return key
    r = core.read(record)
    require(r["status"] == "validated" and r["section"] == "fits" and r["shape"], key)
    with (
        patch.object(core, "parameters", dc.paper_parameters),
        patch.object(design, "HERE", HERE),
        patch.object(refine, "OUT", MC),
    ):
        row, q = mc.compare(HERE, r, SIM, False)
        q.to_csv(target, index=False)
        reruns = []
        if row["outside_3se"]:
            for seed in (SIM.seed, SIM.seed + 1):
                reruns.append(refine.repeat(key, seed, r))
    free.write(stamp, dict(calibration=sha, row=row, sha=core.digest(target), reruns=reruns))
    return key


def join():
    fitfile = OUT / "fits.json"
    fits = core.read(fitfile)["fits"]
    sha = core.digest(fitfile)
    oldsha = core.digest(BASE / "fits.json")
    unchanged = core.read(BASE / "fits.json")["fits"]
    prior = pd.read_csv(BASE / "monte_carlo/reruns.csv", float_precision="round_trip")
    reruns = []
    items = []
    parts = []
    for key, r in fits.items():
        token = slug(key)
        file = VALID / (token + ".csv")
        if r["market"] in FUNDS:
            rec = core.read(DONE / (token + ".json"))
            require(core.read(path("fits", key)) == r, key)
            require(rec["calibration"] == core.digest(path("fits", key)), key)
            reruns += rec["reruns"]
        else:
            require(r == unchanged[key], key)
            rec = core.read(BASE / "validation" / (token + ".json"))
            require(rec["inputs"] == oldsha, "Archived simulation")
            shutil.copyfile(BASE / "validation" / file.name, file)
            for item in prior.loc[prior.key.eq(key)].to_dict("records"):
                name = token + "_" + str(item["seed"]) + ".csv"
                shutil.copyfile(BASE / "monte_carlo" / name, MC / name)
                reruns.append(item)
        require(rec["sha"] == core.digest(file), key)
        free.write(VALID / (token + ".json"), dict(inputs=sha, sha=rec["sha"], row=rec["row"]))
        items.append(rec["row"])
        parts.append(pd.read_csv(file, float_precision="round_trip"))
    cheb = {k: (np.array(r["prices"]), np.array(r["iv"]), r["rmse_pp"]) for k, r in fits.items()}
    with patch.object(reprice, "PANEL", HERE):
        cases, q = reprice.mc_surfaces(pd.concat(parts, ignore_index=True), cheb)
    for col in (
        "price_rmse_bp",
        "bias_bp",
        "rms_se_bp",
        "outside_3se",
        "iv_rmse_pp",
        "cheb_fit_pp",
        "mc_fit_pp",
    ):
        np.testing.assert_allclose(cases[col], pd.DataFrame(items)[col], rtol=0, atol=1e-9)
    require(len(cases) == 266 and len(q) == sum(r["quotes"] for r in fits.values()), "Coverage")
    stats = reprice.summarise(cases)
    selection = reprice.selection(cases)
    flagged = [r.market + "/" + r.model for r in cases.itertuples() if r.outside_3se]
    require(
        {(x["key"], x["seed"]) for x in reruns}
        == {(k, i) for k in flagged for i in [SIM.seed, SIM.seed + 1]},
        "Missing rerun",
    )
    for z in reruns:
        frame = pd.read_csv(
            MC / (slug(z["key"]) + "_" + str(z["seed"]) + ".csv"), float_precision="round_trip"
        )
        require(
            len(frame) == z["contracts"] == fits[z["key"]]["quotes"]
            and int(frame.outside_3se.sum()) == z["outside"],
            "Refinement",
        )
        np.testing.assert_array_equal(frame.cheb_price, fits[z["key"]]["prices"])
    pd.DataFrame(reruns, columns=["key", "seed", "contracts", "outside", "max_abs_z"]).sort_values(
        ["key", "seed"]
    ).to_csv(MC / "reruns.csv", index=False)
    for name, z in [("models", stats), ("surfaces", cases), ("quotes", q)]:
        z.to_csv(MC / (name + ".csv"), index=False)
    selection.update(
        simulation=asdict(SIM),
        outliers=q.loc[
            q.outside_3se, ["market", "model", "contract", "optiontype", "error_bp", "se_bp"]
        ].to_dict("records"),
    )
    free.write(MC / "results.json", selection)
    lines = [
        label + " & " + " & ".join(vals) + r"\\"
        for label, vals in reprice.printed_mc(stats).items()
    ]
    (OUT / "tables/mc_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf8")
    hashes = dc.sim.hashes
    signed = hashes(
        [
            fitfile,
            HERE / "quotes.csv",
            HERE / "design.json",
            Path(mc.__file__),
            Path(__file__),
            Path(refine.__file__),
            BASE / "fits.json",
            BASE / "monte_carlo/results.json",
        ]
    )
    free.write(OUT / "simulation_inputs.json", signed)
    free.write(
        OUT / "simulation_record.json",
        dict(
            inputs=signed,
            simulation=asdict(SIM),
            flagged=flagged,
            recalculated=133,
            carried=133,
            outputs=hashes([*MC.glob("*"), *VALID.glob("*"), OUT / "tables/mc_rows.tex"]),
        ),
    )
    print(stats.to_string(index=False), flush=True)
    print(
        "MC winners", selection["same_winner"], "of 38. Refined", len(flagged), "fits.", flush=True
    )


def main(workers, watch):
    require(
        asdict(SIM) == dict(paths=65536, steps_per_year=360, refinement=3, seed=20261218), "Policy"
    )
    for folder in [VALID, MC, DONE, OUT / "tables"]:
        folder.mkdir(exist_ok=True, parents=True)
    keys = [k for k, r in core.read(BASE / "fits.json")["fits"].items() if r["market"] in FUNDS]
    require(len(keys) == 133, "MC scope")
    remaining = set(keys)
    t = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while remaining:
            ready = sorted(k for k in remaining if path("fits", k).is_file())
            if not ready:
                if not watch:
                    break
                sleep(20)
                continue
            todo = [pool.submit(one, k) for k in ready]
            for f in as_completed(todo):
                remaining.remove(f.result())
                if len(remaining) % 10 == 0:
                    print(
                        "MC",
                        133 - len(remaining),
                        "/133",
                        round(perf_counter() - t),
                        "s",
                        flush=True,
                    )
    if not remaining and (OUT / "fits.json").exists():
        join()
    else:
        print("Remaining", len(remaining), "run again after fits are assembled", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--watch", action="store_true")
    a = parser.parse_args()
    main(a.workers, a.watch)
