"""Reprice and fit the converted GLD/TLT panel with frozen starts and historical coefficients."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .inputs import HERE, REP, FUNDS, require
from ..calibration_panel_20261217 import study
from ..calibration_grid_report_20261219 import reprice
from ..direct_c import panel as dc
from ..unrestricted_quadratic_20261221 import run as free

core = study.core
spx = dc.spx
BASE = REP / "direct_c/results"
OLD_FREE = REP / "unrestricted_quadratic_20261221"
OUT = HERE / "results"
WORK = HERE / "checkpoints"
DESIGN = core.read(HERE / "design.json")
SECTIONS = ("fits", "unrestricted", "sensitivity")
SIX = "free_speeds"


def path(section, key):
    return WORK / section / (key.replace("/", "_") + ".json")


def starts(d, prior):
    out = []
    for run in prior["attempts"][0]["runs"]:
        x = np.asarray(run["initial"], float)
        if d["model"] == dc.NAME:
            y = x.copy()
            floor = spx.lower_c(y[3], d["margin"], y[2])
            y[1] = max(0.0, (x[1] - floor) / (1 - floor / d["bounds"][1][1]))
        else:
            y = study.encode(d, x)
        np.testing.assert_allclose(study.decode(d, y), x, rtol=1e-11, atol=1.0e-11)
        out.append(y)
    require(len(out) == 2, "Expected two starts")
    return out


def solve(section, key, old):
    label, m = key.split("/")
    case = DESIGN[label]
    d = {
        k: old[k]
        for k in (
            "market",
            "asset",
            "date",
            "key",
            "model",
            "physical",
            "bounds",
            "anchor",
            "impose_feller",
        )
    }
    d.update(
        skew_pp=case["skew_pp"],
        skew_class=case["skew_class"],
        source=dict(case["source"], warm_history=old["panel_history_sha256"]),
    )
    if m == dc.NAME:
        d.update(margin=old["margin"], fields=old["fields"])
    with ExitStack() as stack:
        for mod, field, val in [
            (study, "HERE", HERE),
            (reprice, "PANEL", HERE),
            (study, "details", lambda *a, **kw: d),
            (study, "seeds", lambda arg: starts(arg, old)),
        ]:
            stack.enter_context(patch.object(mod, field, val))
        if m == dc.NAME:
            for mod, field, val in [
                (core, "parameters", spx.parameters),
                (core, "fields", lambda _: spx.Q_FIELDS),
                (study, "decode", spx.decode),
            ]:
                stack.enter_context(patch.object(mod, field, val))
        raw = study.calibrate(key, free=section == "unrestricted")
        if raw["status"] != "validated":
            free.write(path(section, key).with_suffix(".failed"), raw)
            raise ValueError((section, key, raw["attempts"][-1].get("error")))
        priced = reprice.reprice(raw)
        r = reprice.report_record(raw, priced)
    for k in (
        "own_speed",
        "history_parameters",
        "history_end",
        "panel_history_sha256",
        "history_sha256",
        "optimizer_coordinate",
    ):
        if k in old:
            r[k] = old[k]
    r.update(
        section=section,
        shape=priced["shape"],
        width_used=priced["width_used"],
        max_gap_pp=max(r["reference_gap_pp"], r["grid_gap_pp"]),
    )
    if m == dc.NAME:
        p = r["parameters"]
        r["stationary"] = spx.metrics(p["a"], p["c"], p["volvol"])
        if r["stationary"]["alpha"] - 2 - r["margin"] <= 1e-7:
            r["active_limits"]["alpha.lower"] = "moment"
        dc.validate3(r)
    return r


def worker(section, key, prior):
    start = perf_counter()
    updated = dict(prior, quotes=sum(DESIGN[prior["market"]]["counts"]))
    if section == SIX:
        with patch.object(study, "HERE", HERE):
            r = free.fit(updated, core.SOLVER)
            r.update(free.reference(updated, r))
            free.validate(updated, r)
            r["contracts"] = free.surface(updated).selected.contract.astype(str).tolist()
            r["sample"] = DESIGN[prior["market"]]["sample"]
            # Pair with the new historical-speed fit only at assembly.
            for k in ("fixed_x", "fixed_rmse_pp", "improvement_pp"):
                r.pop(k)
    else:
        r = solve(section, key, updated)
    require(r["quotes"] == updated["quotes"], "Count")
    free.write(path(section, key), r)
    return dict(
        t=round(perf_counter() - start, 1),
        rmse=round(r["rmse_pp"], 6),
        gap=round(r["reference_gap_pp"], 8),
        shape=r["shape"],
        converged=r.get("converged", True),
    )


def signature():
    paths = [
        HERE / "quotes.csv",
        HERE / "design.json",
        BASE / "fits.json",
        BASE / "historical.csv",
        OLD_FREE / "fits.json",
        Path(__file__),
        Path(study.__file__),
        Path(core.__file__),
        Path(spx.__file__),
        Path(free.__file__),
        Path(reprice.__file__),
        Path(study.independent.__file__),
    ]
    return {p.relative_to(REP).as_posix(): core.digest(p) for p in paths}


def jobs(src):
    tasks = []
    for section in SECTIONS + (SIX,):
        group = src["fits" if section == SIX else section]
        for key, r in group.items():
            if r["market"] not in FUNDS or (section == SIX and r["model"] != "Quadratic"):
                continue
            require(r["history_end"] < r["date"] and r["status"] == "validated", key)
            require(r["attempts"][0]["order"] == 44 and len(r["attempts"][0]["runs"]) == 2, key)
            hist = dc.historical(r["asset"], r["date"], r["model"])
            require(core.digest(hist) == r["panel_history_sha256"], str(hist))
            tasks.append((section, key, r))
    require(len(tasks) == 181, "Missing cases")
    return tasks


def assemble(src, tasks):
    six = core.read(OLD_FREE / "fits.json")
    for sec, key, prior in tasks:
        if sec == SIX:
            continue
        r = core.read(path(sec, key))
        require(r["status"] == "validated" and r["shape"] and r["max_gap_pp"] <= 0.005, (sec, key))
        require(r["physical"] == prior["physical"] and r["bounds"] == prior["bounds"], key)
        src[sec][key] = r
    for sec, key, prior in tasks:
        if sec != SIX:
            continue
        r = core.read(path(sec, key))
        fixed = src["fits"][key]
        r.update(
            fixed_x=free.extend(fixed, fixed["x"]),
            fixed_rmse_pp=fixed["rmse_pp"],
            improvement_pp=fixed["rmse_pp"] - r["rmse_pp"],
        )
        six["fits"][key] = r
    src["inputs"] = signature()
    free.write(OUT / "fits.json", src)
    shutil.copyfile(BASE / "historical.csv", OUT / "historical.csv")
    free.write(
        OUT / "unrestricted_quadratic.json",
        dict(
            fits=six["fits"],
            solver=src["solver"],
            fields=free.FIELDS,
            margin=free.MARGIN,
            inputs=src["inputs"],
        ),
    )
    print("Merged updated estimates with unchanged SPX and BTC", flush=True)


def main(workers):
    src = core.read(BASE / "fits.json")
    require(
        src["solver"] == core.SOLVER and src["margin"] == study.MARGIN and study.TOL == 0.005,
        "Settings",
    )
    require(set(study.environment()["threads"].values()) == {"1"}, "Thread limits")
    for folder in [OUT, *[WORK / k for k in SECTIONS + (SIX,)]]:
        folder.mkdir(parents=True, exist_ok=True)
    info = WORK / "source.json"
    if info.exists():
        require(core.read(info) == signature(), "Input hash changed")
    else:
        info.write_text(json.dumps(signature(), indent=2), encoding="utf8")
    todo = jobs(src)
    remaining = [v for v in todo if not path(*v[:2]).exists()]
    remaining.sort(key=lambda x: -(x[2]["optimizer_s"] * (3 if x[0] == SIX else 1)))
    print("W3", len(todo), "jobs,", len(remaining), "pending", flush=True)
    t = perf_counter()
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(worker, *v): v[:2] for v in remaining}
        for i, f in enumerate(as_completed(pending), 1):
            try:
                print(i, round(perf_counter() - t), *pending[f], f.result(), flush=True)
            except Exception as exc:
                print("FAILED", pending[f], repr(exc), flush=True)
                errors.append(f)
                if len(errors) == 1:
                    import traceback

                    traceback.print_exc()
    if errors:
        errors[0].result()
    require(core.read(info) == signature(), "Input change")
    assemble(src, todo)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=13)
    main(p.parse_args().workers)
