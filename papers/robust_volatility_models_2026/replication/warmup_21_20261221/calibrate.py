"""Fit all warm-up speeds with the original calibration grids, quotes, weights and two starts."""

from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from enum import Enum
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
from ..calibration_grid_report_20261219 import reprice
from ..calibration_panel_20261217 import study
from . import history as h

core, design = h.core, h.design
HERE = h.HERE
BASE = h.old.HERE
FREE = BASE.parent / "heston_free_panel_20261220"
LOG = HERE / "calibration_run.json"
OUT = HERE / "fits.json"
SECTIONS = ("fits", "sensitivity", "unrestricted")


def roster():
    """Include all 266 fits, Heston without Feller and historically binding GARCH sensitivities."""
    cases = h.old.roster()
    histories = core.read(h.RECORD)
    core.require(
        len(histories["outputs"]) == 266 and not histories["sessions"][-1]["errors"], "Histories"
    )
    before = core.read(BASE / "run_record.json")
    prior = BASE / "fits.json"
    core.require(
        core.digest(prior) == before["outputs_sha256_relative_to_here"]["fits.json"],
        "Archived fits",
    )
    original = core.read(prior)
    core.require(
        original["solver"] == core.SOLVER and original["tolerance_pp"] == design.TOL, "Settings"
    )
    inputs = h.hf.digests(
        [
            prior,
            BASE / "run_record.json",
            h.RECORD,
            Path(__file__),
            Path(h.__file__),
            Path(core.__file__),
            Path(study.__file__),
            Path(design.__file__),
            Path(study.independent.__file__),
            Path(reprice.__file__),
            design.OLD,
            design.HERE / "quotes.csv",
            design.HERE / "design.json",
            h.hf.REPO / "src/stochvolmodels/pricers/chebyshev_pricer.py",
        ]
    )
    other = before["inputs_sha256_relative_to_repository"]
    for k, v in inputs.items():
        if k in other:
            core.require(v == other[k], k)
    jobs = {}
    for key, baseline in original["fits"].items():
        label, model = key.split("/")
        case = cases[label]
        path = h.dest(case, model)
        sha = core.digest(path)
        core.require(histories["outputs"][path.relative_to(h.hf.REPO).as_posix()] == sha, key)
        hist = core.read(path)
        core.require(
            hist["date"] == baseline["date"] == case["date"]
            and hist["end"] < hist["date"]
            and hist["market"] == label
            and hist["model"] == model
            and hist["warmup"] == 21
            and baseline["status"] == "validated"
            and baseline["quotes"] == sum(case["counts"]),
            key,
        )
        jobs["fits", key] = (baseline, hist, sha)
        if model == "Heston":
            jobs["unrestricted", key] = (baseline, hist, sha)
        if model == "GARCH" and hist["moment_usage"] >= study.CAP - 1e-7:
            jobs["sensitivity", key] = (baseline, hist["without_moment_cap"], sha)
    return jobs, inputs


def fit(section, key, baseline, hist, sha):
    label, model = key.split("/")
    source = study.cases()[label]
    # Keep the original 3/2 search box, which uses the archived quadratic theta.
    physical = dict(source["physical"], kappa=hist["speed"])
    if model == "ThreeHalves":
        # The SPX surfaces in the baseline were re-anchored to Risk Lab after design.json.
        # Read its theta from the frozen panel so the exact original upper bound survives.
        physical["theta"] = core.read(h.old.BASE)["fits"][key]["physical"]["theta"]
    if model == "Quadratic":
        physical.update(
            {s: hist["parameters"][s] for s in ("theta", "kappa1", "kappa2", "beta", "epsilon")}
        )
    case = dict(source, physical=physical, source=dict(source["source"], warm_history=sha))
    with patch.dict(study.cases(), {label: case}), patch.object(study, "FREE", key):
        d = study.details(key, section == "unrestricted")
        box = np.array(baseline["bounds"])
        if model == "Quadratic":
            box[1, 2] = min(3.0, physical["kappa2"])
        np.testing.assert_array_equal(box, d["bounds"])
        raw = study.calibrate(key, free=section == "unrestricted")
    core.require(raw["status"] == "validated", (key, raw["attempts"][-1].get("error")))
    if model != "Quadratic":
        raw["physical"] = {"kappa": hist["speed"]}
    priced = reprice.reprice(raw)
    out = reprice.report_record(raw, priced)
    out.update(
        own_speed=hist["speed"],
        history_parameters=hist["parameters"],
        history_end=hist["end"],
        panel_history_sha256=sha,
        shape=priced["shape"],
        width_used=priced["width_used"],
        max_gap_pp=max(out["grid_gap_pp"], out["reference_gap_pp"]),
        section=section,
    )
    confirm(out, section, key, baseline, hist, sha)
    write_result(checkpoint(section, key), out)
    return key


def confirm(r, section, key, baseline, hist, sha):
    m = r["model"]
    core.require(
        r["market"] + "/" + m == key and r["date"] == hist["date"] and r["section"] == section, key
    )
    core.require(
        r["own_speed"] == hist["speed"]
        and r["panel_history_sha256"] == sha
        and r["history_parameters"] == hist["parameters"]
        and r["quotes"] == baseline["quotes"],
        key,
    )
    core.require(
        r["status"] == "validated"
        and r["shape"]
        and not r["reused"]
        and r["max_gap_pp"] < design.TOL
        and r["impose_feller"] == (m == "Heston" and section != "unrestricted"),
        key,
    )
    box = np.asarray(baseline["bounds"])
    if m == "Quadratic":
        box[1, 2] = min(3.0, hist["parameters"]["kappa2"])
    np.testing.assert_array_equal(box, r["bounds"])
    if m == "Quadratic":
        core.require(
            all(r["parameters"][f] == hist["parameters"][f] for f in ("kappa1", "kappa2")), key
        )
    else:
        field = {"Linear": "kappa1", "ThreeHalves": "a"}.get(m, "kappa")
        core.require(r["parameters"][field] == hist["speed"], key)
    core.require(study.restrictions(r, np.array(r["x"]))["parameters"] == r["parameters"], key)


def checkpoint(section, key):
    return HERE / "checkpoints" / section / (key.replace("/", "_") + ".json")


def write_result(path, record):
    """Retry Windows sharing conflicts on atomic replacement of an output."""
    for trial in range(12):
        try:
            design.write_json(path, record)
            return
        except PermissionError:
            if trial == 11:
                raise
            sleep(min(2.0, 0.15 * (trial + 1)))


class Locals(Enum):
    FIT = "fit"
    VERIFY = "verify"


def run_local(local=Locals.FIT, workers=16):
    env = study.environment()
    core.require(set(env["threads"].values()) == {"1"}, "Limit numerical threads to one")
    jobs, inputs = roster()
    record = dict(inputs=inputs, environment=env, sessions=[])
    if LOG.exists():
        record = core.read(LOG)
        producer = Path(__file__).relative_to(h.hf.REPO).as_posix()
        # The first session rejected SPX 3/2 fits before calibration because
        # design.json predates the SPX Risk Lab bounds. Recheck every saved box.
        earlier = "28849de6f89b6f132c31cebde7153b1cca16af600d8fc2423517cf5483308888"
        if record["inputs"][producer] == earlier and inputs[producer] != earlier:
            tmp = LOG.with_suffix(".tmp")
            if tmp.exists():
                saved = core.read(tmp)
                core.require(
                    saved["inputs"] == record["inputs"] and saved["environment"] == env,
                    "Recovery input mismatch",
                )
                record = saved
            record["sessions"][-1]["interrupted"] = (
                "Temporary Windows sharing failure replacing progress manifest"
            )
            record["initial_producer_sha256"] = earlier
            record["inputs"][producer] = inputs[producer]
        core.require(inputs == record["inputs"] and env == record["environment"], "Changed inputs")
    pending = []
    for (section, key), job in jobs.items():
        path = checkpoint(section, key)
        if path.exists():
            confirm(core.read(path), section, key, *job)
        else:
            pending.append((section, key))
    if local == Locals.VERIFY:
        core.require(not pending and record["result_sha256"] == core.digest(OUT), "Missing fits")
    if pending:
        pending.sort(key=lambda z: -jobs[z][0]["optimizer_s"])
        begin = perf_counter()
        session = dict(workers=workers, submitted=len(pending), completed=0, errors={})
        record["sessions"].append(session)
        for section in SECTIONS:
            (HERE / "checkpoints" / section).mkdir(exist_ok=True, parents=True)
        write_result(LOG, record)
        print("Submitting", len(pending), "jobs", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(fit, s, k, *jobs[s, k]): (s, k) for s, k in pending}
            for future in as_completed(futures):
                section, key = futures[future]
                try:
                    result = future.result()
                    core.require(result == key, key)
                    session["completed"] += 1
                    if session["completed"] % 5 == 0 or session["completed"] < 4:
                        print(
                            session["completed"],
                            key,
                            section,
                            round(perf_counter() - begin, 1),
                            flush=True,
                        )
                except Exception as exc:
                    session["errors"][section + "/" + key] = repr(exc)
                    print("FAILED", section, key, repr(exc)[:300], flush=True)
                session["seconds"] = perf_counter() - begin
                if session["completed"] % 10 == 0:
                    try:
                        write_result(LOG, record)
                    except PermissionError:
                        print("Progress write deferred. Individual checkpoints saved.", flush=True)
        write_result(LOG, record)
        core.require(not session["errors"], session["errors"])
    result = {s: {} for s in SECTIONS}
    result.update(solver=core.SOLVER, tolerance_pp=design.TOL, margin=design.MARGIN, inputs=inputs)
    for (s, key), job in jobs.items():
        r = core.read(checkpoint(s, key))
        confirm(r, s, key, *job)
        result[s][key] = r
    core.require(len(result["fits"]) == 266 and len(result["unrestricted"]) == 38, "Panel count")
    if local == Locals.FIT:
        write_result(OUT, result)
        record["result_sha256"] = core.digest(OUT)
        write_result(LOG, record)
    else:
        core.require(result == core.read(OUT), "Combined file mismatch")
    print("Validated", len(jobs), "option fits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=16)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run_local(Locals.VERIFY if args.verify else Locals.FIT, args.workers)
