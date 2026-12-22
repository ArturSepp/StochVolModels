"""Extend the seven historical filters to the full, frozen 38-surface panel."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..calibration_own_speeds_20261220 import calibrate as examples
from ..calibration_panel_20261217 import design, study
from ..historical_filter_all_models_20261220 import filter_models as hf
from ..one_factor_sv import study as core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = examples.BASE
MODELS = examples.MODELS
HIST = HERE / "histories"
MANIFEST = HERE / "historical_run.json"
PANEL_SHA = "67c002a4d2894034ef7dfafca3fd64b4db2594fe0f8dda65f1cf9e0bee3e1d4d"


def roster():
    """Match on actual market labels and dates, including the December 2022 BTC exception."""
    core.require(core.digest(BASE) == PANEL_SHA, "Shared panel changed")
    rows = {k: d for k, d in study.cases().items() if not d["excluded"]}
    core.require(len(rows) == 38 and sum(sum(d["counts"]) for d in rows.values()) == 2665,
                 "Panel counts")
    core.require(tuple(MODELS) == hf.MODELS, "Specification order")
    return rows


def reference(label, case):
    asset, date = case["asset"].lower(), case["date"]
    if asset == "spx":
        return hf.risklab.HERE / "spx" / date / "history.json"
    if case["sample"] == "panel":
        return hf.risklab.PANEL / asset / date / "history.json"
    if label == "BTC Nov":
        return ROOT / "calibration_btc_positive_20261216/results.json"
    if label in examples.EXAMPLES:
        return hf.REFS[asset]
    return hf.physical.OUT / (asset + "_physical.json")


def output(case, model):
    return HIST / case["asset"].lower() / case["date"] / model / "history.json"


def samples(cases):
    """Assemble each series once and apply the frozen cutoffs before launching threads."""
    frames = {}
    old = core.read(BASE)["fits"]
    data = {}
    for label, case in cases.items():
        asset = case["asset"].lower()
        ref = core.read(reference(label, case))
        ref = ref.get("history", ref)
        key = ref["case"]
        if key not in frames:
            frame, hashes = hf.risklab.read_history(key)
            if asset == "spx":
                rv, info = hf.risklab.spy_rv()
                frame = frame.assign(rv=rv.reindex(frame.index))
                hashes[hf.risklab.RV_FILE.name] = info["sha256"]
            frames[key] = frame, hashes
        frame, hashes = frames[key]
        cutoff = pd.Timestamp(case["date"])
        if asset == "btc":
            cutoff = cutoff.tz_localize("UTC") + pd.Timedelta(hours=8)
        full = frame.loc[:cutoff]
        pre = full.iloc[:-1]
        mean = float(pre.ret.mean())
        meta = dict(case=key, date=case["date"], start=str(pre.index[0].date()),
                    end=str(pre.index[-1].date()), n=len(pre), rv_n=int(pre.rv.count()),
                    index_n=int(pre.iv_index.count()), hashes=hashes, mean_return=mean,
                    index=float(full.iv_index.iloc[-1]))
        core.require(full.index[-1] == cutoff and meta["end"] < meta["date"], label)
        core.require(all(ref[k] == v for k, v in meta.items()), label)
        for m in MODELS:
            h = old[label+"/"+m]["physical"]
            core.require(all(h[k] == ref["parameters"][k] for k in h if k != "kappa"), label)
            core.require(h["kappa"] == h["kappa1"]+h["theta"]*h["kappa2"], label)
        arrays = ((full.ret-mean).to_numpy(), np.log(full.rv.to_numpy()),
                  np.log(full.iv_index.to_numpy()))
        data[label] = meta, arrays, float(pre.iv_index.median()), ref, pre.index
    return data


def fingerprints(cases):
    paths = [Path(__file__), BASE, Path(hf.__file__), hf.HERE / "run_record.json",
             design.HERE / "design.json", design.HERE / "quotes.csv"]
    paths += [reference(k, d) for k, d in cases.items()]
    return hf.inputs() | hf.digests(paths)


def checked(r, case, sample, model):
    meta, _, _, ref, _ = sample
    core.require(all(r[k] == v for k, v in meta.items()), case["date"])
    core.require(r["model"] == model and len(r["runs"]) == 2 and
                 all(v["success"] for v in r["runs"]), model)
    h = ref["parameters"]
    k = h["kappa1"]+h["kappa2"]*h["theta"]
    core.require(abs(r["shared_speed"]-k) < 1e-12 and r["speed"] > 0., model)
    if model == "Quadratic":
        core.require(r["K1"]["passed"] and abs(r["speed"]-k) < 1e-10, case["date"])
    np.testing.assert_allclose(r["mean_score"], -min(v["mean_nll"] for v in r["runs"]),
                               rtol=0., atol=1e-12)


def estimate(label, case, sample, model, sources):
    path = output(case, model)
    if path.is_file():
        r = core.read(path)
        checked(r, case, sample, model)
        return r
    if label in examples.EXAMPLES:
        source = hf.HERE / examples.EXAMPLES[label] / case["date"] / model / "history.json"
        name = source.relative_to(hf.REPO).as_posix()
        core.require(sources[name] == core.digest(source), name)
        r = core.read(source)
        r["source_history"] = name
    else:
        r = hf.fit_history(case["asset"].lower(), MODELS.index(model), sample)
        h = sample[3]["parameters"]
        r["shared_speed"] = h["kappa1"]+h["kappa2"]*h["theta"]
    r["market"] = label
    r["reference_sha256"] = core.digest(reference(label, case))
    checked(r, case, sample, model)
    path.parent.mkdir(parents=True, exist_ok=True)
    design.write_json(path, r)
    return r


class Locals(Enum):
    FIT = auto()


def run_local(local=Locals.FIT, workers=7):
    if local != Locals.FIT:
        raise ValueError(local)
    start = perf_counter()
    cases = roster()
    inputs = fingerprints(cases)
    sources = core.read(hf.HERE / "run_record.json")["outputs"]
    data = samples(cases)
    record = dict(inputs=inputs, sessions=[], environment=study.environment())
    if MANIFEST.exists():
        record = core.read(MANIFEST)
        core.require(inputs == record["inputs"], "Frozen history inputs changed")
    session = dict(workers=workers, already_present=len(list(HIST.rglob("history.json"))))
    record["sessions"].append(session)
    design.write_json(MANIFEST, record)
    record["projection_check"] = hf.projection_check()
    errors = {}
    records = {}
    order = ["ThreeHalves", "Gaussian", "Heston", "Linear", "GARCH", "ExpOU", "Quadratic"]
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(estimate, k, case, data[k], m, sources): k+"/"+m
                for m in order for k, case in cases.items()}
        for task in as_completed(jobs):
            key = jobs[task]
            try:
                r = task.result()
            except Exception as exc:
                errors[key] = repr(exc)
                print("FAILED", key, repr(exc), flush=True)
                continue
            records[key] = r
            if len(records) % 10 == 0:
                print("HISTORIES", len(records), key, flush=True)
    session.update(seconds=perf_counter()-start, errors=errors)
    record["outputs"] = hf.digests(HIST.rglob("history.json"))
    record["count"] = len(records)
    record["reused"] = sum("source_history" in r for r in records.values())
    design.write_json(MANIFEST, record)
    print("Completed", len(records), "errors", list(errors), flush=True)
    core.require(len(records) == len(record["outputs"]) == 266 and not errors, errors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=7)
    run_local(**vars(cli.parse_args()))
