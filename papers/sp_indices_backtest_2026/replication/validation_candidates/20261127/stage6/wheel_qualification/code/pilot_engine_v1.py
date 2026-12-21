"""Checkpointed installed-wheel replay of the bounded Stage 3 pricing fixtures."""
import argparse
import hashlib
import json
import os
import sys
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd


DEFAULT_DATES = ("2010-10-29", "2020-01-31", "2020-03-31", "2024-05-31", "2026-09-30")
VINTAGE = "2020-01-31"
MARK = "2020-03-31"
STAGES = Path("validation_candidates/20261127")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=lambda x: x.item()).encode()


def key(value):
    return hashlib.sha256(pack(value)).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def read(path):
    return json.loads(path.read_bytes())


def demand(test, message):
    if not test:
        raise ValueError(message)


def pinned(paper):
    versions = {}
    for line in (paper / "desktop_handoff/replay-requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, version = line.split("==")
            demand(metadata.version(name) == version, f"Dependency mismatch for {name}")
            versions[name] = version
    return versions


def locked_marks(module, issue, mark_input, leg, closes):
    from accumulator_events import Schedule, mark
    from stochvolmodels.products.accumulator import AccumulatorState

    results = {}
    date = pd.Timestamp(mark_input["day"])
    first = pd.Timestamp(issue["day"])
    fits = module.fits_for(mark_input, leg)
    market = SimpleNamespace(panel=pd.DataFrame([mark_input["row"]], index=[date]))
    for name in ("SPX", "SX5E", "NKY"):
        cal = issue["schedules"][name]
        pays, indices = np.unique(cal["payments"], return_inverse=True)
        schedule = Schedule(first, pd.DatetimeIndex(cal["fixings"]), pd.DatetimeIndex(pays), indices)
        coverage = mark_input["coverage"][name].copy()
        coverage["inputs_ok"] = fits[name]["status"] == "ok" and all(
            coverage[k] for k in ("spot_ok","forwards_ok","discount_ok","quanto_ok"))
        cov = pd.DataFrame([coverage], index=pd.MultiIndex.from_tuples([(date, name)]))
        for side, (terms, _, _) in module.accrual_terms(issue, issue["baseline_fits"], name).items():
            strike = issue["frozen_accrual"][name][side]["strike_ratio"]
            fix = schedule.fixings[schedule.fixings <= date]
            state, _ = AccumulatorState.at_issue(terms, issue["day"]).advance(
                terms, asof=mark_input["day"], elapsed=(date-first).days / 365,
                closes=closes[name+"_PX_LAST"].reindex(fix).to_numpy(), strike_ratio=strike)
            values = mark(schedule, terms, state, strike, market, {date: fits}, cov)
            results[name+"_"+side] = dict(
                **{k: None if pd.isna(v) else v for k,v in values.items()},
                stopped=bool(state.stopped), history_complete=bool(state.history_complete),
                issue=issue["day"], locked_strike=strike, issue_basis="frozen_original_terms")
    return results


def group_hash(path):
    with np.load(path, allow_pickle=False) as z:
        return key({k: [z[k].dtype.str, list(z[k].shape), hashlib.sha256(
            np.ascontiguousarray(z[k]).tobytes()).hexdigest()] for k in sorted(z.files)})


def validate(out):
    manifest = read(out/"manifest.json")
    for name, expected in manifest["outputs"].items():
        demand(sha(out/name) == expected, f"Changed final output {name}")
    for item in manifest["checkpoints"]:
        cp = read(Path(manifest["work"])/item["key"][:2]/(item["key"]+".json"))
        demand(key(cp["identity"]) == item["key"] and key(cp["payload"]) == item["payload_hash"]
               == cp["payload_hash"], f"Changed checkpoint {item['key']}")
    return manifest


def run(args):
    rep = args.rep.resolve()
    out = args.results.resolve()
    source = rep/STAGES/"stage3/baseline_90d_pilot"
    stage4 = rep/STAGES/"stage4/paired_history"
    sys.path.extend([str(rep), str(source/"code")])
    import stage3_paired_pilot as module
    from accumulator_inputs import verify_wheel
    import stochvolmodels

    demand(Path(stochvolmodels.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
           "SVM did not load from the selected environment")
    wheel = verify_wheel(args.wheel.resolve(), installed=True)
    manifest = read(source/"inputs_manifest.json")
    flags = stage4/"paired_reconstruction_flags.csv"
    s4 = read(stage4/"manifest.json")
    demand(sha(flags) == s4["files"][flags.name] and s4["qualified_nky_dates"] == 0, "Stage 4 flag or gate changed")
    demand(sha(source/"code/stage3_paired_pilot.py") == manifest["code_sha256"], "Stage 3 engine changed")
    native = rep/".market_cache/local_closes_lows.csv"
    demand(sha(native) == manifest["closes"], "Native fixing history changed")
    demand(sha(rep/".market_cache/market.csv") == manifest["market"], "Market archive changed")
    codes = {name: sha(rep/name) for name in ("accumulator_events.py","accumulator_inputs.py",
             "svm_brc_inputs.py","svm_brc_fits.py","svm_brc_ledger.py","run_local.py")}
    identity = dict(wheel=wheel, dependencies=pinned(rep.parent), python=sys.version.split()[0],
                    pilot_sha256=sha(Path(__file__)), paper_code=codes, inputs_manifest=sha(source/"inputs_manifest.json"),
                    engine_sha256=manifest["code_sha256"], flags_sha256=sha(flags), native_sha256=sha(native),
                    market_sha256=manifest["market"], fit_key=manifest["fit_key"], seed=module.SEED, paths=module.PATHS)
    dates = sorted(set(args.date or DEFAULT_DATES))
    sides = ["brc","accrual"] if args.engine=="both" else [args.engine]
    legs = module.LEGS if args.leg=="both" else [args.leg]
    inputs = {}
    for day in sorted(set(dates) | {VINTAGE}):
        f = source/"inputs"/(day+".json")
        demand(day in manifest["inputs"] and sha(f)==manifest["inputs"][day], f"Fixture mismatch {day}")
        inputs[day] = read(f)
    spec = dict(identity=identity, dates=dates, sides=sides, legs=list(legs))
    if out.exists() and any(out.iterdir()):
        demand((out/"manifest.json").is_file() and read(out/"manifest.json")["spec"] == spec,
               "Use a separate results directory for each run identity")
    history_flags = pd.read_csv(flags,dtype=str,keep_default_na=False)
    chosen = history_flags[history_flags.date.isin(dates)]
    demand(set(chosen.date)==set(dates),"Missing dated flags")
    native_frame = pd.read_csv(native, index_col="date", parse_dates=["date"])
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    rows, checkpoints = [], []
    hits = 0
    for day in dates:
        for side in sides:
            for leg in legs:
                task = dict(**identity, day=day, engine=side, leg=leg, fixture=manifest["inputs"][day],
                            locked_fixture=manifest["inputs"][VINTAGE] if side=="accrual" and day==MARK else None)
                ticket = key(task)
                cp = work/ticket[:2]/(ticket+".json")
                if cp.exists():
                    record=read(cp)
                    demand(record["identity"]==task and key(record["payload"])==record["payload_hash"], f"Corrupt checkpoint {cp}")
                    hits+=1
                else:
                    payload={}
                    if side=="brc":
                        with TemporaryDirectory(dir=work) as tmp:
                            payload["issue"]=module.brc_prices(inputs[day],leg,Path(tmp))
                            groups={f.stem:group_hash(f) for f in Path(tmp).glob("*.npz")}
                            for stem, fingerprint in groups.items():
                                demand(group_hash(source/"groups"/(stem+".npz"))==fingerprint,
                                       f"Frozen BRC group arrays differ for {stem}")
                            payload["groups"]=groups
                    else:
                        payload["issue"]=module.accrual_prices(inputs[day],leg)
                        if day==MARK:
                            payload["locked_mark"]=locked_marks(module,inputs[VINTAGE],inputs[day],leg,native_frame)
                    record=dict(identity=task,payload=payload,payload_hash=key(payload))
                    save(cp,pack(record))
                checkpoints.append(dict(key=ticket,payload_hash=record["payload_hash"]))
                for kind, values in record["payload"].items():
                    if kind=="groups":
                        continue
                    for contract, result in sorted(values.items()):
                        rows.append(dict(date=day,engine=side,scenario=leg,kind=kind,contract=contract,
                                         input_sha256=task["fixture"],checkpoint=ticket,**result))
                print(day, side, leg, flush=True)
    frame=pd.DataFrame(rows)
    save(out/"prices.csv",frame.to_csv(index=False,lineterminator="\n").encode())
    save(out/"history_flags.csv",chosen.to_csv(index=False,lineterminator="\n").encode())
    final=dict(spec=spec,work=str(work),checkpoints=checkpoints,outputs={
        name:sha(out/name) for name in ("prices.csv","history_flags.csv")},new=len(checkpoints)-hits,reused=hits)
    save(out/"manifest.json",pack(final))
    validate(out)
    print(f"{len(rows)} prices, {final['new']} computed, {hits} reused",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep",type=Path,required=True)
    parser.add_argument("--wheel",type=Path)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--date",action="append")
    parser.add_argument("--engine",choices=("both","brc","accrual"),default="both")
    parser.add_argument("--leg",choices=("both","baseline","substitution"),default="both")
    parser.add_argument("--validate",action="store_true")
    args=parser.parse_args()
    if args.validate:
        validate(args.results)
        print("Output and checkpoint hashes verified.")
    else:
        run(args)
