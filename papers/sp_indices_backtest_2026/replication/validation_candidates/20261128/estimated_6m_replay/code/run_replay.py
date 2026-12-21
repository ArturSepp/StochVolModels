"""Reprice the frozen books on the screened carry/model NKY six-month sensitivity."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def locations(paper):
    rep = paper / "replication"
    paired = rep / "validation_candidates/20261127/stage4/paired_history"
    previous = rep / "validation_candidates/20261128/previous_smile_pilot"
    return rep, paired, previous


def fit(paper, root, workers):
    import numpy as np
    import pandas as pd
    import stage4_books as b

    rep, paired, previous = locations(paper)
    wheel = b.verify_runtime("brc")
    estimates = previous / "results/duplicate_day_estimates.csv"
    quotes = pd.read_csv(estimates, index_col="day")
    assert quotes.index.is_unique and quotes.quote_status.eq("estimated_unverified").all()
    assert (quotes.anchor_date < quotes.index).all()
    assert ((pd.to_datetime(quotes.index) - pd.to_datetime(quotes.anchor_date)).dt.days == quotes.anchor_age_days).all()
    assert quotes.method.eq("carry").equals(quotes.anchor_age_days.le(5))
    assert quotes.method.value_counts().to_dict() == {"market_model": 2891, "carry": 6}
    market = b.CACHE / "market.csv"
    frozen = b.read(rep / "svm_results/run_manifest.json")
    assert b.file_hash(market) == frozen["market_sha256"]
    assert b.file_hash(b.CACHE / "local_closes_lows.csv") == frozen["lows_sha256"]
    cache = root / "market_cache"
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "market.csv"
    with market.open(newline="", encoding="utf-8-sig") as src, path.with_suffix(".tmp").open("w", newline="") as dst:
        rows, writer = csv.reader(src), csv.writer(dst)
        columns = next(rows)
        writer.writerow(columns)
        date_idx = columns.index("date")
        indices = [columns.index(c) for c in b.COLS]
        values = quotes[[f"iv_{k}_pct" for k in b.STRIKES]].T.to_dict("list")
        for row in rows:
            if row[date_idx] in values:
                for col, v in zip(indices, values.pop(row[date_idx]), strict=True):
                    row[col] = str(v)
            writer.writerow(row)
        assert not values
    path.with_suffix(".tmp").replace(path)
    base, candidate = b.market_for(b.BASE), b.market_for(root)
    pd.testing.assert_frame_equal(base.raw.drop(columns=b.COLS), candidate.raw.drop(columns=b.COLS))
    ds = pd.DatetimeIndex(pd.read_csv(rep / "svm_results/coverage.csv").day)
    duplicated = np.logical_or.reduce([
        (base.raw.loc[ds, b.COLS].to_numpy() == base.raw.loc[ds, [f"NKY_{t}_{k}" for k in b.STRIKES]].to_numpy()).all(axis=1)
        for t in (90, 360)
    ])
    assert ds[duplicated].equals(pd.to_datetime(quotes.index))
    pd.testing.assert_frame_equal(base.raw.drop(index=ds[duplicated]), candidate.raw.drop(index=ds[duplicated]))
    x, y = (m.panel.loc[ds, b.COLS] for m in (base, candidate))
    same = (x.eq(y) | (x.isna() & y.isna())).all(axis=1)
    np.testing.assert_array_equal(~same, duplicated)
    np.testing.assert_allclose(y[duplicated].to_numpy(), quotes.filter(like="iv_").to_numpy(), atol=1e-10, rtol=0)
    spec = dict(scenario="estimated_6m", source_market_sha256=frozen["market_sha256"],
                candidate_market_sha256=candidate.cache_hash, estimates_sha256=b.file_hash(estimates),
                pilot_sha256=b.file_hash(previous / "pilot.py"), base_fit_key=frozen["fit_key"],
                base_price_key=frozen["price_key"], maturity_days=180, paths=4096, seed=481,
                forward="frozen 180-day NKY", qualified_six_month="pending", fit_wheel=wheel)
    spec_file = root.parent / "spec.json"
    if spec_file.exists() and b.read(spec_file) != spec:
        raise ValueError("Candidate input identity changed")
    b.write(spec_file, spec)
    key = b.fingerprint([spec, b.file_hash(rep / "svm_brc_fits.py"), "historical_smile_estimate_v1"])
    price = b.pricing_key(key, frozen["lows_sha256"], ds[0], 0, 4096, 481)
    with b.ro(rep / ".svm_work/replay.sqlite3") as src, b.database(root / "checkpoints") as db:
        original = dict(src.execute("select day,data from fits where key=?", (frozen["fit_key"],)))
        done = {v[0] for v in db.execute("select day from fits where key=?", (key,))}
        tasks = []
        for date, identical in same.items():
            day = date.date().isoformat()
            if identical:
                db.execute("insert or ignore into fits values(?,?,?)", (key, day, original[day]))
                mark = src.execute("select data from marks where key=? and day=?", (frozen["price_key"],day)).fetchone()[0]
                db.execute("insert or ignore into marks values(?,?,?)", (price, day, mark))
            elif day not in done:
                row = candidate.panel.loc[date]
                tasks.append((day, row.NKY, row.NKY_180_F, row[b.COLS].to_numpy(float) / 100))
        db.commit()
        print("Refitting", len(tasks), "Nikkei smiles", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (day, result) in enumerate(pool.map(b.fit_task, tasks, chunksize=4), 1):
                bundle = dict(json.loads(original[day]), NKY=result)
                db.execute("insert into fits values(?,?,?)", (key, day, json.dumps(bundle)))
                if i % 100 == 0:
                    db.commit()
                    print("NKY fits", i, "/", len(tasks), flush=True)
        db.commit()
        status = {d:json.loads(v)["NKY"]["status"] for d,v in db.execute("select day,data from fits where key=?", (key,))}
    assert len(status) == len(ds)
    lineage = pd.DataFrame({"date": ds.strftime("%Y-%m-%d"), "same_effective_inputs": same.to_numpy()}).set_index("date")
    lineage = lineage.join(quotes)
    lineage["nky_input_basis"] = lineage.method.fillna("frozen_provisional")
    lineage["nky_estimated"] = lineage.method.notna()
    lineage["quote_status"] = lineage.quote_status.fillna("archived_provisional")
    lineage["nky_fit_status"] = lineage.index.map(status)
    for k, col in zip(b.STRIKES, b.COLS):
        lineage[f"iv_{k}_pct"] = y[col].to_numpy()
    lineage.to_csv(root / "smile_lineage.csv", index_label="date")
    b.write(root / "fit_manifest.json", dict(fit_key=key, price_key=price, days=len(ds), identical=int(same.sum()),
                                            changed=int((~same).sum()), fit_status=lineage.nky_fit_status.value_counts().to_dict()))


def step(args, root):
    rep, paired, previous = locations(args.paper)
    import stage4_books as b
    b.ROOT, b.BASE, b.ALT = root.parent, paired / "baseline", root
    if args.step == "fit":
        return fit(args.paper, root, args.workers)
    # BRC paths and accrual PDE grids run concurrently on the 32 GB desktop.
    workers = min(args.workers, 4 if "brc" in args.step else 5)
    if args.step == "brc":
        return b.brc_replay(root, workers)
    import stage4_accrual as a
    if args.step == "accrual":
        return a.run(root, workers)
    import stage4_recovery as recovery
    if args.step.startswith("recover_"):
        return recovery.run(root, args.step.removeprefix("recover_"), workers)
    import stage4_indices as indices
    indices.run(root)
    from compare_histories import compare
    compare(args.paper, root, paired)


def launch(args, root):
    rep, paired, _ = locations(args.paper)
    runtime = Path(sys.prefix) / "paper-runtime"
    root.mkdir(parents=True, exist_ok=True)
    def run(name, workers):
        wheel = runtime / "sp_indices_dev5" if name in ("fit", "brc") else rep / ".accumulator_work/runtime"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [wheel, runtime / "sp_indices_pinned_deps", rep, paired / "code"])),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMBA_NUM_THREADS="1", MPLCONFIGDIR=str(Path(tempfile.gettempdir()) / "sp_indices_stage3_mpl"),
                   NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir()) / "sp_indices_stage3_numba"))
        print(name, "started", flush=True)
        with (root.parent / (name + ".log")).open("a") as log:
            subprocess.run([sys.executable, "-B", "-u", __file__, "--paper", str(args.paper), "--output",
                            str(args.output), "--step", name, "--workers", str(workers)], env=env, cwd=args.paper,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(name, "complete", flush=True)
    def branch(name, workers):
        run(name, workers)
        run("recover_" + name, workers)
    run("fit", args.workers)
    brc_workers = max(1, args.workers // 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(branch, "brc", brc_workers), pool.submit(branch, "accrual", max(1,args.workers-brc_workers))]
        for task in futures:
            task.result()
    run("compare", 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--step", choices=["fit", "brc", "accrual", "recover_brc", "recover_accrual", "compare"])
    options = parser.parse_args()
    case = options.output / "estimated_6m"
    if options.step:
        step(options, case)
    else:
        launch(options, case)
