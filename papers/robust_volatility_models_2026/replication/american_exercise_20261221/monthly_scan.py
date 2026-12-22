"""W2. Reapply the unchanged monthly skew scan after converting ETF midpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from time import perf_counter

import numpy as np
import pandas as pd

from . import convert as cv
from .inputs import HERE, snapshot, require
from ..skew_panel_20261220 import scan

OUT = HERE / "monthly"
SYMBOLS = {"GLD": "GVZ", "TLT": "VXTLT"}


def one(task):
    asset, index, date, slope = task
    day = str(date.date())
    loc = OUT / "observations" / (asset + "_" + day + ".json")
    if loc.is_file():
        return json.loads(loc.read_text())
    folder = OUT / "treasury" / (asset + "_" + day)
    folder.mkdir(exist_ok=True, parents=True)
    try:
        raw, path, _ = snapshot(asset, day, monthly=True)
    except FileNotFoundError:
        raw = pd.DataFrame()
        path = ""
    if raw.empty:
        obs = scan.observe(asset, index, date, slope, raw, 0.03)
        require(obs["reason"] == "No quote on date", "Unexpected missing month")
        audit = []
    else:
        original = dict(tuple(raw.groupby("ttm")))
        audit = []
        q = {}

        def get(t):
            if t not in q:
                f = folder / (str(original[t].expiry.iloc[0].date()) + ".parquet")
                record = f.with_suffix(".json")
                if f.is_file() and record.is_file():
                    x = pd.read_parquet(f)
                    z = json.loads(record.read_text())
                else:
                    try:
                        x, z, _, _ = cv.convert_slice(original[t], asset, day)
                    except ValueError as exc:
                        if "No paired spot" not in str(exc):
                            raise
                        x = raw.iloc[:0].copy()
                        z = dict(
                            asset=asset,
                            date=day,
                            expiry=str(original[t].expiry.iloc[0].date()),
                            reason=str(exc),
                        )
                    x.to_parquet(f, index=False)
                    record.write_text(json.dumps(z, default=lambda a: a.item()), encoding="utf8")
                q[t] = x
                audit.append(dict(**z, source=path))
            return q[t]

        try:
            chosen = cv.choose(raw, False, get)
        except ValueError as e:
            if "No eligible" not in str(e):
                raise
            chosen = []
        pieces = [v for v in q.values() if len(v)]
        frame = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
        obs = scan.observe(asset, index, date, slope, frame, 0.03)
        require((obs["class"] != "unavailable") == bool(chosen), f"{asset} {day} {obs}")
        if chosen:
            chosen_quotes = cv.select_quotes(q, chosen, False)
            require(obs["quotes"] == len(chosen_quotes), "Count")
            np.testing.assert_allclose(
                [obs[f"days{j}"] for j in range(1, 5)], np.array(chosen) * 365, rtol=0, atol=1e-10
            )
            chosen_quotes.to_parquet(folder / "selected.parquet", index=False)
        for v in audit:
            v["selected"] = v.get("ttm") in chosen
    result = dict(observation=obs, expiries=audit)
    tmp = loc.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False, default=lambda a: a.item()), encoding="utf8")
    tmp.replace(loc)
    return result


def counts(g):
    z = g.loc[g["class"].ne("unavailable") & g.beta.notna() & g.skew_class.notna()]
    a = z.beta.gt(0)
    b = z.skew_class.eq("positive")
    return dict(
        months=len(z),
        positive_beta=int(a.sum()),
        positive_skew=int(b.sum()),
        both=int((a & b).sum()),
        band=int((b & z.low.gt(0)).sum()),
        negative=int((z.skew_class.eq("negative") & z.high.lt(0)).sum()),
    )


def main(workers):
    (OUT / "observations").mkdir(exist_ok=True, parents=True)
    tasks = [
        (asset, index, dt, r)
        for asset, index in SYMBOLS.items()
        for dt, r in scan.dates(index).iterrows()
    ]
    require(len(tasks) == 260, "Calendar")
    jobs = tasks[::2] + tasks[1::2]
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, t): t for t in jobs}
        out = []
        errors = []
        for i, f in enumerate(as_completed(futures), 1):
            try:
                out.append(f.result())
            except Exception as e:
                print("FAILED", futures[f][:3], repr(e), flush=True)
                errors.append(f)
            if i % 10 == 0:
                print("W2", i, "/260", int(perf_counter() - t0), "s", flush=True)
        if errors:
            errors[0].result()
    df = pd.DataFrame([a["observation"] for a in out]).sort_values(["symbol", "date"])
    pd.DataFrame([z for r in out for z in r["expiries"]]).sort_values(
        ["asset", "date", "expiry"]
    ).to_csv(OUT / "slices.csv", index=False)
    rows = []
    for asset in SYMBOLS:
        old = pd.read_csv(scan.OUT / (asset + "_3pp.csv"), float_precision="round_trip")
        new = df[df.symbol == asset].reset_index(drop=True)
        require(
            new.date.equals(old.date) and new.slope_label.equals(old.slope_label), "Date change"
        )
        np.testing.assert_allclose(
            new[["beta", "low", "high"]],
            old[["beta", "low", "high"]],
            atol=1e-13,
            rtol=0,
            equal_nan=True,
        )
        new.to_csv(OUT / (asset + "_3pp.csv"), index=False)
        for version, g in (("old", old), ("new", new)):
            for year in ["all", "2019", "2023", "2024", "2025"]:
                z = g if year == "all" else g[g.date.str.startswith(year)]
                rows.append(dict(asset=asset, sample=year, version=version, **counts(z)))
        old.merge(new, on="date", suffixes=("_old", "_new"), validate="one_to_one").to_csv(
            OUT / (asset + "_comparison.csv"), index=False
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    main(p.parse_args().workers)
