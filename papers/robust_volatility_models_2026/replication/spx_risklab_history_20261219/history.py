"""Refit the SPX historical model with the Chicago Booth Risk Lab realised variance of SPY.

Run from the repository root with ``src`` on ``PYTHONPATH``::

    $study = 'papers.robust_volatility_models_2026.replication.spx_risklab_history_20261219'
    & $py -B -m "$study.history" reproduce   # refit 2024-03-28 on the inputs of record
    & $py -B -m "$study.history" fit         # SPY realised variance, nine dates
    & $py -B -m "$study.history" record      # run_record.json: versions, timings and hashes

Only the realised-variance column of the SPX frame changes. The SPX returns and the VIX stay
as they are, because the VIX and the SPXW options are written on the index.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..cross_asset_physical_pricing_20261124.panel_inputs import PANEL, read_history, save
from ..cross_asset_physical_pricing_20261124.physical import DT, fit_history, sha
from ..spx_physical_pricing_20261124.physical import BBG, filter_path, vix_map
from ..spx_physical_pricing_20261124.physical import OUT as SPX

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RV_FILE = HERE / "inputs" / "spy_risklab.txt"
TICKER, PERMNO = "SPY", "84398"
SPY_SHA = "01a599e7a9d8e2314ad25fbc14c42cddf0d66da68411ea5c6ee9dc4d78be49e1"
FINAL, START, CUTOFF = "2026-07-15", "2003-09-22", "2026-07-14"
CHECK_DATE, TOL = "2024-03-28", 1e-6
COLUMNS = (
    "theta",
    "kappa1",
    "kappa2",
    "beta",
    "epsilon",
    "half_life",
    "spot",
    "historical_CQ",
    "log_RV_offset",
    "log_RV_noise",
    "rv_n",
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, data)


def panel_dates() -> list[str]:
    """The eight quarterly SPX dates of the panel and the July 2026 valuation date."""
    dates = [e["dates"]["spx"] for e in read(PANEL / "dates.json") if "spx" in e["dates"]]
    assert len(dates) == 8 and dates == sorted(dates) and dates[-1] < FINAL
    return dates + [FINAL]


def spy_rv() -> tuple[pd.Series, dict]:
    """Read the SPY series exactly as ``physical.source`` reads the GLD and TLT files."""
    digest = sha(RV_FILE)
    if digest != SPY_SHA:
        raise ValueError("Expected the frozen Risk Lab SPY file through 2026-10-09")
    header = RV_FILE.read_text().splitlines()[:6]
    assert header[:2] == [TICKER, PERMNO], f"Risk Lab header does not name SPY: {header}"
    raw = pd.read_csv(RV_FILE, sep=r"\s+", skiprows=6, header=None)
    assert len(raw) == int(header[3]) and raw[0].eq(int(PERMNO)).all()
    dates = pd.DatetimeIndex(pd.to_datetime(raw[1].astype(str), format="%Y%m%d"))
    assert dates.is_unique and dates.is_monotonic_increasing
    assert dates[0] == pd.Timestamp(header[4]) and dates[-1] == pd.Timestamp(header[5])
    # The provider's public schema indexes five-minute trade RV at zero-based column 5.
    ann_vol = pd.Series(raw[5].to_numpy(), index=dates)
    rv = ann_vol.where(ann_vol > 1e-6).pow(2) * DT
    meta = dict(
        file=RV_FILE.name,
        sha256=digest,
        header=header,
        rows=len(raw),
        fields=int(raw.shape[1]),
        first=str(dates[0].date()),
        last=str(dates[-1].date()),
        values_at_or_below_1e_minus_6=int((ann_vol <= 1e-6).sum()),
    )
    return rv, meta


def coverage(frame: pd.DataFrame, rv: pd.Series) -> dict:
    """SPY values on the 5,738 SPX sessions from 2003-09-22 to 2026-07-14."""
    window = frame.loc[START:CUTOFF]
    assert len(window) == 5738 and str(window.index[-1].date()) == CUTOFF
    have = window.rv.notna()
    gaps = window.index[~have]
    years = range(window.index[0].year, window.index[-1].year + 1)
    by_year = {str(y): int((gaps.year == y).sum()) for y in years}
    spy = rv.loc[START:CUTOFF]
    extra = spy.index.difference(window.index)
    return dict(
        sessions=len(window),
        with_value=int(have.sum()),
        without_value=int((~have).sum()),
        without_value_by_year={k: v for k, v in by_year.items() if v},
        dates_without_value=[str(d.date()) for d in gaps],
        spy_rows_in_window=len(spy),
        spy_dates_not_spx_sessions=[str(d.date()) for d in extra],
    )


def reproduce() -> None:
    """Refit 2024-03-28 on the inputs of record and compare with the stored record."""
    frame, hashes = read_history("spx")
    baseline = PANEL / "spx" / CHECK_DATE / "history.json"
    stored = read(baseline)
    assert stored["hashes"] == hashes
    start = time.perf_counter()
    record = fit_history("spx", frame.loc[:CHECK_DATE], hashes)
    seconds = time.perf_counter() - start
    rows, rel, zero = {}, 0.0, 0.0
    for key, old in stored["parameters"].items():
        new = float(record["parameters"][key])
        gap = abs(new - old)
        rows[key] = dict(
            stored=old, refit=new, abs_diff=gap, rel_diff=gap / abs(old) if old else None
        )
        if old:
            rel = max(rel, gap / abs(old))
        else:
            zero = max(zero, gap)
    runs = [
        dict(stored=a["mean_nll"], refit=float(b["mean_nll"]), success=b["success"])
        for a, b in zip(stored["runs"], record["runs"])
    ]
    passed = rel <= TOL and zero <= TOL
    write(
        HERE / "reproduction.json",
        dict(
            date=CHECK_DATE,
            stored=baseline.relative_to(ROOT).as_posix(),
            tolerance=TOL,
            max_rel_diff=rel,
            max_abs_diff_zero_parameters=zero,
            passed=passed,
            spot=dict(stored=stored["spot"], refit=record["spot"]),
            runs=runs,
            parameters=rows,
            seconds=seconds,
        ),
    )
    print("Baseline maximum relative difference", rel, "zero-valued parameters", zero, flush=True)
    if not passed:
        raise SystemExit("Baseline replay exceeded tolerance")


def summary(p: dict, spot: float, rv_n: int) -> dict:
    row = {k: float(p[k]) for k in COLUMNS if k in p}
    row["half_life"] = float(252 * np.log(2) / (p["kappa1"] + p["kappa2"] * p["theta"]))
    row["spot"], row["rv_n"] = float(spot), int(rv_n)
    return {k: row[k] for k in COLUMNS}


def old_vector(date: str, base: pd.DataFrame) -> dict:
    """Stored vectors: quarterly history files, and physical.json for the July date."""
    if date != FINAL:
        h = read(PANEL / "spx" / date / "history.json")
        return summary(h["parameters"], h["spot"], h["rv_n"])
    phys = read(SPX / "physical.json")
    spot = read(SPX / "filtered_pricing.json")["parameters"]["sigma0"]
    # physical.json stores the state through the preceding close; recompute the closing
    # state with its parameters and confirm the stored filtered-pricing value.
    p = phys["parameters"]
    x = min((r for r in phys["optimizer_runs"] if r["success"]), key=lambda r: r["mean_nll"])["x"]
    y, h = vix_map(p, p["historical_CQ"])
    z, w = np.polynomial.hermite.hermgauss(7)
    path, ok = filter_path(
        (base.ret - phys["ret_mean"]).to_numpy(),
        np.log(base.rv.to_numpy()),
        np.log(base.iv_index.to_numpy()),
        np.array(x),
        y,
        h,
        z * np.sqrt(2),
        w / np.sqrt(np.pi),
    )
    assert ok and str(base.index[-1].date()) == FINAL
    np.testing.assert_allclose(np.exp(path[-2, 0]), phys["last_filtered_median"], rtol=1e-10)
    np.testing.assert_allclose(np.exp(path[-1, 0]), spot, rtol=1e-10)
    return summary(p, spot, phys["rv_n"])


def fit() -> None:
    """Refit all nine histories after a successful baseline replay."""
    if not read(HERE / "reproduction.json")["passed"]:
        raise ValueError("Run and pass the baseline reproduction first")
    base, hashes = read_history("spx")
    rv, meta = spy_rv()
    frame = base.assign(rv=rv.reindex(base.index))
    hashes = hashes | {RV_FILE.name: meta["sha256"]}
    k1 = coverage(frame, rv)
    print(
        "SPY coverage",
        k1["with_value"],
        "of",
        k1["sessions"],
        k1["without_value_by_year"],
        flush=True,
    )
    k2, rows = [], []
    for date in panel_dates():
        sample = frame.loc[:date]
        assert str(sample.index[-1].date()) == date
        start = time.perf_counter()
        record = fit_history("spx", sample, hashes)
        seconds = time.perf_counter() - start
        assert record["end"] < date and np.isfinite(record["spot"])
        write(HERE / "spx" / date / "history.json", record)
        k2.append(
            dict(
                date=date,
                converged=[r["success"] for r in record["runs"]],
                mean_nll=[float(r["mean_nll"]) for r in record["runs"]],
                messages=[str(r["message"]) for r in record["runs"]],
                seconds=seconds,
            )
        )
        old = old_vector(date, base)
        new = summary(record["parameters"], record["spot"], record["rv_n"])
        rows.append(
            {"date": date}
            | {f"{k}_old": old[k] for k in COLUMNS}
            | {f"{k}_new": new[k] for k in COLUMNS}
        )
        print(date, "converged", k2[-1]["converged"], "seconds", round(seconds, 1), flush=True)
    pd.DataFrame(rows).to_csv(
        HERE / "comparison.csv", index=False, float_format="%.10g", lineterminator="\n"
    )
    write(
        HERE / "checks.json",
        dict(
            W1=meta,
            K1=k1,
            K2=dict(all_converged=all(all(r["converged"]) for r in k2), dates=k2),
        ),
    )


def version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def record() -> None:
    """run_record.json: package versions, timings and the hashes of script, inputs and outputs."""
    checks, repro = read(HERE / "checks.json"), read(HERE / "reproduction.json")
    inputs = [
        RV_FILE,
        BBG / "bloomberg_request.json",
        BBG / "inputs/bloomberg_reference_split_adjusted.csv",
        BBG / "inputs/bloomberg_volatility.csv",
        SPX / "inputs/rv5.rda",
        SPX / "physical.json",
        SPX / "filtered_pricing.json",
        PANEL / "dates.json",
        *(PANEL / "spx" / d / "history.json" for d in panel_dates()[:-1]),
    ]
    script = Path(__file__).resolve()
    outputs = sorted(
        p
        for p in HERE.rglob("*")
        if p.is_file()
        and p.name != "run_record.json"
        and p != script
        and p not in inputs
        and "__pycache__" not in p.parts
    )
    rel = lambda p: p.relative_to(ROOT).as_posix()  # noqa: E731
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT)
    write(
        HERE / "run_record.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            executable=sys.executable,
            git_head=git.stdout.strip(),
            packages={k: version(k) for k in ("numpy", "scipy", "pandas", "numba", "pyarrow")},
            timings_seconds=dict(
                reproduction=repro["seconds"],
                fits={r["date"]: r["seconds"] for r in checks["K2"]["dates"]},
                fits_total=sum(r["seconds"] for r in checks["K2"]["dates"]),
            ),
            script={rel(script): sha(script)},
            inputs={rel(p): sha(p) for p in inputs},
            outputs={rel(p): sha(p) for p in outputs},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["reproduce", "fit", "record"])
    {"reproduce": reproduce, "fit": fit, "record": record}[parser.parse_args().stage]()
