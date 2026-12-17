"""One-time local conversion from the original offline files, without dated imports."""

import argparse
import pandas as pd
from pathlib import Path

from .study import (
    COLUMNS, KEYS, LOCAL, SENSITIVITY, SOLVER, digest, read, require, save,
)


SOURCES = {
    "calibration_vega_20261216/fits.json":
        "42319ee15c2c57adc61cde4ede9373cc01c2a69b044bb9d52484fd2da20b4078",
    "calibration_btc_positive_20261216/results.json":
        "b391551758547d59e91004ea179fe93d8a8ddd6ce8a91f88ddd9d70253601b0a",
    "calibration_btc_positive_20261216/2024-03-04/results.json":
        "d6b5c2a0b8fc97a998a2d0236fc7ad07e237ae9a5af0d48a68f3b7ac2af7979a",
    "calibration_finite_variance_moment_20261216/quotes.csv":
        "9352078a58f0306aa1c3dec65782059b3cf4f27adc5d464ec3a997854abbd341",
    "calibration_delta_20261217/fits.json":
        "ede0420318fb651c7f20f0c3dbdecbb85b1258bfe96604c7cf877cd8e3ca7fe2",
}


def prepare(source, archive, target):
    """Separate quotes, design, warm starts and the fixed-vector comparator."""
    paths = [source / name for name in SOURCES]
    if archive:
        paths[-1] = archive
    for path, expected in zip(paths, SOURCES.values(), strict=True):
        require(digest(path) == expected, f"Unexpected input hash for {path}")
    warm, nov, march, us, frozen = paths
    frames = [pd.read_csv(us, float_precision="round_trip")[COLUMNS]]
    for name, path in (("BTC Nov", nov), ("BTC Mar", march)):
        raw = read(path)
        require(raw["history"]["end"] < raw["timestamp"][:10], name)
        frames.append(pd.DataFrame(raw["quotes"]).assign(market=name)[COLUMNS])
    original = read(warm)
    require(dict(max_nfev=100, **original["solver"]) == SOLVER, "Unexpected solver settings")
    previous, fixed = original["fits"], read(frozen)["fits"]
    designs, starts = {}, {}
    for key in (*KEYS, SENSITIVITY):
        old, ref = previous[key], fixed[key]
        require(old["status"] == ref["status"] == "validated", key)
        last = old["runs"][-1]
        for field in ("physical", "bounds", "date", "model", "market", "grids"):
            require(old[field] == ref[field], f"{key}: {field}")
        require((last["degree"], last["width"], 44) ==
                (ref["degree"], ref["width"], ref["order"]), f"{key}: search")
        fields = ("date", "market", "model", "physical", "bounds", "grids")
        designs[key] = {k: old[k] for k in fields}
        designs[key].update(degree=last["degree"], width=last["width"], order=44)
        starts[key] = old["x"]
    target.mkdir(parents=True, exist_ok=False)
    pd.concat(frames, ignore_index=True).to_csv(target / "quotes.csv", index=False)
    save(target / "design.json", designs)
    save(target / "warm.json", starts)
    save(target / "archive.json", fixed)
    save(target / "inputs.json", dict(sources=SOURCES, files={
        name: digest(target / name) for name in ("quotes.csv", "design.json", "warm.json",
                                                 "archive.json")
    }))
    print("Prepared", len(designs), "designs in", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Offline replication folder")
    parser.add_argument("--archive", type=Path, help="Override the fixed-vector fits.json location")
    parser.add_argument("--target", type=Path, default=LOCAL / "inputs")
    args = parser.parse_args()
    prepare(args.source, args.archive, args.target)
