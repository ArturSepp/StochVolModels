"""Freeze the November panel, screen it and replay all thirty unchanged vectors."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from stochvolmodels.pricers.chebyshev_pricer import ChebyshevGrid, chebyshev_transform
from ..one_factor_sv import study as core
from ..one_factor_sv.prepare import SOURCES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PANEL = ROOT / "cross_asset_physical_pricing_20261124/quarterly_panel"
OLD = ROOT / "calibration_delta_20261217/fits.json"
ASSETS = {"SPX": "SPXW", "GLD": "GLD", "TLT": "TLT", "BTC": "BTC Nov"}
REUSE = [k for k in core.KEYS if k.split("/")[1] not in ("Heston", "ThreeHalves")]
TOL = .005
MARGIN = .0001


def write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(
        obj,
        allow_nan=False,
        default=lambda v: v.tolist(),
        indent=1,
    ) + "\n", encoding="utf-8")
    tmp.replace(path)


@cache
def archive() -> dict:
    return core.read(OLD)["fits"]


def skews(frame: pd.DataFrame) -> list[float]:
    """Nearest listed absolute forward delta on each side, call minus put in points."""
    result = []
    for _, g in frame.groupby("ttm"):
        def nearest(side: str) -> float:
            part = g.loc[g.optiontype == side]
            return float(part.iloc[np.argmin(abs(part.delta.abs().values-.25))].mid_iv)
        result.append(100*(nearest("C")-nearest("P")))
    return result


def skew_class(values: list[float]) -> str:
    return "positive" if min(values) > 0 else "negative" if max(values) < 0 else "mixed"


def freeze() -> dict:
    """Determine eligibility solely from quotes and preserve the precise input lineage."""
    for name, sha in SOURCES.items():
        core.require(core.digest(ROOT / name) == sha, name)
    _, nov, mar, us, _ = [ROOT / f for f in SOURCES]
    frames = [pd.read_csv(us, float_precision="round_trip")[core.COLUMNS]]
    for label, file in (("BTC Nov", nov), ("BTC Mar", mar)):
        frames.append(pd.DataFrame(core.read(file)["quotes"]).assign(market=label)[core.COLUMNS])
    cases = {}
    results = PANEL / "date_results.csv"
    panel = pd.read_csv(results, float_precision="round_trip")
    for row in panel.loc[panel.asset.isin(ASSETS)].to_dict("records"):
        asset, date = row["asset"], row["date"]
        label = f"{asset} {date}"
        path = PANEL / asset.lower() / date / "quotes.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        core.require(len(frame) == row["quotes"] and row["history_end"] < date, label)
        frames.append(frame.assign(market=label)[core.COLUMNS])
        h = {k: row[k+"_P"] for k in ("theta", "kappa1", "kappa2", "beta", "epsilon")}
        h["kappa"] = h["kappa1"] + h["kappa2"]*h["theta"]
        cases[label] = dict(
            date=date,
            asset=asset,
            sample="panel",
            anchor=ASSETS[asset],
            physical=h,
            source=dict(quotes=core.digest(path), history=core.digest(results)),
        )
    core.require(len(cases) == 32 and "BTC 2022-12-05" in cases, "Quarterly set")
    for label in core.MARKETS:
        old = archive()[label+"/Heston"]
        cases[label] = dict(
            date=old["date"],
            asset="BTC" if label.startswith("BTC") else label[:3],
            sample="December",
            anchor=label,
            physical=old["physical"],
            source=old["source"].copy(),
        )
    quotes = HERE / "quotes.csv"
    combined = pd.concat(frames, ignore_index=True)
    if quotes.exists():
        stored = pd.read_csv(quotes, float_precision="round_trip")
        pd.testing.assert_frame_equal(stored, combined, check_exact=True)
    else:
        combined.to_csv(quotes, index=False)
    core.surface.cache_clear()
    rows = []
    for label, d in cases.items():
        s = core.surface(HERE, label)
        if d["asset"] == "BTC":
            core.require(s.quotes.discount.eq(1.).all(), label)
        if label in core.MARKETS:
            core.require(len(s.selected) == core.MARKETS[label], label)
        counts = list(map(len, s.indices))
        skew = skews(s.quotes)
        reason = "" if min(counts) >= 3 else "Fewer than three quotes after five-delta screen"
        d.update(
            counts=counts,
            skew_pp=skew,
            skew_class=skew_class(skew),
            excluded=reason,
            atm=float(s.chain.get_mid_vols()[0][np.argmin(abs(s.chain.strikes_ttms[0]-1))]),
        )
        d["source"].update(delta_min=.05, archive=core.digest(OLD))
        rows.append(dict(
            market=label,
            asset=d["asset"],
            date=d["date"],
            raw=len(s.quotes),
            selected=len(s.selected),
            excluded=reason,
            skew_class=d["skew_class"],
            **{f"n{i+1}": n for i, n in enumerate(counts)},
            **{f"skew{i+1}_pp": v for i, v in enumerate(skew)},
        ))
    dest = HERE / "design.json"
    if dest.exists():
        core.require(core.read(dest) == cases, "Input changed since freeze")
    else:
        write_json(dest, cases)
    pd.DataFrame(rows).to_csv(HERE / "screen.csv", index=False)
    print("K4", len(cases), "excluded", [r for r in rows if r["excluded"]], flush=True)
    return cases


def invert(chain: object, prices: list, shape: bool) -> np.ndarray:
    for k, kind, d, a in zip(chain.strikes_ttms, chain.optiontypes_ttms,
                             chain.discfactors, prices, strict=True):
        call = kind == "C"
        lo = d*np.maximum(np.where(call, 1-k, k-1), 0.)
        hi = d*np.where(call, 1., k)
        core.require(np.all((lo < a) & (a < hi)), "Open premium bounds")
        if shape:
            y = a/d + np.where(call, 0., 1-k)
            strikes, ix = np.unique(k, return_inverse=True)
            vals = np.array([y[ix == j].mean() for j in range(len(strikes))])
            slopes = np.diff(vals)/np.diff(strikes)
            core.require(max(abs(vals[ix]-y)) <= 1e-9 and max(slopes) <= 1e-8
                         and min(slopes) >= -1-1e-8 and min(np.diff(slopes)) >= -1e-8,
                         "Parity, monotonicity or convexity")
    iv = np.concatenate(chain.compute_model_ivols_from_chain_data(prices))
    core.require(np.all(np.isfinite(iv) & (iv > 0)), "IV inversion")
    return iv


def price(s: core.Surface, p: object, grid: list, order: int,
          shape: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Capped payoff in contract-forward units. No tail replacement."""
    c = s.chain
    u, du = core.quadrature(order)
    phi = -.5+1j*u
    weights = du/(np.pi*(u*u+.25))
    f = chebyshev_transform(p, c.ttms, phi, grid=ChebyshevGrid(*grid))
    prices = []
    for k, cp, d, row in zip(c.strikes_ttms, c.optiontypes_ttms, c.discfactors, f, strict=True):
        cap = k*(np.exp(np.log(k)[:, None]*phi) @ (weights*row)).real
        prices.append(d*(np.where(cp == "C", 1., k)-cap))
    return invert(c, prices, shape), np.concatenate(prices)


def score(s: core.Surface, iv: np.ndarray) -> dict:
    z = s.selected
    mid, w = z.mid_iv.values, z.weight.values
    e = iv-mid
    hit = (z.bid_iv.values <= iv) & (iv <= z.ask_iv.values)
    return dict(
        rmse_pp=100*np.sqrt(w @ e**2),
        relative_pct=100*np.sqrt(w @ (e/mid)**2),
        coverage_pct=100*(w @ hit),
        inside=int(hit.sum()),
        quotes=len(iv),
        unweighted_coverage_pct=100*hit.mean(),
    )


def replay(key: str) -> dict:
    old = archive()[key]
    s = core.surface(HERE, old["market"])
    p = core.parameters(old["model"], old["physical"], old["x"])
    iv, _ = price(s, p, old["grids"][-1], 56)
    new = score(s, iv)
    core.require(old["status"] == "validated" and max(old[k+"_gap_pp"]
                 for k in ("optimizer", "grid", "reference")) < TOL, key)
    return {"key": key, **new, **{k+"_abs_diff": abs(new[k]-old[k]) for k in core.METRICS}}


def gate(workers: int) -> dict:
    cases = freeze()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        check = pd.DataFrame(pool.map(replay, REUSE))
    check.to_csv(HERE / "replay.csv", index=False)
    diffs = check.filter(like="_abs_diff")
    print("K1", len(check), diffs.max().to_dict(), flush=True)
    core.require(len(check) == 30 and np.all(diffs.values <= 1e-8), "K1 failed. Stop.")
    return cases


class Locals(Enum):
    REPLAY = auto()


def run_local(local: Locals = Locals.REPLAY, workers: int = 8) -> None:
    if local == Locals.REPLAY:
        gate(workers)
    else:
        raise ValueError(local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=8)
    run_local(workers=cli.parse_args().workers)
