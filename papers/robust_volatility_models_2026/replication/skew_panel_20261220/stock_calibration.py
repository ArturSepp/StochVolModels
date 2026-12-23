"""Price the two positive stock surfaces under fixed historical and equal-split speeds."""

from __future__ import annotations

from enum import Enum
import sys
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..calibration_panel_20261217 import design, study
from ..one_factor_sv import study as core
from . import atm30, oca_history, scan, stock_history as hist

MODES = ("historical", "equal_split")


def prepare():
    monthly = pd.read_csv(atm30.OUT / "joint_positive_dates.csv").set_index(["symbol", "date"])
    frames = []
    for symbol, day in hist.DATES.items():
        q = oca_history.daily(scan.source(symbol), pd.Timestamp(day))
        mid = (q.bid_iv + q.ask_iv) / 2
        k = np.log(q.strike / q.forward_price)
        keep = (q.discount > 0) & (k.abs() <= 2.25 * mid * np.sqrt(q.ttm.clip(lower=0)))
        chosen = scan.select(q.loc[keep], spread=0.03)
        frames.append(chosen.assign(market=symbol)[core.COLUMNS])
    hist.OUT.mkdir(exist_ok=True, parents=True)
    pd.concat(frames).to_csv(hist.OUT / "quotes.csv", index=False)
    core.surface.cache_clear()
    for symbol, day in hist.DATES.items():
        m = monthly.loc[(symbol, day)]
        s = core.surface(hist.OUT, symbol)
        listed = [m[f"skew{i}_pp"] for i in range(1, 5)]
        np.testing.assert_allclose(design.skews(s.quotes), listed, rtol=0, atol=1e-10)
        np.testing.assert_allclose(design.skews(s.selected), listed, rtol=0, atol=1e-10)
        np.testing.assert_allclose(s.selected.groupby("ttm").weight.sum(), 0.25)
        assert m.low > 0 and min(listed) > 0 and s.selected.delta.abs().min() > 0.05
        print(symbol, day, len(s.quotes), len(s.selected), listed, flush=True)


def specification(symbol, history, mode):
    h = history["parameters"].copy()
    if mode == "equal_split":
        # Preserve the historical restoring slope at theta_P. This is a
        # sensitivity assumption, with no extra free option parameter.
        h["kappa1"] = h["kappa"] / 2
        h["kappa2"] = h["kappa"] / (2 * h["theta"])
    assert np.isclose(h["kappa"], h["kappa1"] + h["theta"] * h["kappa2"])
    linear = h["kappa2"] == 0
    return dict(
        model="Linear" if linear else "Quadratic",
        market=symbol,
        physical=h,
        impose_feller=False,
        bounds=[[0.025, 0.01, -3.0, 0.20], [0.80, 1.0, min(3.0, h["kappa2"]), 5.0]],
    )


def optimise(s, d, starts, n, order):
    mid = s.selected.mid_iv.values
    scale = 100 * np.sqrt(s.selected.weight.values)
    m = d["model"]

    def residual(y):
        try:
            p = core.parameters(m, d["physical"], study.decode(d, y))
            iv, _ = design.price(s, p, [n, core.width(p, m, n)], order, shape=False)
            return scale * (iv - mid)
        except study.ERRORS:
            return np.full_like(mid, 1000.0)

    runs = []
    for x0 in starts:
        y0 = study.encode(d, np.array(x0))
        begin = perf_counter()
        opt = least_squares(residual, y0, bounds=study.coordinates(d), **core.SOLVER)
        loss = float(np.linalg.norm(opt.fun))
        runs.append(
            dict(
                initial=study.decode(d, y0),
                x=study.decode(d, opt.x),
                loss=loss,
                nfev=opt.nfev,
                success=bool(opt.success and loss < 100),
                message=opt.message,
                seconds=perf_counter() - begin,
            )
        )
    return runs


def fit(job):
    folder, symbol, mode = job
    history = core.read(folder / f"{symbol}_history.json")
    assert history["date"] == hist.DATES[symbol] and history["end"] < history["date"]
    assert (
        hist.physical.sha(atm30.OUT / "daily_detail.csv") == history["hashes"]["daily_detail.csv"]
    )
    s = core.surface(hist.OUT, symbol)
    d = specification(symbol, history, mode)
    front = s.selected.loc[s.selected.ttm.eq(s.selected.ttm.min())]
    atm = front.loc[np.log(front.strike / front.forward_price).abs().idxmin(), "mid_iv"]
    starts = [[atm, history["index"], -0.5, 1.1], [atm, 0.32, 0.8, 1.6], [atm, 0.62, 0.0, 0.5]]
    attempts = []
    for degree, order in [(80, 44), (108, 52), (136, 60)]:
        runs = optimise(s, d, starts, degree, order)
        best = min((r for r in runs if r["success"]), key=lambda r: r["loss"])
        print(symbol, mode, degree, best["x"], [round(r["loss"], 6) for r in runs], flush=True)
        p = core.parameters(d["model"], d["physical"], best["x"])
        grids = [
            [n, core.width(p, d["model"], n) * f]
            for n, f in [(degree + 20, 1.05), (degree + 48, 1.23)]
        ]
        step = dict(degree=degree, order=order, runs=runs)
        attempts.append(step)
        try:
            result = study.verify(s, d, best, degree, None, order, grids)
            break
        except (ValueError, ArithmeticError, AssertionError) as err:
            step["error"] = str(err)
            print(symbol, mode, err, flush=True)
            starts = [best["x"]]
    else:
        raise RuntimeError(attempts[-1])
    assert p.beta <= p.kappa2 and np.isfinite(result["moments"]).all()
    result.update(
        symbol=symbol,
        date=hist.DATES[symbol],
        mode=mode,
        attempts=attempts,
        total_volvol=np.hypot(p.beta, p.volvol),
        rho=p.beta / np.hypot(p.beta, p.volvol),
        skew_pp=design.skews(s.selected),
        fitted_skew_pp=design.skews(s.selected.assign(mid_iv=result["iv"])),
        bounds=d["bounds"],
        history_sha=hist.physical.sha(folder / f"{symbol}_history.json"),
        quotes_sha=hist.physical.sha(hist.OUT / "quotes.csv"),
    )
    design.write_json(folder / f"{symbol}_{mode}.json", result)
    print(
        symbol,
        mode,
        {
            k: result[k]
            for k in (*core.METRICS, "reference_gap_pp", "active_limits", "fitted_skew_pp")
        },
        flush=True,
    )


def _cli_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--rv", action="store_true")
    group.add_argument("--theta", action="store_true")
    cli.add_argument("--symbol", choices=list(hist.DATES))
    return cli


class Locals(Enum):
    STOCK_CALIBRATION = 1


def run_local(local: Locals, *, options=None):
    if local is not Locals.STOCK_CALIBRATION:
        raise ValueError(f'Unknown local case: {local}')
    if options is not None:
        args = options
    elif __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_parser().parse_args()
    else:
        args = argparse.Namespace(
            rv=False,
            theta=False,
            symbol=None,
        )
    names = [args.symbol] if args.symbol else list(hist.DATES)
    folder = hist.OUT / ("thetadata_5m" if args.theta else "risklab" if args.rv else "returns_atm")
    if args.theta:
        # Keep the original option inputs frozen for the paired comparison.
        digest = hist.physical.sha(hist.OUT / "quotes.csv")
        for symbol in names:
            old = hist.OUT / "returns_atm"
            prior = core.read(old / f"{symbol}_history.json")
            current = core.read(folder / f"{symbol}_history.json")
            for key in ("date", "start", "end", "n", "index_n", "index"):
                assert prior[key] == current[key]
            assert current["rv_n"] > 0 and prior["rv_n"] == 0
            assert prior["hashes"]["daily_detail.csv"] == current["hashes"]["daily_detail.csv"]
            for mode in MODES:
                assert core.read(old / f"{symbol}_{mode}.json")["quotes_sha"] == digest
    else:
        prepare()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(fit, [(folder, s, m) for s in names for m in MODES]))


if __name__ == '__main__':
    run_local(local=Locals.STOCK_CALIBRATION)
