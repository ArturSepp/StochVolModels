"""Check the delta-filtered fits and regenerate the comparison and frequency tables."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ..calibration_seven_chebyshev_20261216.exhibits import comparable
from ..calibration_vega_20261216 import frequency as freq
from . import study as st


def write(frame, filename):
    frame.to_csv(st.HERE / filename, index=False, lineterminator="\n")


def diagnostic(item):
    market, r = item
    s = st.load(market)
    assert r["status"] == "validated" and r["source"] == s.hashes
    p = st.base.params(s, "Quadratic", r["x"])
    grids = [st.base.ChebyshevGrid(*g) for g in r["grids"]]
    rows = freq.sweep(p, s.chain.ttms, grids)
    meta = dict(market=market, date=r["date"], days=365*s.chain.ttms[0])
    crossings = rows["crossing_u"].dropna()
    gap = abs(rows.expansion-rows.chebyshev)
    checks = freq.checks.expansion(s, p, np.array(r["iv"]))
    assert sum(checks["expansion_"+k] for k in (
        "unpriced", "invalid_premiums", "failed_iv", "valid")) == len(s.mid)
    summary = dict(**meta, observations=len(rows), breaches=int((rows.log_expansion > 0).sum()),
                   first_crossing_u=crossings.iloc[0] if len(crossings) else np.nan,
                   max_modulus_gap=gap.max(), max_gap_u=rows.loc[gap.idxmax(), "u"],
                   quotes=len(s.mid), pde_iv_gap_pp=r["reference_gap_pp"], **checks)
    for col in ("grid_abs_modulus_gap", "ode_rel_modulus_gap", "pde_complex_gap"):
        summary["max_"+col] = rows[col].max()
    for col in ("chebyshev", "expansion"):
        summary[col+"_80"] = rows.set_index("u").at[80, col]
    return rows.assign(**meta), summary


def convergence(r):
    s = st.load("TLT+")
    p = st.base.params(s, "Quadratic", r["x"])
    grids = [(n, 4.5) for n in (24, 32, 48, 64, 80)]
    grids += [(80, width) for width in (2.5, 3.5, 5.5)]
    records = []
    for n, width in grids + r["grids"]:
        grid = st.base.ChebyshevGrid(n, width)
        px = st.capped(s.chain, p, grid)
        try:
            iv = st.base.invert(s.chain, px)
            loss = st.score(s, iv)["rmse_pp"]
            gap = 100*np.max(abs(iv-r["reference_iv"]))
        except st.base.ERRORS:
            loss, gap = np.nan, np.nan
        records.append(dict(degree=n, width=width, rmse_pp=loss, pde_gap_pp=gap))
    write(pd.DataFrame(records), "convergence.csv")


def black_check(q):
    """Test the cap and both vanilla signs against Black on the selected strikes."""
    phi, w = st.base.nodes(44)
    k = (q.strike/q.forward_price).to_numpy()
    sd = (q.mid_iv*np.sqrt(q.ttm)).to_numpy()
    f = np.exp(.5*sd[:, None]**2*phi*(phi+1))
    cap = k*((np.exp(np.log(k[:, None])*phi)*f) @ w).real
    for side in (-1, 1):
        d = -np.log(k)/sd + .5*sd
        target = side*(ndtr(side*d)-k*ndtr(side*(d-sd)))
        np.testing.assert_allclose((1 if side == 1 else k)-cap, target, atol=1e-12, rtol=0)


def tables(fits):
    rows, selected, counts = [], [], []
    for market in st.MARKETS:
        s = st.load(market)
        q = pd.concat(s.groups, ignore_index=True)
        q = q[["ttm", "strike", "forward_price", "discount", "optiontype",
               "bid_iv", "ask_iv", "mid_iv", "delta", "vega", "weight"]].copy()
        q.insert(0, "market", market)
        black_check(q)
        original, _ = st.previous.load(market)
        for before, after in zip(original.groups, s.groups, strict=True):
            assert after.delta.abs().min() > st.DELTA_MIN
            np.testing.assert_allclose(after.weight.sum(), .25, rtol=1e-12)
            counts.append(dict(market=market, days=365*after.ttm.iloc[0], pool=len(before),
                               five=len(after), ten=int((after.delta.abs() > .1).sum())))
        for key in st.previous.MODELS:
            q[key] = fits[market+"/"+key]["iv"]
        selected.append(q)
    for market, key in st.previous.tasks():
        s = st.load(market)
        r = fits[market+"/"+key]
        assert r["status"] == "validated" and r["source"] == s.hashes
        assert r["physical"] == s.hist and r["quotes"] == len(s.mid)
        iv = np.array(r["iv"])
        values = st.previous.independent(s, r["prices"], iv)
        fields = ["rmse_pp", "relative_pct", "coverage_pct", "inside"]
        np.testing.assert_allclose(values, [r[k] for k in fields], rtol=0, atol=1e-6)
        ref = st.score(s, np.array(r["reference_iv"]))
        fields.extend(["market", "key", "model", "usage", "optimizer_s", "quotes", "degree",
                       "order", "method", "optimizer_gap_pp", "grid_gap_pp", "reference_gap_pp"])
        rows.append(dict(**{k: r[k] for k in fields}, **comparable(r["model"], r["x"]),
                         loading=r["x"][2], noise=r["x"][3], reference_rmse_pp=ref["rmse_pp"],
                         reference_inside=ref["inside"], min_price=min(r["prices"])))
    metrics = pd.DataFrame(rows)
    main = metrics[metrics.key != st.ALT]
    assert len(main) == 7*len(st.MARKETS)
    ranks = main.groupby("model").agg(
        rmse_pp=("rmse_pp", "mean"), relative_pct=("relative_pct", "mean"),
        coverage_pct=("coverage_pct", "mean"), hits=("inside", "sum"), quotes=("quotes", "sum"),
        median_s=("optimizer_s", "median"), max_gap_pp=("reference_gap_pp", "max")
    ).sort_values("relative_pct").reset_index()
    write(pd.DataFrame(counts), "selection.csv")
    write(pd.concat(selected, ignore_index=True), "quotes.csv")
    write(metrics, "surface_metrics.csv")
    write(ranks, "model_rankings.csv")
    print(ranks.to_string(index=False))


class Locals(Enum):
    DIAGNOSTICS = auto()
    TABLES = auto()
    ALL = auto()


def run_local(local=Locals.ALL, workers=3):
    fits = st.pilot.read(st.OUT)["fits"]
    if local in (Locals.ALL, Locals.TABLES):
        tables(fits)
    if local in (Locals.ALL, Locals.DIAGNOSTICS):
        jobs = [(m, fits[m+"/Quadratic"]) for m in st.MARKETS]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            frames, summary = zip(*pool.map(diagnostic, jobs))
        write(pd.concat(frames, ignore_index=True), "frequencies.csv")
        write(pd.DataFrame(summary), "summary.csv")
        convergence(fits["TLT+/Quadratic"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=[v.name.lower() for v in Locals], default="all")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    run_local(Locals[args.stage.upper()], workers=args.workers)
