"""Convert ETF quotes with the risk-premia paper's cash-dividend FD engine."""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.optimize import root, least_squares
from papers.risk_premia_gmm.replication import gld_treasury, tlt_exercise, tlt_pilot
from papers.risk_premia_gmm.replication.short_expiry_inputs import ivs
from ..cross_asset_physical_pricing_20261124.oca_inputs import select
from .inputs import FUNDS, ORIGINAL, HERE, CURVE, CASH, file_data, require, snapshot, spx_rate


def implied_pair(K, c, p, t, r, times, amounts, pv):
    """Solve the call and put midpoint equations for one spot and one common IV."""
    init = K * math.exp(-r * t) + pv + c - p
    vol = math.sqrt(2 * math.pi / t) * (min(c, p) + 0.36 * abs(c - p)) / init
    y0 = [init, np.clip(vol, 0.06, 0.85)]

    def fun(y):
        S, v = y
        if not (0 < S < 3 * K and 0.002 < v < 2.0):
            return [1000.0, 1000.0]
        return [
            tlt_exercise.cash_fd(S, K, t, r, v, side, times, amounts) - mid
            for side, mid in ((1, c), (-1, p))
        ]

    sol = root(fun, y0, tol=1e-9)
    if max(abs(sol.fun)) > 1e-7:
        sol = least_squares(
            fun, y0, bounds=([0.6 * K, 0.03], [1.4 * K, 1.0]), ftol=1e-12, xtol=1e-12, gtol=1e-11
        )
    S, v = sol.x
    return S, v, max(abs(sol.fun))


def infer_spot(raw, t, r, times, amounts, pv):
    anchor = float(raw.forward_price.iloc[0])
    z = raw.loc[(raw.strike / anchor - 1).abs().le(0.02) & raw.bid_price.gt(0)]
    pairs = (
        z.pivot(index="strike", columns="optiontype", values="mid_price")
        .reindex(columns=["C", "P"])
        .dropna()
    )
    rows = []
    for K, c, p in pairs.itertuples():
        S, v, gap = implied_pair(K, c, p, t, r, times, amounts, pv)
        rows.append(
            dict(
                strike=K,
                call=c,
                put=p,
                spot=S,
                iv=v,
                price_residual=gap,
                valid=bool(gap <= 1e-7 and 0.03 <= v <= 1 and S > 0),
            )
        )
    valid = [x["spot"] for x in rows if x["valid"]]
    if not valid:
        raise ValueError("No paired spot solution")
    return float(np.median(valid)), rows


def convert_slice(raw, asset, date, mode="treasury", old=None):
    raw = raw.copy()
    raw["mid_price"] = (raw.bid_price + raw.ask_price) / 2
    row = raw.iloc[0]
    t = float(row.ttm)
    expiry = str(row.expiry.date())
    require(
        raw.ttm.nunique() == raw.forward_price.nunique() == raw.discount.nunique() == 1,
        "Mixed expiry",
    )
    if mode == "spx":
        r = spx_rate(date, t)
        vintage = date
    else:
        rates = gld_treasury.funding(file_data(CURVE), date, expiry)
        r, vintage = rates["rate"], rates["rate_information_date"]
    events = (
        tlt_pilot.distribution_schedule(file_data(CASH), date, expiry, r) if asset == "TLT" else []
    )
    times = np.array([e["time"] for e in events], float)
    amounts = np.array([e["drop"] for e in events], float)
    pv = float(amounts @ np.exp(-r * times))
    D = math.exp(-r * t)
    S, pairs = infer_spot(raw, t, r, times, amounts, pv)
    F = (S - pv) / D
    # Discard contracts that cannot pass either selector before the expensive inversion.
    # Also convert the original GLD grid, including changed-side quotes, for K3.
    money = np.log(raw.strike / F)
    otm = ((raw.optiontype == "P") & (money < 0)) | ((raw.optiontype == "C") & (money >= 0))
    request = otm & money.abs().le(0.15) & raw.bid_price.gt(0) & raw.ask_price.ge(raw.bid_price)
    if old is not None:
        request |= raw.contract.isin(old)
    q = raw.loc[request].copy()
    q["american_mid"] = q.mid_price
    premiums = []
    for a in q.itertuples():
        try:
            z = tlt_exercise.conversion(
                S,
                a.strike,
                t,
                r,
                1 if a.optiontype == "C" else -1,
                a.mid_price,
                times,
                amounts,
                fine=True,
            )
            premiums.append(z["exercise_premium"])
        except (ValueError, RuntimeError):
            premiums.append(np.nan)
    q["premium"] = premiums
    q["forward_price"], q["discount"] = F, D
    signs = np.where(q.optiontype == "C", 1.0, -1.0)
    for side in ("bid", "mid", "ask"):
        col = side + "_price"
        q[col] = (q[col] - q.premium).clip(lower=0.0)
        q[side + "_iv"] = ivs((q[col] / (F * D)).to_numpy(), (q.strike / F).to_numpy(), t, signs)
    fail = q.premium.isna()
    invalid = ~np.isfinite(q[["bid_iv", "mid_iv", "ask_iv"]]).all(axis=1)
    meta = dict(
        asset=asset,
        date=date,
        expiry=expiry,
        ttm=t,
        days=365 * t,
        r=r,
        rate_date=vintage,
        S=S,
        F=F,
        D=D,
        archived_F=float(row.forward_price),
        archived_D=float(row.discount),
        pv=pv,
        cash_events=len(events),
        n_pairs=len(pairs),
        valid_pairs=sum(z["valid"] for z in pairs),
        n_raw=len(raw),
        n_attempted=len(q),
        dropped_quotes=int(fail.sum()),
        failed_black=int((invalid & ~fail).sum()),
        mode=mode,
    )
    return q.loc[~fail].copy(), meta, pairs, events


def eligible(q, example):
    k = np.log(q.strike / q.forward_price)
    mid = (q.ask_iv + q.bid_iv) / 2
    keep = (
        (q.bid_iv > 0.01)
        & (q.ask_iv < 2)
        & (q.ask_iv >= q.bid_iv)
        & (q.ask_iv - q.bid_iv <= 0.03)
        & (q.bid_price > 0)
        & (q.ask_price >= q.bid_price)
        & (k.abs() <= 0.15)
        & (((q.optiontype == "P") & (k < 0)) | ((q.optiontype == "C") & (k >= 0)))
    )
    if not example:
        keep &= (q.discount > 0) & (k.abs() <= 2.25 * mid * np.sqrt(q.ttm))
    return q.loc[keep].sort_values("strike").reset_index(drop=True)


def sample_grid(g):
    picks = np.rint(np.linspace(0, len(g) - 1, min(25, len(g)))).astype(int)
    atm = np.argmin(np.abs(np.log(g.strike / g.forward_price)))
    return g.iloc[np.unique(np.r_[picks, atm])]


def choose(frame, example, compute):
    """Evaluate candidates in distance order, skipping only already dominated expiries."""
    all_t = sorted(frame.ttm.unique())
    chosen = []
    for i, days in enumerate((10.5 if example else 12, 30, 60, 90)):
        more = [
            t
            for t in all_t
            if t not in chosen and (not example or (7 <= 365 * t <= 14 if i == 0 else 365 * t > 14))
        ]
        for t in sorted(more, key=lambda x: abs(365 * x - days)):
            g = eligible(compute(t), example)
            if len(g) >= (12 if example else 6) and g.optiontype.nunique() == 2:
                chosen.append(t)
                break
        else:
            raise ValueError(f"No eligible {days}d expiry")
    return sorted(chosen)


def select_quotes(frames, ts, example):
    if example:
        return pd.concat([sample_grid(eligible(frames[t], True)) for t in ts], ignore_index=True)
    # Same moneyness screen and the original function used by panel_inputs.
    raw = pd.concat([frames[t] for t in ts], ignore_index=True)
    mid = (raw.bid_iv + raw.ask_iv) / 2
    money = np.log(raw.strike / raw.forward_price)
    return select(
        raw[(raw.discount > 0) & (money.abs() <= 2.25 * mid * np.sqrt(raw.ttm))], 0.03
    ).copy()


def work_folder(asset, date, mode, monthly):
    return HERE / ("monthly" if monthly else "conversion") / mode / (asset + "_" + date)


def build(label, asset, date, example=False, mode="treasury", monthly=False):
    target = work_folder(asset, date, mode, monthly)
    done = target / "ready.json"
    if done.exists():
        return json.loads(done.read_text())
    df, path, fallback = snapshot(asset, date, example, monthly)
    target.mkdir(exist_ok=True, parents=True)
    old = ORIGINAL[ORIGINAL.market == label] if not monthly and asset == "GLD" else None
    groups = dict(tuple(df.groupby("ttm", sort=True)))
    data, meta, pairs, events = {}, {}, [], []

    def slab(t):
        if t not in data:
            name = target / f"{groups[t].expiry.iloc[0].date()}.parquet"
            audit = name.with_suffix(".json")
            if audit.is_file() and name.is_file():
                z = json.loads(audit.read_text())
                q = pd.read_parquet(name)
                info, roots, distributions = z["slice"], z["pairs"], z["events"]
            else:
                q, info, roots, distributions = convert_slice(
                    groups[t], asset, date, mode, None if old is None else old.contract
                )
                q.to_parquet(name, index=False)
                audit.write_text(
                    json.dumps(
                        dict(slice=info, pairs=roots, events=distributions),
                        allow_nan=False,
                        default=lambda x: x.item(),
                    ),
                    encoding="utf8",
                )
            data[t] = q
            meta[t] = dict(market=label, **info, source=path, fallback=fallback)
            for row in roots:
                pairs.append(dict(expiry=info["expiry"], **row))
            for row in distributions:
                events.append(dict(expiry=info["expiry"], **row))
        return data[t]

    ts = choose(df, example, slab)
    if old is not None:
        for t in old.ttm.unique():
            key = min(groups, key=lambda key: abs(key - t))
            require(abs(key - t) < 1e-10, "Missing old GLD expiry")
            slab(key)
    chosen = select_quotes(data, ts, example)
    chosen["market"] = label
    chosen.to_parquet(target / "selected.parquet", index=False)
    pd.DataFrame([dict(**meta[t], selected=t in ts) for t in sorted(meta)]).to_csv(
        target / "expiries.csv", index=False
    )
    pd.DataFrame(pairs).to_csv(target / "pairs.csv", index=False)
    if events:
        pd.DataFrame(events).to_csv(target / "events.csv", index=False)
    spots = np.array([meta[t]["S"] for t in ts])
    ret = dict(
        market=label,
        mode=mode,
        days=[round(t * 365) for t in ts],
        n=len(chosen),
        median=float(np.median(spots)),
        range_pct=float(100 * (max(spots) / min(spots) - 1)),
    )
    done.write_text(json.dumps(ret), encoding="utf8")
    return ret


def main(workers):
    jobs = [
        (k, r["asset"], r["date"], r["sample"] != "panel", mode)
        for mode in ("treasury", "spx")
        for k, r in FUNDS.items()
        if mode == "treasury" or r["asset"] == "GLD"
    ]
    require(
        all(
            os.environ.get(k) == "1"
            for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
        ),
        "Threads",
    )
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(build, *job): job for job in jobs}
        for f in as_completed(futures):
            try:
                print(f.result(), flush=True)
            except Exception as exc:
                print(futures[f], repr(exc), flush=True)
                errors.append(f)
    if errors:
        errors[0].result()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=14)
    main(p.parse_args().workers)
