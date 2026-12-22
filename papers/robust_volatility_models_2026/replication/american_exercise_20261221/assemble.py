"""Assemble W1 using the frozen panel schema and measure the K2–K5 controls."""

from __future__ import annotations

import copy
import hashlib
import re

import numpy as np
import pandas as pd
from scipy.special import ndtr
from ..calibration_panel_20261217 import design as panel
from .inputs import HERE, REP, OLD, FUNDS, DESIGN, closing, require

core = panel.core
BRIEF = REP.parent / "agents/2026-12-21_SOL_BRIEF_american_exercise_gld_tlt.md"
EXAMPLES = set(pd.read_csv(REP / "direct_c/results/historical.csv").query("example").market)


def controls():
    table = {}
    for row in BRIEF.read_text(encoding="utf8").splitlines():
        if not re.match(r"^\| 20\d\d-\d\d-\d\d ", row):
            continue
        date, days, old, new = [x.strip() for x in row.split("|")[1:5]]
        table[date] = [list(map(float, z.replace("−", "-").split("/"))) for z in (days, old, new)]
    require(len(table) == 9, "Expected the GLD control table")
    return table


def bucket(t):
    return next(
        label
        for n, label in [(20, "≤20"), (35, "(20,35]"), (70, "(35,70]"), (np.inf, ">70")]
        if t <= n
    )


def load_market(m, mode="treasury"):
    rec = FUNDS[m]
    folder = HERE / "conversion" / mode / (rec["asset"] + "_" + rec["date"])
    require((folder / "ready.json").is_file(), str(folder))
    quotes = pd.read_parquet(folder / "selected.parquet")
    info = (
        pd.read_csv(folder / "expiries.csv", float_precision="round_trip")
        .query("selected")
        .sort_values("ttm")
    )
    require(len(info) == 4 and len(quotes.ttm.unique()) == 4 and quotes.contract.is_unique, m)
    require(np.allclose(info.D, np.exp(-info.r * info.ttm), rtol=0, atol=1e-14), "D")
    require(np.allclose(info.F, (info.S - info.pv) / info.D, rtol=0, atol=1e-12), "F")
    require(
        (info.rate_date < info.date).all()
        if mode == "treasury"
        else (info.rate_date == info.date).all(),
        "Funding vintage",
    )
    return folder, quotes, info


def make_quotes():
    """Keep original rows for all unaffected markets, including their decimal representation."""
    original = (OLD / "quotes.csv").read_bytes()
    rows = original.splitlines(keepends=True)

    def name(line):
        return line.split(b",", 1)[0].decode()

    def unchanged(blob):
        return [x for x in blob.splitlines(keepends=True)[1:] if name(x) not in FUNDS]

    rebuilt = {}
    selected = []
    for m in FUNDS:
        folder, z, info = load_market(m)
        require(z.bid_iv.gt(0).all() and z.ask_iv.ge(z.bid_iv).all() and z.mid_iv.notna().all(), m)
        require(z.premium.ge(0).all() and (z.ask_iv - z.bid_iv <= 0.03).all(), "Spread")
        selected.append(z)
        rebuilt[m] = (
            z[core.COLUMNS]
            .to_csv(
                index=False,
                header=False,
                lineterminator="\r\n" if rows[0].endswith(b"\r\n") else "\n",
            )
            .encode()
        )
    out = [rows[0]]
    pending = set(rebuilt)
    for x in rows[1:]:
        m = name(x)
        if m not in FUNDS:
            out.append(x)
        elif m in pending:
            pending.remove(m)
            out.append(rebuilt[m])
    require(not pending, "Missing market")
    blob = b"".join(out)
    require(unchanged(blob) == unchanged(original), "K5 changed rows")
    (HERE / "quotes.csv").write_bytes(blob)
    pd.concat(selected, ignore_index=True).to_csv(HERE / "converted_quotes.csv", index=False)
    return rebuilt


def make_design(blocks):
    core.surface.cache_clear()
    d = copy.deepcopy(DESIGN)
    for m, rec in d.items():
        s = core.surface(HERE, m)
        o = core.surface(OLD, m)
        np.testing.assert_allclose(panel.skews(o.quotes), DESIGN[m]["skew_pp"], rtol=0, atol=1e-10)
        if m not in FUNDS:
            pd.testing.assert_frame_equal(s.quotes, o.quotes, check_exact=True)
            pd.testing.assert_frame_equal(s.selected, o.selected, check_exact=True)
            continue
        counts = list(map(len, s.indices))
        skew = panel.skews(s.quotes)
        rec.update(
            counts=counts,
            skew_pp=skew,
            skew_class=panel.skew_class(skew),
            excluded="" if min(counts) >= 3 else "Fewer than three quotes after five-delta screen",
            atm=float(s.chain.get_mid_vols()[0][np.argmin(abs(s.chain.strikes_ttms[0] - 1))]),
        )
        require(not rec["excluded"], (m, counts))
        require((s.selected.delta.abs() > 0.05).all(), "Delta screen")
        rec["source"].update(
            original_quotes=rec["source"].get("quotes"),
            quotes=hashlib.sha256(blocks[m]).hexdigest(),
            quote_hash_convention="panel CSV market rows without header",
            conversion="american_exercise_20261221",
            archive_path=load_market(m)[2].source.iloc[0],
        )
    panel.write_json(HERE / "design.json", d)
    saved = core.read(HERE / "design.json")
    require(len(saved) == 38 and len(FUNDS) == 19, "Market count")
    for k in d:
        if k not in FUNDS:
            require(saved[k] == DESIGN[k], "K5 design " + k)
    return d


def pair(q, use_mid=False):
    """Use the panel's midpoint of IVs, or the Black IV of the price midpoint for K3."""
    q = q.copy()
    if not use_mid:
        q["mid_iv"] = (q.ask_iv + q.bid_iv) / 2
    std = q.mid_iv * np.sqrt(q.ttm)
    q["delta"] = ndtr(-np.log(q.strike / q.forward_price) / std + std / 2) - (
        q.optiontype == "P"
    ).astype(float)
    picked = []
    for side in ("C", "P"):
        g = q.loc[q.optiontype.eq(side) & np.isfinite(q.delta)].sort_values("strike")
        z = g.iloc[np.argmin(abs(g.delta.abs() - 0.25).to_numpy())]
        picked.append(z)
    c, p = picked
    return float(100 * (c.mid_iv - p.mid_iv)), float(c.strike), float(p.strike)


def spot_check(m, z):
    values = z.S
    centre = values.median()
    close = closing(z.asset.iloc[0], z.date.iloc[0])
    spread = 100 * (values.max() / values.min() - 1)
    deviation = 100 * (centre / close - 1)
    return dict(
        market=m,
        asset=z.asset.iloc[0],
        date=z.date.iloc[0],
        S_min=values.min(),
        S_median=centre,
        S_max=values.max(),
        close=close,
        range_pct=spread,
        range_over_median_pct=100 * (values.max() - values.min()) / centre,
        median_vs_close_pct=deviation,
        K2=bool(spread <= 0.2 and abs(deviation) <= 0.3),
    )


def measures(d):
    control = controls()
    spots, slices, skews, sensitivity, matched = [], [], [], [], []
    for m, desc in FUNDS.items():
        a, date = desc["asset"], desc["date"]
        folder, base, info = load_market(m)
        old = core.surface(OLD, m).quotes
        new = core.surface(HERE, m).quotes
        spot = spot_check(m, info)
        spots.append(spot)
        info["close"] = spot["close"]
        info["spot_vs_close_pct"] = 100 * (info.S / spot["close"] - 1)
        info["spot_range_pct"] = spot["range_pct"]
        info["median_vs_close_pct"] = spot["median_vs_close_pct"]
        info["K2"] = spot["K2"]
        slices.append(info)
        if a == "GLD":
            other, spx, si = load_market(m, "spx")
            require(si.expiry.tolist() == info.expiry.tolist(), "SPX rate changed an expiry")
            sj = spx.merge(
                base, on=["market", "contract"], suffixes=("_spx", "_base"), validate="one_to_one"
            )
            for col in ("base", "spx"):
                sj["avg_" + col] = (sj["bid_iv_" + col] + sj["ask_iv_" + col]) / 2
            for col in ("avg", "mid_iv", "bid_iv", "ask_iv"):
                sj[col + "_change_pp"] = 100 * (sj[col + "_spx"] - sj[col + "_base"])
            selected = set(core.surface(HERE, m).selected.contract)
            sd = sj.avg_spx * np.sqrt(sj.ttm_spx)
            spx_delta = ndtr(-np.log(sj.strike_spx / sj.forward_price_spx) / sd + sd / 2) - (
                sj.optiontype_spx == "P"
            ).astype(float)
            sj["both_screened"] = sj.contract.isin(selected) & (abs(spx_delta) > 0.05)
            matched.append(
                sj[
                    [
                        "market",
                        "contract",
                        "strike_base",
                        "ttm_base",
                        "both_screened",
                        "avg_base",
                        "avg_spx",
                        "avg_change_pp",
                        "mid_iv_change_pp",
                        "bid_iv_change_pp",
                        "ask_iv_change_pp",
                    ]
                ]
            )
        for j, ((ot, oq), (nt, nq)) in enumerate(
            zip(old.groupby("ttm"), new.groupby("ttm"), strict=True)
        ):
            b = info.iloc[j]
            oldsk, oc, op = pair(oq)
            newsk, nc, np_ = pair(nq)
            np.testing.assert_allclose(
                [oldsk, newsk], [desc["skew_pp"][j], d[m]["skew_pp"][j]], rtol=0, atol=1e-9
            )
            rec = dict(
                market=m,
                asset=a,
                date=date,
                example=m in EXAMPLES,
                slot=j + 1,
                target_days=(12, 30, 60, 90)[j],
                old_expiry=str(pd.Timestamp(oq.contract.iloc[0].split("-")[1]).date()),
                new_expiry=b.expiry,
                old_days=365 * ot,
                new_days=365 * nt,
                bucket=bucket(365 * nt),
                old_bucket=bucket(365 * ot),
                old_skew_pp=oldsk,
                new_skew_pp=newsk,
                fall_pp=oldsk - newsk,
                old_class=desc["skew_class"],
                new_class=d[m]["skew_class"],
                old_call=oc,
                old_put=op,
                new_call=nc,
                new_put=np_,
                old_n=len(oq),
                new_n=len(nq),
                old_selected=desc["counts"][j],
                new_selected=d[m]["counts"][j],
            )
            if a == "GLD":
                refdays, refold, refnew = control[date]
                require(
                    round(ot * 365) == refdays[j]
                    and abs(refold[j] - oldsk) < 0.0051
                    and abs(nt - ot) < 1e-10,
                    "K3 control",
                )

                def fixed(path):
                    allq = pd.read_parquet(path / (b.expiry + ".parquet")).set_index("contract")
                    return allq.loc[oq.contract].reset_index()

                tq = fixed(folder)
                pq = fixed(other)
                full, tc, tp = pair(tq)
                mid, mc, mp = pair(tq, True)
                control_spx, sc, sp = pair(pq, True)
                sr = spx.loc[spx.ttm.eq(nt)]
                sk_spx, cr, pr = pair(sr)
                mismatch = newsk - refnew[j]
                rec.update(
                    control_pp=refnew[j],
                    gap_pp=mismatch,
                    within_03=abs(mismatch) <= 0.3,
                    treasury_old_grid_pp=full,
                    treasury_old_grid_mid_pp=mid,
                    spx_old_grid_mid_pp=control_spx,
                    grid_effect_pp=newsk - full,
                    mid_convention_pp=full - mid,
                    rate_effect_pp=mid - control_spx,
                    residual_pp=control_spx - refnew[j],
                    grid_call=tc,
                    grid_put=tp,
                    mid_call=mc,
                    mid_put=mp,
                    control_call=sc,
                    control_put=sp,
                )
                sensitivity.append(
                    dict(
                        market=m,
                        date=date,
                        expiry=b.expiry,
                        days=nt * 365,
                        r=b.r,
                        r_spx=si.iloc[j].r,
                        S=b.S,
                        S_spx=si.iloc[j].S,
                        treasury_skew_pp=newsk,
                        spx_skew_pp=sk_spx,
                        difference_pp=sk_spx - newsk,
                        treasury_call=nc,
                        treasury_put=np_,
                        spx_call=cr,
                        spx_put=pr,
                        common_contracts=len(set(sr.contract) & set(nq.contract)),
                        treasury_n=len(nq),
                        spx_n=len(sr),
                    )
                )
            skews.append(rec)
    for name, frame in (
        ("slices", pd.concat(slices)),
        ("spots", pd.DataFrame(spots)),
        ("skews", pd.DataFrame(skews)),
        ("spx_sensitivity", pd.DataFrame(sensitivity)),
        ("spx_contracts", pd.concat(matched)),
    ):
        frame.to_csv(HERE / (name + ".csv"), index=False)
    k = pd.DataFrame(skews)
    g = k[k.asset == "GLD"]
    print("K2 exceptions", [v for v in spots if not v["K2"]])
    print("K3 maximum absolute difference", g.gap_pp.abs().max())
    print(
        g.loc[
            g.gap_pp.abs() > 0.3,
            [
                "date",
                "new_days",
                "gap_pp",
                "grid_effect_pp",
                "mid_convention_pp",
                "rate_effect_pp",
                "residual_pp",
            ],
        ].to_string(index=False)
    )
    print(
        "K4",
        pd.concat(matched).avg_change_pp.abs().max(),
        pd.DataFrame(sensitivity).difference_pp.abs().max(),
    )
    print("K5 verified 19 unaffected designs and exact quote rows")
    print(k.groupby(["asset", "bucket"]).fall_pp.agg(["mean", "size"]))
    print(k[k.old_class != k.new_class][["market", "old_class", "new_class"]].drop_duplicates())


if __name__ == "__main__":
    measures(make_design(make_quotes()))
