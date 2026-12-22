"""Reconcile the three K3 exceptions without changing the selected quotes.

Use the *existing* GMM adjacent-step CRR pricer as a diagnostic, with no cash.
The primary conversion always uses the cash FD engine.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import brentq, root
from scipy.special import ndtr
from papers.risk_premia_gmm.replication import tlt_exercise as ex
from papers.risk_premia_gmm.replication.short_expiry_inputs import ivs
from .inputs import HERE, ORIGINAL, require
from .assemble import pair, load_market


def diagnose(rec):
    folder, _, meta = load_market(rec.market, "spx")
    m = meta.loc[meta.expiry == rec.new_expiry].iloc[0]
    t, r = m.ttm, m.r
    old = ORIGINAL[(ORIGINAL.market == rec.market) & (abs(ORIGINAL.ttm - t) < 1e-10)]
    raw = (
        pd.read_parquet(folder / (m.expiry + ".parquet"))
        .set_index("contract")
        .loc[old.contract]
        .reset_index()
    )
    pairs = pd.read_csv(folder / "pairs.csv").query("expiry==@m.expiry")
    empty = np.array([], float)
    spots = []
    for a in pairs.itertuples():

        def fun(x):
            S, v = x
            return [
                np.mean(
                    [
                        ex.escrow_tree(S, a.strike, t, r, v, sign, empty, empty, n)
                        for n in (600, 601)
                    ]
                )
                - p
                for sign, p in [(1, a.call), (-1, a.put)]
            ]

        opt = root(fun, [a.spot, a.iv], tol=1e-10)
        require(max(abs(opt.fun)) < 1e-7, "Tree spot")
        spots.append(opt.x[0])
    S = float(np.median(spots))

    def reprice(q, s, model):
        q = q.copy()
        q["forward_price"] = s / m.D
        sign = np.where(q.optiontype.eq("C"), 1.0, -1.0)
        p = [
            ex.conversion(s, k, t, r, side, mid, empty, empty, model=model, fine=True)[
                "european_mid"
            ]
            for k, side, mid in zip(q.strike, sign, q.american_mid, strict=True)
        ]
        q["mid_iv"] = ivs(np.array(p) / s, q.strike.to_numpy() * m.D / s, t, sign)
        return q

    tree = reprice(raw, S, "escrow")
    val, call, put = pair(tree, True)
    row = dict(
        date=m.date,
        expiry=m.expiry,
        target=rec.control_pp,
        spx_fd=rec.spx_old_grid_mid_pp,
        spx_crr=val,
        tree_call=call,
        tree_put=put,
        tree_spot=S,
        fd_spot=m.S,
        lowest_pair_spot=pairs.spot.min(),
        highest_pair_spot=pairs.spot.max(),
        n_pairs=len(pairs),
    )
    if abs(rec.residual_pp) > 0.3:
        q = raw.loc[
            (raw.optiontype.eq("C") & raw.strike.eq(rec.control_call))
            | (raw.optiontype.eq("P") & raw.strike.eq(rec.control_put))
        ].copy()
        require(len(q) == 2, "K3 strikes")

        def difference(s):
            return pair(reprice(q, s, "cash"), True)[0] - rec.control_pp

        required = brentq(difference, m.S - 0.35, m.S + 0.35, xtol=1e-9)
        # Confirm the two nearest strikes stay the same around the implied displacement.
        new = reprice(raw, required, "cash")
        test, c, p = pair(new, True)
        row.update(
            required_spot=required,
            check_skew=test,
            check_call=c,
            check_put=p,
            skew_at_min_spot=difference(pairs.spot.min()) + rec.control_pp,
            skew_at_max_spot=difference(pairs.spot.max()) + rec.control_pp,
        )
        std = raw.mid_iv.to_numpy() * np.sqrt(t)
        raw["delta"] = ndtr(
            np.log(raw.forward_price / raw.strike) / std + std / 2
        ) - raw.optiontype.eq("P").astype(float)
        raw["tree_iv"] = tree.mid_iv
        raw["spot_shifted_iv"] = new.mid_iv
        raw.to_csv(HERE / "k3_contract_diagnostic.csv", index=False)
    return row


def main():
    rows = pd.read_csv(HERE / "skews.csv", float_precision="round_trip")
    tasks = [pd.Series(x) for x in rows[rows.gap_pp.abs() > 0.3].to_dict("records")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        d = pd.DataFrame(pool.map(diagnose, tasks))
    d.to_csv(HERE / "k3_diagnostics.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
