"""Check rankings with the finer grid and independent analytical or PDE prices."""

from pathlib import Path
import numpy as np
import pandas as pd
from .fit import HERE, NAME, BASE, case_file, read, write, check, core, study, hf
from .compare import frame, save, audit, OLD, NEW


def run_local():
    audit.verify_hashes(HERE / "comparison_checks.json")
    old = read(BASE / "fits.json")["fits"]
    panel = frame(HERE / "panel.csv")
    panel = panel[panel.scenario != "spx_only"].copy()
    ref = []
    for market, group in panel.groupby("market"):
        surf = core.surface(study.HERE, market)
        mid = surf.selected.mid_iv.to_numpy()
        v = surf.selected.weight.to_numpy()
        np.testing.assert_allclose(v.sum(), 1.0, rtol=0, atol=1.0e-13)
        for x in group.itertuples():
            fit = (
                read(case_file(market, "options"))
                if x.model == NAME and x.scenario == NEW
                else old[market + "/" + x.model]
            )

            def weighted(key):
                return 100 * np.sqrt(v @ np.square(np.array(fit[key]) - mid))

            a, b, c = weighted("iv"), weighted("iv_finer"), weighted("reference_iv")
            np.testing.assert_allclose(
                [a, b], [x.rmse_pp, fit["rmse_pp_finer"]], atol=1.0e-10, rtol=0
            )
            check(fit["shape"] and fit["method"] in ("Analytical", "PDE"), market)
            ref.append(
                dict(
                    scenario=x.scenario,
                    market=market,
                    model=x.model,
                    asset=x.asset,
                    method=fit["method"],
                    date=x.date,
                    rmse_pp=a,
                    finer=b,
                    independent=c,
                    rank=x.rank_rmse_pp,
                )
            )
    df = pd.DataFrame(ref)
    cols = ["rmse_pp", "finer", "independent"]
    agg = df.groupby(["scenario", "model"])[cols].mean()
    for col in cols:
        df[col + "_rank"] = df.groupby(["scenario", "market"])[col].rank(method="min").astype(int)
        agg[col + "_rank"] = agg.groupby("scenario")[col].rank(method="min").astype(int)
    check(df["rank"].equals(df.rmse_pp_rank) and len(df) == 532, "Ranking replay")
    print(agg.loc[NEW].sort_values("rmse_pp").round(7).to_string())
    for col in cols[1:]:
        move = df[df[col + "_rank"] != df["rank"]]
        print(col, "inconsistent ranks", len(move), move.market.unique().tolist())
    dif = df[df.model == NAME].pivot(index="market", columns="scenario", values=cols)
    shifts = pd.DataFrame({f: dif[f][NEW] - dif[f][OLD] for f in cols})
    print(shifts.mean())
    print("Largest absolute disagreement on change", shifts.sub(shifts.rmse_pp, axis=0).abs().max())
    out = [save(df, "pricing_ranks"), save(agg.reset_index(), "pricing_summary")]
    write(
        HERE / "pricing_checks.json",
        dict(
            inputs=hf.digests(
                [
                    Path(__file__),
                    HERE / "comparison_checks.json",
                    BASE / "fits.json",
                    *[case_file(m, "options") for m in df.market.unique()],
                ]
            ),
            outputs=hf.digests(out),
        ),
    )


if __name__ == "__main__":
    run_local()
