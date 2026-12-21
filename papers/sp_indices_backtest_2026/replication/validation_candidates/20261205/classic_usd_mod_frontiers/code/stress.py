"""Apply the selected starting weights to two historical USD monthly paths without rebalancing."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def replay(rosaa, paper, out):
    assets=pd.read_csv(out/"asset_inputs.csv",index_col=0)
    weights=pd.read_csv(out/"matched_weights.csv")
    weights=weights.loc[weights.risk_model.eq("orthogonal")]
    sp=["medium_70","accumulator_medium","decumulator_medium"]
    archive=paper/"replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet"
    rec=pd.read_parquet(archive,columns=["date","series","composition","basis","nav"])
    nav=rec.query("series in @sp and composition=='individual' and basis=='cash_backed'").pivot(index="date",columns="series",values="nav")
    monthly_sp=nav.groupby(nav.index.to_period("M")).last().pct_change(fill_method=None)
    usd=pd.read_excel(rosaa/"resources/global_saa_universe_data_cmas_usd_2026q3.xlsx",sheet_name="total_returns",index_col=0)
    usd.index=pd.DatetimeIndex(usd.index).to_period("M")
    ret=usd.loc[:,assets.index.drop(sp)].join(monthly_sp,how="inner").loc[:,assets.index]
    result=[]
    for start,end in [("2020-01-31","2020-03-31"),("2024-01-31","2025-01-31")]:
        assert start in nav.index and end in nav.index
        months=pd.period_range(pd.Timestamp(start).to_period("M")+1,pd.Timestamp(end).to_period("M"),freq="M")
        segment=ret.loc[months]
        assert segment.notna().all().all() and (segment>-1).all().all()
        growth=np.vstack([np.ones(len(assets)),(1+segment).cumprod().to_numpy()])
        np.testing.assert_allclose(growth[-1,-3:],nav.loc[end,sp]/nav.loc[start,sp],atol=1e-10)
        for row in weights.to_dict("records"):
            w=np.array([row[k] for k in assets.index])
            p=growth@w
            result.append(dict(start=start,end=end,closes=len(p),point=row["point"],case=row["case"],
                               window_return=p[-1]/p[0]-1,monthly_max_drawdown=(p/np.maximum.accumulate(p)-1).min()))
    pd.DataFrame(result).to_csv(out/"stress_windows.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosaa",type=Path,help="Packaged Rosaa snapshot (defaults to the paper copy)")
    for name in ["paper","out"]: parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    replay(args.rosaa or args.paper / "replication/rosaa_snapshot",args.paper,args.out)

