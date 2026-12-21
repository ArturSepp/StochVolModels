"""Date- and cashflow-matched European-barrier dealer comparison with a forward-starting Nikkei strike."""
import sys,json,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

def run(p,out):
    rep=p/"replication";sys.path.insert(0,str(rep))
    from svm_brc_inputs import load_market,forward_curve,NAMES
    from svm_brc_fits import surfaces
    from stochvolmodels.models.basket import CorrelatedLocalVolModel
    from stochvolmodels.models.basket.simulation import simulate_block,monitoring_grid
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
    e=rep/"validation_candidates/20261128/estimated_6m_replay/estimated_6m"
    terms=json.loads(Path(__file__).with_name("dealer_inputs.json").read_bytes())["contract"]
    m=load_market(e/"market_cache");d=pd.Timestamp(terms["valuation_date"]);snap=m.panel.loc[d]
    # Subsequent observed spot is checked solely as a contractual reference, never supplied to simulation.
    np.testing.assert_allclose([m.raw.at[pd.Timestamp(terms["initial_fixing_dates"][n]),n] for n in NAMES],
        [terms["published_initial_levels"][n] for n in NAMES],atol=.005,rtol=0)
    key=json.loads((e/"fit_manifest.json").read_bytes())["fit_key"]
    with sqlite3.connect((e/"checkpoints/replay.sqlite3").as_uri()+"?immutable=1&mode=ro",uri=True) as db:
        fs=json.loads(db.execute("select data from fits where key=? and day=?",(key,str(d.date()))).fetchone()[0])
    assert all(fs[n]["status"]=="ok" for n in NAMES)
    risk=np.load(next((e/"checkpoints").glob("weekly_risk*.npz")));i=np.searchsorted(risk["days"],np.datetime64(d),side="right")-1
    assert i>=0 and pd.Timestamp(risk["days"][i])<=d
    fixing=(pd.Timestamp(terms["final_fixing"])-d).days;end=pd.Timestamp(terms["redemption_date"])
    pay=(end-d).days;start=pd.Timestamp(terms["subscription_settlement"])
    t,fw=forward_curve(snap,fixing)
    start_df=np.exp(-snap.rate*(start-d).days/365);pay_df=np.exp(-snap.rate*pay/365)
    accrual=((end.year-start.year)*360+(end.month-start.month)*30+min(30,end.day)-min(30,start.day))/360
    assert terms["strike_ratio"]==1 and terms["coupon_dates"]==[terms["redemption_date"]]
    assert round(100*.0855*accrual,2)==8.24
    rows=[]
    for weight in (.2,.4,.6):
        corr=(risk["correlation"][i]-.4)/.6*(1-weight)+weight
        model=CorrelatedLocalVolModel(asof=str(d.date()),asset_ids=NAMES,currencies=("USD","EUR","JPY"),settlement_currency="USD",
            surfaces=surfaces(fs),curve_times=t,forward_levels=fw,correlation=corr,fx_vols=risk["fx_vol"][i],equity_fx_correlations=risk["equity_fx"][i])
        grid=monitoring_grid(model,[1/365,fixing/365],252);j=np.flatnonzero(grid==1/365).item()
        cfg=LSVMonteCarloConfig(paths=65536,seed=481,steps_per_year=252);loss=[]
        for block in range(16):
            paths=simulate_block(model,grid,cfg,block_id=block,size=4096)
            refs=paths.assets[:,0,:].copy();refs[:,2]=paths.assets[:,j,2]
            ratio=(paths.assets[:,-1,:]/refs).min(axis=1)
            x=np.where(ratio<=terms["barrier_ratio"],1-ratio,0)
            loss.extend(.5*(x[:2048]+x[2048:]))
        x=np.array(loss);se=x.std(ddof=1)/np.sqrt(len(x))
        for fee in (0.,.01,.0157,.02,.032):
            c=((1-fee)*start_df/pay_df-1+x.mean())/accrual
            quoted=terms["coupon_pa"];implied_fee=1-pay_df/start_df*(1-x.mean()+accrual*quoted)
            rows.append(dict(isin=terms["isin"],date=d,monitoring="maturity",corr_weight=weight,fee=fee,model_coupon_pa=c,
                dealer_coupon_pa=quoted,model_minus_dealer_coupon_bp=1e4*(c-quoted),coupon_se_bp=se/accrual*1e4,
                implied_total_margin=implied_fee,implied_margin_se_bp=se*pay_df/start_df*1e4,year_fraction=accrual,
                spot_lag_days=1,paths=65536,asof_risk=str(risk["days"][i])))
    a=pd.DataFrame(rows);a.to_csv(out/"dealer_price.csv",index=False);print(a.query("fee==.02").to_string(index=False))
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

