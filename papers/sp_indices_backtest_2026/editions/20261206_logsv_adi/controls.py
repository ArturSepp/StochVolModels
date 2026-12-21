"""Flat-volatility limit against the independent local-vol solver and wider-domain stress checks."""
import json,sys
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from stochvolmodels.pricers import accumulator as engine
from stochvolmodels.products.accumulator import AccumulatorState
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from inputs import inputs,load
from study import setup_local,one
from rotated import issue_law

def flat(p,data):
    j,terms,rows,k,iv,forwards,df,q=inputs(data,'2010-10-29','NKY')
    result=[]
    for t in terms:
        row=rows.loc[t.direction.value];i=int(row.market_id)
        model=setup_local(p,data,i,(row.maturity-row.issue).days)
        old=model.surfaces[0];s0=.22
        model=replace(model,surfaces=(LocalVolSurface(old.times,old.grid,np.full_like(old.values,s0)),))
        args=dict(discount_currency='USD',discount_factors=np.exp(-row.rate*t.payment_times),
            config=engine.AccumulatorPdeConfig(max_refinements=4))
        local=engine.quote_accumulator_strike(t,model,target_pv=-2.,**args)
        assert local.status=='ok'
        price,strike,diag=issue_law([s0,0.,0.],q,t,forwards,df,'finer',local.strike_ratio)
        result.append(dict(side=t.direction.value,flat_vol=s0,local_strike=local.strike_ratio,adi_strike=strike,
            strike_gap_bp=(strike-local.strike_ratio)*1e4,pv_gap=price(local.strike_ratio)+2,**diag))
    return result

def wide(task):
    p,root,n=task
    one(p,load(p),root/'fits',root/'wide','2020-03-31',n,'wide')
if __name__=='__main__':
    p,root=map(Path,sys.argv[1:3])
    (root/'flat.json').write_text(json.dumps(flat(p,load(p)),indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(wide,[(p,root,n) for n in ('SPX','SX5E','NKY')]))

