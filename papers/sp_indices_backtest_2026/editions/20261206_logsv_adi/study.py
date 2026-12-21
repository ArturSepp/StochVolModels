"""Three-date issue comparison using the installed wheel's two-dimensional Douglas ADI step."""
import json,sys,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from stochvolmodels.pricers import accumulator as engine
from stochvolmodels.products.accumulator import AccumulatorState
from rotated import native_check,issue_law
from inputs import DAYS,NAMES,SIDES,inputs,load

def setup_local(project,data,i,horizon):
    support=project/'editions/20261206_review_stage7/driver'
    sys.path[:0]=[str(support),str(project/'replication')]
    import price_fee
    price_fee.SNAPSHOTS=data[2]
    return price_fee.model_for(i,horizon)

def one(p,data,fit_root,out,day,name,mesh):
    j,terms,rows,k,iv,fwds,discounts,q=inputs(data,day,name)
    fit=json.loads((fit_root/(day+'_'+name+'.json')).read_bytes())
    par=fit['params'];native=native_check(par,k,mesh)
    native['fourier_gap_iv_bp']=float(1e4*max(abs(np.array(native['iv'])-fit['fourier_iv'])))
    native['market_gap_iv_bp']=float(1e4*max(abs(np.array(native['iv'])-iv)))
    pair=[]
    for t,side in zip(terms,SIDES):
        row=rows.loc[side];i=int(row.market_id);m=setup_local(p,data,i,(row.maturity-row.issue).days)
        state=AccumulatorState.at_issue(t,day)
        args=dict(discount_factors=np.exp(-row.rate*t.payment_times),discount_currency='USD',config=engine.AccumulatorPdeConfig(max_refinements=4))
        def lv(k):
            val=engine.value_accumulator(t,state,m,strike_ratio=k,**args)
            if val.status!='ok':raise ArithmeticError(val)
            return val.value
        price,strike,diag=issue_law(par,q,t,fwds,discounts,mesh,float(row.fee_strike))
        lv_k=float(row.fee_strike);lv_at_lv=lv(lv_k)
        assert abs(lv_at_lv+2)<.005
        pair.append(dict(side=side,local_strike=lv_k,adi_strike=strike,delta_strike_bp=(strike-lv_k)*1e4,
            local_pv_at_local=lv_at_lv,adi_pv_at_local=price(lv_k),local_pv_at_adi=lv(strike),adi_pv_at_adi=price(strike),
            barrier_ratio=t.barrier/t.original_spot,fixings=len(t.fixing_times),payments=len(t.payment_times),**diag))
    res=dict(day=day,name=name,mesh=mesh,fit=fit,native=native,quote_basis=j['regime'] if name=='NKY' else 'as_of_market',
             fx_loading=q,rows=pair)
    out.mkdir(exist_ok=True,parents=True);(out/(day+'_'+name+'.json')).write_text(json.dumps(res,indent=2,allow_nan=False))
    print(day,name,mesh,[(r['delta_strike_bp'],r['adi_pv_at_local'],r['negative_mass']) for r in pair],flush=True)

if __name__=='__main__':
    p,fit_root,out=map(Path,sys.argv[1:4]);day,name,mesh=sys.argv[4:7]
    one(p,load(p),fit_root,out,day,name,mesh)

