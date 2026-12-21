"""Value the issued coupon with the public batch pricer on the same shared expiry grid."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
from price_brc import jobs,load_sources

def check(p,ev):
    import svm_brc_pricing as driver
    from svm_brc_inputs import NAMES,TIERS
    from stochvolmodels.products.barrier_reverse_convertible import Monitoring
    market,_,notes,risk,identity=load_sources(p)
    coupons=pd.read_parquet(ev/'issue_coupons.parquet')
    output=[]
    dates=pd.to_datetime(['2010-10-29','2014-04-30','2020-03-31'])
    for task in jobs(p,market,dates,notes,risk,identity):
        day=task[0];spot=market.raw.loc[day,list(NAMES)].to_numpy(float)
        batch=driver.value_brc_batch
        def value_issued(requests,model,config):
            requests=list(requests);issued={}
            for i,r in enumerate(requests):
                if not np.array_equal(r.terms.fixings,spot):continue
                label=next(k for k,(barrier,continuous) in TIERS.items() if
                    np.array_equal(r.terms.barriers,barrier*spot) and
                    continuous==(r.terms.monitoring==Monitoring.SYNCHRONIZED))
                coupon=coupons.loc[(label,day),'candidate_fee_coupon']
                assert np.isfinite(coupon)
                requests[i]=replace(r,coupon=float(coupon));issued[i]=label
            values=list(batch(requests,model,config=config))
            for i,label in issued.items():
                v=values[i];q=requests[i]
                if v.status!='ok' or abs(v.value-.98)>2e-12:raise ValueError((day,label,v))
                output.append(dict(date=day,series=label,coupon=q.coupon,redemption=v.redemption_pv,
                    investor_value_per_100=100*v.value,target_per_100=98,absolute_error_per_100=100*abs(v.value-.98)))
            return values
        driver.value_brc_batch=value_issued
        try:driver.price_day(task)
        finally:driver.value_brc_batch=batch
    panel=pd.DataFrame(output)
    assert len(panel)==12 and not panel.duplicated(['date','series']).any()
    panel.to_csv(ev/'coupon_target_pilot.csv',index=False)
if __name__=='__main__':
    p,ev=map(Path,sys.argv[1:])
    sys.path.insert(0,str(p/'replication'))
    check(p,ev)

