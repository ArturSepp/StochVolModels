"""Revalue six dated accrual issue quotes and compare density deltas with two independent central bumps."""
from dataclasses import replace
import json
import pickle
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from stochvolmodels.pricers import accumulator as engine
from stochvolmodels.products.accumulator import AccumulatorState
p,work=map(Path,sys.argv[1:]);sys.path[:0]=[str(work),str(p/'replication')]
import price_fee
price_fee.init_worker(work)
with (work/'mapping.pkl').open('rb') as stream: ids=pickle.load(stream)['estimated_6m']
issued=pd.read_parquet(p/'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/accrual_issues.parquet').query("issued and name=='NKY'").copy()
issued['issue']=pd.to_datetime(issued.issue)
out=[]
with sqlite3.connect((work/'fee.sqlite').as_uri()+'?mode=ro',uri=True) as db:
    for target in pd.to_datetime(['2010-10-29','2020-03-31','2026-10-30']):
        for side,subset in issued.groupby('side'):
            row=subset.iloc[np.abs(subset.issue-target).argmin()]
            terms,day,end=price_fee.TERMS[row.trade_id];i=ids[row.issue,'NKY']
            model=price_fee.model_for(i,(end-day).days)
            strike,=db.execute('select strike from quotes where trade_id=? and market_id=?',(row.trade_id,i)).fetchone()
            state=AccumulatorState.at_issue(terms,model.asof)
            args=dict(strike_ratio=strike,discount_currency='USD',discount_factors=np.exp(-price_fee.SNAPSHOTS[i][5]*terms.payment_times),
                config=engine.AccumulatorPdeConfig(max_refinements=4))
            def pv(shock):
                market=replace(model,forward_levels=model.forward_levels*(1+shock))
                mark=engine.value_accumulator(terms,state,market,**args)
                if mark.status!='ok':raise ValueError(mark.status)
                return mark.value
            delta=engine.accumulator_spot_delta(terms,state,model,**args)
            bumps=[(pv(b)-pv(-b))/(2*b) for b in (2e-5,1e-5)]
            converted=delta*model.spots[0]
            error=pv(0)+.02*terms.notional
            out.append(dict(issue=str(row.issue.date()),target=str(target.date()),side=str(side),value_minus_target=error,
                delta_per_native_spot=delta,dollar_delta=converted,bump_dollar_deltas=bumps,
                passed=bool(abs(error)<.005 and all(abs(converted-d)<=.006*max(abs(d),1)+.02 for d in bumps))))
(work/'independent.json').write_text(json.dumps(out,indent=2))
assert len(out)==6 and all(x['passed'] for x in out),out

