"""Verify that the identity block draw uses exactly the same dated estimator."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from matf import setup,family_fit
def run(p,out):
    prior,books,_,inputs,refs=setup(p)
    g=books["estimated_6m"].query("basis=='cash_backed' and composition=='individual'").pivot(index="date",columns="series",values="nav")
    cov=pd.read_parquet(out/"covered_daily.parquet").pivot(index="date",columns="series",values="nav")
    y=np.log(g.join(cov).loc[inputs.index]).diff().sub(inputs.usd_log_cash,axis=0)
    row=refs.query("holding_year==2026 and beta_span==120").iloc[0]
    ix=inputs.loc[row.anchor_date:row.fit_date].index;f=prior.old.FACTORS
    x=inputs.loc[ix,f].copy();x.iloc[0]=0.
    synthetic=100*np.exp(x.cumsum())
    fam={**prior.old.FAMILIES,"Covered decumulator":list(cov.columns)}
    rows=[]
    for family,members in fam.items():
        r=pd.read_csv(out/("fits_covered.csv" if family.startswith("Covered") else "fits_main.csv")).query("year==2026 and span==120").set_index("series")
        yy=y.loc[ix,members].copy();yy.iloc[0]=np.nan
        b,_,a=family_fit(prior,synthetic,yy,120)
        diff=np.max(np.abs(b-r.loc[members,f]))
        alpha=np.max(np.abs(a-r.loc[members,"alpha"]))
        assert diff<1e-6 and alpha<1e-7,(family,diff,alpha)
        rows.append(dict(family=family,max_beta_difference=diff,max_alpha_difference=alpha))
    pd.DataFrame(rows).to_csv(out/"identity_draw.csv",index=False)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

