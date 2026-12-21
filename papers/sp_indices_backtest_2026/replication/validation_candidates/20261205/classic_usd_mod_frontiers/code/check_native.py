"""Verify selected allocations against OptimalPortfolios' native mandate solvers."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from optimalportfolios import (Constraints, GroupLowerUpperConstraints, ConstraintEnforcementType,
                               wrapper_maximise_alpha_over_tre, wrapper_max_return_target_vol)
from inputs import SP


def check(out):
    a=pd.read_csv(out/"asset_inputs.csv",index_col=0)
    results=pd.read_csv(out/"matched_results.csv")
    weights=pd.read_csv(out/"matched_weights.csv")
    checks=[]
    for row in results[results.measure!="return"].itertuples():
        d=weights[(weights["case"]==row.case)&(weights.point==row.point)&(weights.risk_model==row.risk_model)]
        assert len(d)==1
        published=d[a.index].iloc[0]
        ix=a.index[~a.index.isin(SP)] if row.case=="No SP" else a.index
        covfile="covariance_annual.csv" if row.risk_model=="orthogonal" else "covariance_residual_sensitivity.csv"
        cov=pd.read_csv(out/covfile,index_col=0).loc[ix,ix]
        g=pd.read_csv(out/f"group_loadings_{row.policy}.csv",index_col=0).loc[ix]
        lim=pd.read_csv(out/f"group_limits_{row.policy}.csv",index_col=0)
        active=g.columns[g.ne(0).any()]
        g=g[active]
        gc=GroupLowerUpperConstraints(group_loadings=g,group_min_allocation=lim.loc[active,"min"],
                                      group_max_allocation=lim.loc[active,"max"])
        con=Constraints(min_weights=a.loc[ix,"floor"],constraint_enforcement_type=ConstraintEnforcementType.FORCED_CONSTRAINTS,
                        group_lower_upper_constraints=gc,tracking_err_vol_constraint=row.target if row.measure=="te" else None)
        alpha_share=float(row.case.split()[-1][:-1])/100 if row.case!="No SP" else 0.
        mu=a.loc[ix,"mu0"]+alpha_share*a.loc[ix,"sp_alpha"]
        bench=a.loc[ix,"benchmark"]
        if row.measure=="te":
            w,o=wrapper_maximise_alpha_over_tre(pd_covar=cov,alphas=mu,benchmark_weights=bench,
                                                constraints=con,weights_0=bench)
        else:
            w,o=wrapper_max_return_target_vol(pd_covar=cov,expected_returns=mu,target_vol=row.target,constraints=con,
                                              weights_0=bench)
        assert o.accepted,(row.case,row.point,o.status,o.reason)
        assert set(w.index)==set(ix)
        wr=w.loc[ix] if row.measure=="vol" else w.loc[ix]-bench
        risk=float(np.sqrt(wr@cov@wr))
        diff=float(w@mu-row.expected_return)
        checks.append(dict(case=row.case,point=row.point,risk_model=row.risk_model,status=o.status,
                           return_difference_bp=1e4*diff,risk_minus_cap_bp=1e4*(risk-row.target),
                           largest_weight_difference_pp=100*(w-published.loc[ix]).abs().max()))
        assert abs(diff)<5e-6 and risk<row.target+3e-6,(row.case,row.point,diff,risk,row.target)
    frame=pd.DataFrame(checks)
    frame.to_csv(out/"native_solver_checks.csv",index=False)
    print("Accepted native checks",len(frame),frame.iloc[:,4:].abs().max().to_dict())


if __name__=="__main__":
    check(Path(sys.argv[1]))

