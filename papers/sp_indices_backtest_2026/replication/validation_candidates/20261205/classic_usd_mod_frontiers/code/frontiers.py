"""Solve matched constrained frontiers for Classic USD Moderate, EX."""
import argparse
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from inputs import ALPHA, SP, prepare


def array(frame):
    return frame.to_numpy(dtype=float)


class Frontier:
    """Keep every eligible asset and use the same workbook bounds in each conic problem."""
    def __init__(self, assets, covariance, loadings, limits, alpha_share, cap, measure):
        self.a = assets
        self.g = array(loadings.loc[assets.index])
        self.lo = array(limits["min"])
        self.hi = array(limits["max"]).copy()
        self.hi[limits.index.get_loc("SP sleeve")] = cap
        self.minw = array(assets["floor"])
        self.b = array(assets.benchmark)
        self.mu = array(assets.mu0 + alpha_share * assets.sp_alpha)
        self.cov = array(covariance.loc[assets.index,assets.index])
        eigen, vectors = np.linalg.eigh(self.cov)
        if eigen.min() < -1e-12: raise ValueError("Non-PSD risk matrix")
        self.root = np.sqrt(np.maximum(eigen,0))[:,None]*vectors.T
        # Eliminate only positions mathematically fixed at zero by a zero group cap.
        # Keep their economics, benchmark entries and exact zero weights in all outputs.
        locked = np.any(self.g[:,self.hi==0] > 0,axis=1)
        assert (self.g>=0).all() and (self.minw>=0).all() and np.all(self.minw[locked]==0)
        x = cp.Variable(int((~locked).sum()))
        self.w = np.eye(len(assets))[:,~locked] @ x
        self.measure = measure
        self.risk = cp.norm(100 * self.root @ (self.w-self.b if measure=="te" else self.w),2)
        ret = 100*self.mu@self.w
        group = self.g.T @ self.w
        live = np.any(self.g[~locked,:]>0,axis=0)
        assert np.all(self.lo[~live]<=0)
        self.cons = [cp.sum(x)==1, x>=self.minw[~locked], group[live]>=self.lo[live], group[live]<=self.hi[live]]
        self.budget = cp.Parameter(nonneg=True)
        self.ret_floor = cp.Parameter()
        self.problems = {
            "maxret": cp.Problem(cp.Maximize(ret),self.cons+[self.risk<=self.budget]),
            "minrisk": cp.Problem(cp.Minimize(self.risk),self.cons),
            "min_at_return": cp.Problem(cp.Minimize(self.risk),self.cons+[ret>=self.ret_floor]),
            "max_unbounded": cp.Problem(cp.Maximize(ret),self.cons),
        }
    def solve(self, name, target=None, solver="CLARABEL"):
        if name=="maxret": self.budget.value=100*target
        if name=="min_at_return": self.ret_floor.value=100*target
        prob=self.problems[name]
        opts = dict(tol_gap_abs=5e-9,tol_gap_rel=1e-9,tol_feas=5e-10,max_iter=350) if solver=="CLARABEL" else {}
        prob.solve(solver=solver, **opts)
        if prob.status!=cp.OPTIMAL:
            raise ValueError(f"{solver} {self.measure} {name} {target}: {prob.status}")
        w=np.asarray(self.w.value).ravel()
        vol=np.linalg.norm(self.root@w)
        te=np.linalg.norm(self.root@(w-self.b))
        ret=w@self.mu
        group=self.g.T@w
        errs=[abs(w.sum()-1),np.max(self.minw-w),np.max(self.lo-group),np.max(group-self.hi)]
        if name=="maxret": errs.append((te if self.measure=="te" else vol)-target)
        if name=="min_at_return": errs.append(target-ret)
        if max(errs)>3e-7 or not np.isfinite(w).all(): raise ValueError(f"Constraint violation {errs}")
        return dict(expected_return=ret,volatility=vol,tracking_error=te,active_return=ret-self.b@self.mu,
                    max_violation=max(errs),status=prob.status), pd.Series(w,index=self.a.index)


def run(out):
    a=pd.read_csv(out/"asset_inputs.csv",index_col=0)
    meta=json.loads((out/"inputs.json").read_text())
    cov=pd.read_csv(out/"covariance_annual.csv",index_col=0)
    alt=pd.read_csv(out/"covariance_residual_sensitivity.csv",index_col=0)
    mats={s:(pd.read_csv(out/f"group_loadings_{s}.csv",index_col=0),
             pd.read_csv(out/f"group_limits_{s}.csv",index_col=0)) for s in meta["te"]}
    ords=a.index[~a.index.isin(SP)]
    benchvol=np.sqrt(a.benchmark@cov@a.benchmark)
    benchret=a.benchmark@a.mu0
    meta.update(benchmark_vol=benchvol,benchmark_return=benchret)
    cases=[("No SP",0.,0.,ords)]+[(f"SP alpha {k:.0%}",k,.1,a.index) for k in ALPHA]
    gs,ls=mats["S1"]
    keys, weightrows, each, curve,endpoints=[],[],[],[],[]
    def save(case,model,policy,key,measure,target,metrics,w):
        index=dict(case=case,risk_model=model,policy=policy,point=key,measure=measure,target=target)
        sparse=w.reindex(a.index,fill_value=0)
        keys.append({**index,**metrics,"sp_weight":sparse.loc[SP].sum()})
        weightrows.append({**index,**sparse.to_dict()})
    for measure in ["vol","te"]:
        models={name:Frontier(a.loc[rows],cov,gs,ls,k,cap,measure) for name,k,cap,rows in cases}
        bounds=[]
        for name,model in models.items():
            low,low_w=model.solve("minrisk")
            high,_=model.solve("max_unbounded")
            col="volatility" if measure=="vol" else "tracking_error"
            bounds.append((low[col],high[col]))
            endpoints.append(dict(case=name,measure=measure,**low,**{k:low_w.get(k,0.) for k in SP}))
        start=max(x[0] for x in bounds)
        finish=max(x[1] for x in bounds) if measure=="vol" else .015
        targets=[t for t in [.07,.075,.08,benchvol] if start<t<finish] if measure=="vol" else list(meta["te"].values())
        targets=np.unique(np.r_[np.linspace(start+1e-4,finish,45),targets])
        meta[f"{measure}_shared_minimum"]=start
        for i,(name,model) in enumerate(models.items()):
            extra=np.linspace(bounds[i][0]+1e-4,start,15) if start-bounds[i][0]>.0002 else []
            for t in np.unique(np.r_[extra,targets]):
                vals,w=model.solve("maxret",t)
                curve.append(dict(case=name,measure=measure,target=t,**vals,sp_weight=w.reindex(SP,fill_value=0).sum()))
                each.append(dict(case=name,measure=measure,target=t,**w.reindex(a.index,fill_value=0).to_dict()))
                if measure=="vol" and t==benchvol:
                    save(name,"orthogonal","S1","policy_vol","vol",t,vals,w)
                elif measure=="vol" and t in [.07,.075,.08]:
                    save(name,"orthogonal","S1",f"vol_{100*t:g}pct","vol",t,vals,w)
            if measure=="vol":
                vals,w=model.solve("min_at_return",benchret)
                save(name,"orthogonal","S1","policy_return","return",benchret,vals,w)
    # All three official sheets are solved separately even when their published bounds coincide.
    for name,k,cap,rows in cases:
        for sheet,t in meta["te"].items():
            gs,ls=mats[sheet]
            m=Frontier(a.loc[rows],cov,gs,ls,k,cap,"te")
            vals,w=m.solve("maxret",t)
            save(name,"orthogonal",sheet,sheet+"_TE","te",t,vals,w)
        for measure,t,key in [("vol",.075,"vol_7.5pct"),("vol",benchvol,"policy_vol"),("te",.005,"S1_TE")]:
            m=Frontier(a.loc[rows],alt,*mats["S1"],k,cap,measure)
            vals,w=m.solve("maxret",t)
            save(name,"correlated","S1",key,measure,t,vals,w)
    keypd=pd.DataFrame(keys)
    weights=pd.DataFrame(weightrows)
    # Benchmark all changes against the baseline solved on precisely the same constraints.
    join=["risk_model","policy","point","measure","target"]
    base=keypd.query("case=='No SP'").set_index(join)
    keypd=keypd.join(base[["expected_return","volatility","tracking_error"]].add_prefix("baseline_"),on=join,validate="many_to_one")
    keypd["gain_bp"]=1e4*(keypd.expected_return-keypd.baseline_expected_return)
    keypd["risk_saving_bp"]=1e4*(keypd.baseline_volatility-keypd.volatility)
    curve=pd.DataFrame(curve)
    curve=curve.join(curve.query("case=='No SP'").set_index(["measure","target"]).expected_return.rename("baseline_return"),
                     on=["measure","target"],validate="many_to_one")
    curve["gain_bp"]=1e4*(curve.expected_return-curve.baseline_return)
    assert curve.loc[curve.target>=curve.measure.map({"vol":meta["vol_shared_minimum"]+1e-4-1e-10,
                                                     "te":meta["te_shared_minimum"]+1e-4-1e-10}),"gain_bp"].notna().all()
    assert curve.gain_bp.min()>-.005
    assert keypd[keypd.measure!="return"].gain_bp.min()>-.005
    assert keypd[keypd.measure=="return"].risk_saving_bp.min()>-.005
    for _,series in curve.groupby(["case","measure"]):
        assert series.sort_values("target").expected_return.diff().min()>=-1e-7
    keypd.to_csv(out/"matched_results.csv",index=False)
    weights.to_csv(out/"matched_weights.csv",index=False)
    curve.to_csv(out/"frontiers.csv",index=False)
    pd.DataFrame(each).to_csv(out/"frontier_weights.csv",index=False)
    pd.DataFrame(endpoints).to_csv(out/"minimum_risk_points.csv",index=False)
    # Zero-cap replication with all 19 assets. Inputs use exact zero floors and zero benchmark SP weights.
    deviations=[]
    for _,row in base.reset_index().query("risk_model=='orthogonal' and measure!='return'").iterrows():
        m=Frontier(a,cov,*mats[row.policy],1.,0.,row.measure)
        vals,w=m.solve("maxret",row.target)
        deviations.append(abs(vals["expected_return"]-row.expected_return))
        assert abs(w.loc[SP]).max()<2e-7
    meta["zero_cap_max_return_difference"]=max(deviations)
    assert max(deviations)<1e-7
    meta["max_constraint_violation"]=max(curve.max_violation.max(),keypd.max_violation.max())
    meta["comparison_bounds_identical"]=all(gs.equals(mats["S1"][0]) and ls.equals(mats["S1"][1]) for gs,ls in mats.values())
    meta["n_frontier_points"]=len(curve)
    (out/"run.json").write_text(json.dumps(meta,indent=2))
    print(keypd.query("risk_model=='orthogonal'")[["case","point","expected_return","volatility","tracking_error","gain_bp","sp_weight"]].round(6).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rosaa",type=Path,help="Packaged Rosaa snapshot (defaults to the paper copy)")
    parser.add_argument("--paper",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--parquet-site",type=Path)
    parser.add_argument("--from-prepared",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.from_prepared: prepare(args.rosaa or args.paper / "replication/rosaa_snapshot",args.paper,args.out,args.parquet_site)
    run(args.out)

