"""Qualification on the archived three-date market pilot. No issued term, fixing or ledger is changed."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd

def calibration(p,j):
    import vanilla_option_pricers as vop
    from stochvolmodels.data.option_chain import OptionChain
    from stochvolmodels.fitters import fit_sparse_local_vol_surface
    from stochvolmodels.pde_solvers import Grid1D
    from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
    from calibrate import NAMES, BASE, native
    from vanilla import simulate
    from svm_brc_sensitivity import vanilla_chain, weekly_mesh
    result=[]
    for idx,name in enumerate(NAMES):
        old=j['fits'][name]
        if old['status']!='ok':
            result.append(dict(name=name,one_status=old['status'],two_status='unavailable'));continue
        times=np.array([180,360])/365
        curve=np.asarray(j['forwards'])[:,idx]
        forwards=np.exp(np.interp(times,j['times'],np.log(curve)))
        pairs=[native(j,name,d,BASE) for d in (180,360)]
        strikes=[k*f for (k,_),f in zip(pairs,forwards)]
        sides=[np.where(k<1,'P','C') for k,_ in pairs]
        def chain(n):
            return OptionChain(ttms=times[:n],forwards=forwards[:n],discfactors=np.exp(-j['rate']*times[:n]),
                ids=np.array(['6M','12M'])[:n],strikes_ttms=strikes[:n],optiontypes_ttms=sides[:n],mid_ivs=[v for _,v in pairs[:n]])
        first=fit_sparse_local_vol_surface(chain(1),grid_size=old['grid'])
        gap=float(max(abs(first.surface.values[0]-old['vol'])))
        row=dict(name=name,one_status=first.status,one_node_difference=gap,one_grid=old['grid'])
        assert first.status=='ok' and gap<1e-7,(j['day'],name,row)
        try:
            for size in sorted({old['grid'],801}):
                fit=fit_sparse_local_vol_surface(chain(2),grid_size=size)
                if fit.status=='ok':break
            row.update(two_status=fit.status,grid=size,max_refined_iv_bp=max(float(max(abs(v))) for v in fit.refined_iv_bp))
        except ValueError as exc:
            row['two_status']=str(exc)
        if row['two_status']=='ok':
            pricer=LocalVolPdePricer(grid=Grid1D.uniform(-2,2,2*size-1))
            probe=np.asarray([native(j,name,d,(70,100,120))[0] for d in (180,360)])
            draws=simulate(fit.surface.grid.nodes,fit.surface.values,probe,16384,7921+idx)
            row['independent_vanillas']=[]
            for n,t in enumerate(times):
                k,iv=native(j,name,(180,360)[n],(70,100,120))
                pde=pricer.price_chain(vanilla_chain(t,k),fit.surface,time_grid=weekly_mesh(t,1.75))[0]
                vega=vop.compute_bsm_slice_vegas(t,1.,k,iv)
                for i,strike in enumerate((70,100,120)):
                    a=draws[:,n,i];se=stderr(a);diff=float(a.mean()-pde[i])
                    row['independent_vanillas'].append(dict(days=(180,360)[n],strike_pct=strike,mc_minus_pde_bp=diff*1e4,se_bp=se*1e4,passed=bool(abs(diff)<=4*se+.0005*vega[i])))
        result.append(row)
    return result

def stderr(a):return float(np.std(a,ddof=1)/np.sqrt(len(a)))

def exposures(p,j):
    from calibrate import NAMES,T,Grid1D,LocalVolSurface
    from pricing import setup
    from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
    from stochvolmodels.pricers.barrier_reverse_convertible import BrcConfig,BrcRequest,value_brc_batch
    from stochvolmodels.pricers.brc_exposures import brc_exposures
    from stochvolmodels.products.barrier_reverse_convertible import BrcTerms,BrcState,TouchState,Monitoring
    laws=[LocalVolSurface([T],Grid1D(np.asarray(j['fits'][n]['x'])),[j['fits'][n]['vol']]) for n in NAMES]
    m,rows,_=setup(j,laws,.4)
    live=[r for r in rows if r['label']=='medium_70' and r['issued'] and r['units']>0 and r['report_unit'] is not None]
    day=pd.Timestamp(j['day'])
    issues=pd.read_parquet(p/'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/brc_issues.parquet')
    issues=issues.query("issued and label=='medium_70'").set_index(pd.to_datetime(issues.loc[issues.issued & (issues.label=='medium_70'),'day']))
    requests=[];nav=j['nav'];u=np.asarray([r['units'] for r in live])
    for r in live:
        original=np.asarray(r['original'])
        terms=BrcTerms(asset_ids=NAMES,fixings=original,barriers=.7*original,face=1.,currency='USD',
            fixing_time=r['time'],payment_time=(pd.Timestamp(r['payment'])-day).days/365,monitoring=Monitoring.SYNCHRONIZED)
        requests.append(BrcRequest(terms=terms,state=BrcState(asof=m.asof,touch=TouchState(r['touch'])),
            discount_factor=r['df'],discount_currency='USD',coupon=float(issues.loc[pd.Timestamp(r['issue']),'fee_coupon'])))
    betas=pd.read_csv(p/'editions/20261206_review_stage5/evidence/annual_estimates.csv')
    beta=betas.query("scenario=='main' and series=='medium_70' and span==120")
    beta=beta.loc[(pd.to_datetime(beta.cutoff)<day)&(beta.year<=day.year)].sort_values('cutoff').tail(1)
    # The source position file stores gross coupon accrual. Convert to the issued fee coupon.
    carrying=[]
    for r in live:
        issued=pd.Timestamp(r['issue'])
        elapsed=(day-issued)/(pd.Timestamp(r['payment'])-issued)
        q=issues.loc[issued]
        carrying.append(r['report_unit']+elapsed*(q.fee_coupon-q.coupon))
    listed=float(u@np.array(carrying))
    header=dict(positions=len(live),funded_lines=j['lines'],nav=nav,cash=j['cash'],priced_carrying_value=listed,
        other_carrying_value=nav-j['cash']-listed,equity_beta=None if beta.empty else float(beta.Equity.iloc[0]),
        beta_cutoff=None if beta.empty else str(beta.cutoff.iloc[0]),regime=j['regime'],reconstructed=j['reconstructed'])
    # A fixed but unpaid claim can remain on the book. Its spot and volatility sensitivities are zero.
    assert len(live)<=j['lines'] and abs(nav-j['cash']-listed)<1e-6,(j['day'],header)
    def paired_stats(v,allowance):
        mean=float(v.mean());se=stderr(v)
        return dict(difference=mean,se=se,allowance=allowance,passed=abs(mean)<=4*se+allowance)
    for level in (1,2,3):
        cfg=BrcConfig(mc=LSVMonteCarloConfig(paths=4096,seed=481,steps_per_year=252),initial_refinement=level,max_refinement=level,keep_groups=True)
        by_step={}
        try:
            for step in (.01,.005):
                risk=brc_exposures(requests,m,spot_bump=step,vol_bump=step,config=cfg)
                s=np.array([[q.spot_groups for q in row] for row in risk])
                v=np.array([[q.vega_groups for q in row] for row in risk])
                by_step[step]=(np.einsum('i,ijn,j->jn',u,s,m.spots)/nav,np.einsum('i,ijn->jn',u,v)/nav)
            marks=[value_brc_batch(requests,replace(m,forward_levels=m.forward_levels*(1+sign*.005)),config=cfg) for sign in (-1,1)]
            if any(x.status!='ok' for row in marks for x in row):raise ValueError('uncertified simultaneous repricing')
            direct=np.sum([units*(b.pv_groups.group_values-a.pv_groups.group_values) for units,a,b in zip(u,*marks)],axis=0)/(.01*nav)
            break
        except ValueError as exc:
            if 'uncertified' not in str(exc) or level==3:raise
    s,v=by_step[.005];sb,vb=by_step[.01]
    per_name=[dict(name=name,spot=float(s[i].mean()),spot_se=stderr(s[i]),vega_1pct_nav=float(v[i].mean()),vega_se=stderr(v[i]),
                 spot_step=paired_stats(sb[i]-s[i],.01),vega_step=paired_stats(vb[i]-v[i],.0001)) for i,name in enumerate(NAMES)]
    from stochvolmodels.pricers.barrier_reverse_convertible import quote_brc_coupon,value_brc
    r=next(req for req,record in zip(requests,live) if record['issue']==j['day'])
    settings=dict(discount_factor=r.discount_factor,discount_currency='USD',config=cfg)
    quote=quote_brc_coupon(r.terms,m,issuance_margin=.02,**settings)
    zero=quote_brc_coupon(r.terms,m,**settings)
    check=value_brc(r.terms,r.state,m,coupon=quote.coupon,**settings)
    assert check.status=='ok' and abs(check.value-.98)<1e-10 and abs(zero.coupon-quote.coupon-.02/r.discount_factor)<1e-10
    return dict(**header,refinement=level,brc_issue_pv_per_face=check.value,per_name=per_name,parallel_delta=float(s.sum(axis=0).mean()),
        parallel_se=stderr(s.sum(axis=0)),parallel_bump=paired_stats(s.sum(axis=0)-direct,.01))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('project',type=Path);ap.add_argument('out',type=Path);ap.add_argument('mode',choices=['calibration','exposures']);ap.add_argument('day');a=ap.parse_args()
    sys.path[:0]=[str(a.project/'editions/20261206_review_stage3'),str(a.project/'replication')]
    with zipfile.ZipFile(a.project/'private/review_stage3_20261206/numerical_run.zip') as z:jobs=json.loads(z.read('jobs.json'))
    j=next(x for x in jobs if x['day']==a.day)
    result=globals()[a.mode](a.project,j)
    a.out.mkdir(parents=True,exist_ok=True);(a.out/(a.mode+'-'+a.day+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(a.mode,a.day,'completed',flush=True)

