"""Classic USD Moderate with production long-only MATF loadings on BRCs and autocalls."""
from pathlib import Path
import sys,json,hashlib,zipfile
import numpy as np
import pandas as pd
P,O=map(lambda a:Path(a).resolve(),sys.argv[1:])
prior=P/'editions/20261206_review_stage5'
R=P/'replication'
V=R/'validation_candidates'
D=V/'20261205/classic_usd_mod_frontiers'
sys.path[:0]=[str(D/'code'),str(prior)]
from frontiers import Frontier
from portfolios import native_check,SP,WINDOWS
AC='autocall'
S=SP+[AC]
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check(x,y,tol=1e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)
def read(k):return pd.read_csv(D/(k+'.csv'),index_col=0,float_precision='round_trip')
def save(df,k):df.to_csv(O/(k+'.csv'))
meta=json.loads((D/'run.json').read_bytes())
def verified(path):
    assert sha(path)==meta['input_sha256'][path.name],path
    return path
q3=verified(R/'rosaa_snapshot/resources/global_saa_universe_data_cmas_usd_2026q3.xlsx')
tabs=pd.read_excel(q3,sheet_name=['y_betas','factor_cmas','x_covar','total_returns','residuals'],index_col=0)
F=tabs['x_covar']
prem=tabs['factor_cmas'].base
f=list(F.index)
a=read('asset_inputs')
inc=list(a.index[:-3]);assert list(a.index[-3:])==SP
cash=meta['usd_cash']
orig=pd.read_csv(verified(V/'20261205/matf_rates_vol_nonpositive/annual_estimates.csv')).query("holding_year==2026 and beta_span==120").set_index('series').loc[SP]
ac=pd.read_csv(O/'annual.csv').query("year==2026 and span==120").set_index('series')
assert ac.cutoff.eq(meta['sp_fit']).all()
orig.loc['medium_70',f]=ac.loc['medium_70',f]
ac=ac.loc[[AC]]
betas=pd.concat([tabs['y_betas'].loc[inc,f],orig[f],ac[f]])
x=pd.read_parquet(verified(V/'20261205/matf_annual/monthly_factors.parquet')).loc[:meta['cma_cut']]
m=pd.read_csv(O/'monthly.csv',parse_dates=['date'],index_col='date')
check(x[f+['usd_log_cash']],m.loc[x.index,f+['usd_log_cash']],1e-12)
hist=pd.read_parquet(verified(V/'20261203/embedded_fee_2pct/estimated_6m/daily.parquet')).query("basis=='cash_backed' and composition=='individual'")
nav=hist.pivot(index='date',columns='series',values='nav').loc[:,SP]
auto=pd.read_csv(P/'editions/20261221_benchmarks/inputs/comparison.csv',index_col='date',parse_dates=True, float_precision='round_trip').SOLATCLU
nav[AC]=auto
check(nav.loc[x.index,AC],m.loc[x.index,'nav_autocall'])
y=np.log(nav.loc[x.index]).diff().sub(x.usd_log_cash,axis=0).tail(120)
eps=y-x.loc[y.index,f]@betas.loc[S].T
assert eps.notna().all().all() and str(eps.index[-1].date())=='2026-09-30'
wt=(1-2/121)**np.arange(119,-1,-1);wt/=wt.sum()
v=12*(wt@((eps-wt@eps)**2))
check(v.loc[SP[1:]],a.loc[SP[1:],'residual_variance'])
a.loc['medium_70',['mu0','sp_alpha','residual_variance','equity_beta']]=[
    cash+betas.loc['medium_70']@prem,
    pd.read_csv(O/'annual.csv').query("series=='medium_70' and year==2026 and span==120").alpha.iat[0],
    v['medium_70'],betas.at['medium_70','Equity']]
a.loc[AC]=['US autocall ladder','Structured products',0.,cash+betas.loc[AC]@prem,ac.at[AC,'alpha'],v[AC],0.,betas.at[AC,'Equity'],0.]
ids=list(a.index)
check(a.loc[S,'mu0'],cash+betas.loc[S]@prem)
d=a.residual_variance
cov=betas@F@betas.T+np.diag(d)
for asset in ['medium_70',AC]:a.at[asset,'vol']=cov.at[asset,asset]**.5
fixed=inc+SP[1:]
check(cov.loc[fixed,fixed],read('covariance_annual').loc[fixed,fixed],1e-12)
assert np.linalg.eigvalsh(cov).min()>-1e-12
print('SP CMAs');print(a.loc[S,['mu0','sp_alpha','vol','equity_beta']].to_string())
save(a,'asset_inputs');save(betas,'betas');save(cov,'covariance')
# Repeat the residual-dependence sensitivity while retaining the incumbent covariance.
ar=tabs['residuals'][inc].copy();ar.index=pd.to_datetime(ar.index).to_period('M')
active=d[inc].loc[lambda z:z>1e-14].index
pooled=ar[active].join(eps.set_axis(eps.index.to_period('M'))).dropna()
assert len(pooled)==120
histcorr=np.corrcoef(pooled.to_numpy(),rowvar=False)
corr=.5*np.eye(len(histcorr))+.5*histcorr
n=len(active);eig,Q=np.linalg.eigh(corr[:n,:n])
cross=(Q@np.diag(1/np.sqrt(eig))@Q.T)@corr[:n,n:]
cr=pd.DataFrame(np.eye(len(d)),index=ids,columns=ids)
cr.loc[active,S]=cross;cr.loc[S,active]=cross.T;cr.loc[S,S]=corr[n:,n:]
alt=betas@F@betas.T+cr.mul(np.sqrt(d),axis=0).mul(np.sqrt(d),axis=1)
check(alt.loc[fixed,fixed],read('covariance_residual_sensitivity').loc[fixed,fixed],1e-10)
save(alt,'covariance_sensitivity')
shocks={}
con=tabs['total_returns'][inc].copy()
con.index=pd.to_datetime(con.index).to_period('M')
for label,(start,end) in WINDOWS.items():
    shock=(1+con.loc[pd.period_range(start,end,freq='M')[1:]]).prod()-1
    shocks[label]=pd.concat([shock,nav.loc[end]/nav.loc[start]-1]).reindex(ids)
    assert shocks[label].notna().all()
oldarch=P/'private/review_stage5_20261206/numerical_run.zip'
assert sha(oldarch)==json.loads((prior/'inputs.json').read_bytes())['numerical_archive']
with zipfile.ZipFile(oldarch) as z:
    prevboot=pd.concat([pd.read_csv(z.open(t)) for t in z.namelist() if t.startswith('boot_main_')])
    boot=pd.concat([prevboot.loc[prevboot.series.isin(SP[1:])],pd.read_csv(O/'bootstrap.csv')])
boot['prem']=boot[f]@prem
draws=boot.pivot(index='draw',columns='series',values='alpha')[S]
refit=boot.pivot(index='draw',columns='series',values='prem')[S]
assert draws.shape==refit.shape==(400,4) and draws.notna().all().all()
old=pd.read_csv(prior/'evidence/matched.csv').query("scenario=='main'")
grid=pd.read_csv(D/'frontiers.csv',float_precision='round_trip')
targets=old.query("universe=='no_sp'").copy()
rows=[];weights=[];matches=[];native=[];factorrows=[];uncertainty=[];ctrl=[];frontcheck=[]
for sheet,measure in [('S1','vol'),('S1','te'),('S2','te'),('S3','te')]:
    G,L=read('group_loadings_'+sheet),read('group_limits_'+sheet)
    G.loc[AC]=G.loc[SP[0]]
    check(G.loc[S,'SP sleeve'],1.)
    assert L.at['SP sleeve','max']==.10 and G.loc[S].sum().eq(4).sum()==1
    named=targets[(targets.sheet==sheet)&(targets.measure==measure)]
    per={round(pt.target,11):pt.point for pt in named.itertuples()}
    budgets={round(pt.target,11):pt.target for pt in named.itertuples()}
    if sheet=='S1':
        for t in grid.query("case=='No SP' and measure==@measure").target:
            budgets.setdefault(round(t,11),t)
    for mode,C in [('main',cov),('correlated',alt)]:
        for share in [0.,.5,1.]:
            groups=[('none',inc),('original',ids[:-1]),('expanded',ids)]
            engines=[(u,cols,Frontier(a.loc[cols],C,G,L,share,.1 if u!='none' else 0.,measure)) for u,cols in groups]
            for key,t in sorted(budgets.items()):
                point=per.get(key,'')
                if mode!='main' and not point:continue
                std={};ws={}
                for u,cols,model in engines:
                    metrics,w=model.solve('maxret',t)
                    w=w.reindex(ids,fill_value=0)
                    assert w[S].sum()<=.1000003 and w.min()>-3e-7
                    check(w.sum(),1,3e-7)
                    risk=metrics['volatility' if measure=='vol' else 'tracking_error']
                    assert risk<=t+3e-7
                    mu=a.mu0+share*a.sp_alpha
                    check(w@mu,metrics['expected_return'])
                    check(np.sqrt(w@C@w),metrics['volatility'])
                    z=w-a.benchmark
                    check(np.sqrt(z@C@z),metrics['tracking_error'])
                    std[u]=metrics['expected_return'];ws[u]=w
                    base=dict(model=mode,admission=share,sheet=sheet,measure=measure,target=t,point=point,universe=u)
                    gain=(std[u]-std['none'])*1e4
                    delta=(std[u]-std.get('original',std[u]))*1e4
                    assert min(gain,delta)>-.003
                    row=dict(**base,**metrics,gain_bp=gain,increment_bp=delta,sp_weight=w[S].sum(),
                             **w[S].to_dict(),**{k:w@r for k,r in shocks.items()})
                    rows.append(row)
                    weights.append(dict(**base,**w.to_dict()))
                    if mode=='main' and u=='none' and sheet=='S1':
                        cname='No SP' if u=='none' else f'SP alpha {share:.0%}'
                        gr=grid.loc[(grid.case==cname)&(grid.measure==measure)&((grid.target-t).abs()<1e-10)]
                        assert len(gr)==1,(cname,measure,t)
                        frontcheck.append(abs(std[u]-gr.expected_return.iat[0]))
                    if not point:continue
                    matches.append(row)
                    if mode=='main' and u=='none':
                        compare=old[(old.universe==('no_sp' if u=='none' else u))&(old.point==point)&(old.admission==(0 if u=='none' else share))].iloc[0]
                        ctrl.append(abs(std[u]-compare.expected_return))
                        for k in shocks:check(row[k],compare[k],2e-5)
                    if mode=='main' and u=='expanded':
                        nc=native_check(a,C,G,L,share,measure,t,w)
                        native.append(dict(**base,**nc))
                    if mode!='main':continue
                    for riskname,r in [('volatility',w),('tracking_error',z)]:
                        bt=r@betas
                        euler=bt*(F@bt)/metrics[riskname]
                        euler.loc['Residual']=(r.pow(2)@d)/metrics[riskname]
                        check(euler.sum(),metrics[riskname],1e-10)
                        factorrows.append(dict(**base,quantity=riskname,**euler.to_dict()))
                    exposure=w@betas
                    factorrows.append(dict(**base,quantity='exposure',**exposure.to_dict()))
                    ret=exposure*prem
                    ret['Cash and other']=w@(a.mu0-betas@prem)
                    for sp in S:ret['alpha_'+sp]=share*w[sp]*a.at[sp,'sp_alpha']
                    check(ret.sum(),std[u],1e-10)
                    factorrows.append(dict(**base,quantity='return',**ret.to_dict()))
                    if u=='expanded':
                        for ref in ['original','none']:
                            diff=w-ws[ref]
                            gain_fixed=(std[u]-std[ref])+((refit-betas.loc[S]@prem)+share*(draws-a.loc[S,'sp_alpha']))@diff[S]
                            lo,hi=np.quantile(1e4*gain_fixed,[.025,.975])
                            uncertainty.append(dict(**base,reference=ref,low_bp=lo,high_bp=hi))
    print(sheet,measure,'done',flush=True)
assert max(ctrl)<1e-7 and max(frontcheck)<1e-7,(max(ctrl),max(frontcheck))
for name,rows0 in [('frontiers',rows),('weights',weights),('matched',matches),('attribution',factorrows),('uncertainty',uncertainty),('native',native)]:
    pd.DataFrame(rows0).to_csv(O/(name+'.csv'),index=False)
prior24=pd.read_csv(P/'editions/20261221_autocall_cma/evidence/matched.csv')
joined=pd.DataFrame(matches).merge(prior24,on=['model','admission','sheet','point','universe','measure'],suffixes=('','_previous'),validate='1:1')
for col in ['expected_return','gain_bp','sp_weight',*S,'volatility','tracking_error']:
    joined['change_'+col]=joined[col]-joined[col+'_previous']
joined.to_csv(O/'comparison.csv',index=False)
s=pd.DataFrame(matches).query("universe=='expanded' and model=='main'")
print(s[['point','admission','increment_bp','sp_weight',*S]].round(6).to_string(index=False))

# Repeat BRC input substitution tests in the original three-product universe.
from matf import navs
books={sc:pd.read_parquet(V/f'20261203/embedded_fee_2pct/{sc}/daily.parquet',columns=['date','series','basis','composition','nav']) for sc in ('baseline','substitution_90d','estimated_6m')}
cases=navs(P,O,books,'annual')
variants=pd.concat([pd.read_csv(O/'annual.csv'),pd.read_csv(O/'variants.csv')]).query("year==2026 and span==120 and series=='medium_70'").set_index("scenario")
G,L=read('group_loadings_S1'),read('group_limits_S1')
base=pd.DataFrame(matches).query("model=='main' and point=='policy_vol' and admission==1").set_index('universe')
wa=pd.DataFrame(weights).query("model=='main' and point=='policy_vol' and admission==1").set_index('universe')
keep=ids[:-1];sel='medium_70'
variant_rows=[]
for sc,r in variants.iterrows():
    va=a.loc[keep].copy()
    vb=betas.loc[keep].copy()
    vb.loc[sel]=r[f]
    rt=np.log(cases[sc].loc[x.index,sel]).diff().sub(x.usd_log_cash).tail(120)
    residual=rt-(x.loc[rt.index,f]@vb.loc[sel])
    assert residual.notna().all()
    va.at[sel,'residual_variance']=12*wt@((residual-wt@residual)**2)
    va.at[sel,'mu0']=cash+vb.loc[sel]@prem
    va.at[sel,'sp_alpha']=r.alpha
    va.at[sel,'equity_beta']=r.Equity
    vc=vb@F@vb.T+np.diag(va.residual_variance)
    va.at[sel,'vol']=np.sqrt(vc.at[sel,sel])
    metric,alloc=Frontier(va,vc,G,L,1,.1,'vol').solve('maxret',base.at['none','target'])
    gain=(metric['expected_return']-base.at['none','expected_return'])*1e4
    fixedgain=((wa.loc['original',keep]-wa.loc['none',keep])@(va.mu0+va.sp_alpha))*1e4
    if sc=='main':check(gain,base.at['original','gain_bp'],1e-4)
    variant_rows.append(dict(scenario=sc,gain_bp=gain,committed_bp=fixedgain,brc_weight=alloc[sel],risk=metric['volatility'],**r.to_dict()))
pd.DataFrame(variant_rows).to_csv(O/'brc_sensitivity.csv',index=False)

checks=dict(grid_solves=len(rows),prior_grid_comparisons=len(frontcheck),prior_grid_max_bp=1e4*max(frontcheck),old_named_max_bp=1e4*max(ctrl),
            native=len(native),cap_max=max(r['sp_weight'] for r in rows),error=max(r['max_violation'] for r in rows),
            native_return_difference_bp=max(abs(r['return_difference_bp']) for r in native))
print(checks)
(O/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')



