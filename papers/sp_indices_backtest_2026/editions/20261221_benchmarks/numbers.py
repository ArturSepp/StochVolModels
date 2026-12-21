"""Produce benchmark statistics, daily drawdowns and rolling weekly returns offline."""
import argparse,sys,os,hashlib,tempfile,zipfile,json
from pathlib import Path
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
p=argparse.ArgumentParser()
p.add_argument('--project',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
E=Path(__file__).resolve().parent
A=E/'inputs'
R=args.project.resolve()/'replication'
O=args.out.resolve()
O.mkdir(exist_ok=True,parents=True)
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(O/'mpl'),NUMBA_CACHE_DIR=str(O/'numba'))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
wheel=R/'whole_paper/wheels/qis-6.1.2-py3-none-any.whl'
assert digest(wheel)=='1ee699d2af0f706b21bab3636c325b8a1ca67f4e078a7a067c65343269bb7184'

temp=tempfile.TemporaryDirectory(prefix='sp_qis_',ignore_cleanup_errors=True)
with zipfile.ZipFile(wheel) as z:z.extractall(temp.name)
sys.path.insert(0,temp.name)
import numpy as np
import pandas as pd
from scipy.stats import linregress
import qis
from qis.perfstats.perf_stats import _prices_at_freq_with_terminal_support as sample
assert Path(qis.__file__).is_relative_to(Path(temp.name))

METRICS='TOTAL_RETURN PA_RETURN VOL SHARPE_EXCESS MAX_DD MAX_DD_VOL SKEWNESS ALPHA_AN BETA R2 ALPHA_PVALUE'.split()
def check(a,b,eps=1e-9):np.testing.assert_allclose(a,b,atol=eps,rtol=0)
def qstats(panel,rates):
    params=qis.fetch_default_report_kwargs(time_period=qis.TimePeriod(panel.index[0],panel.index[-1]),
                reporting_frequency=qis.ReportingFrequency.WEEKLY,add_rates_data=False)['perf_params']
    params.rates_data=rates
    assert params.freq_reg==params.freq_vol==params.freq_drawdown=='W-WED'
    tab=qis.compute_ra_perf_table_with_benchmark(prices=panel,benchmark=panel.columns[0],perf_params=params)
    values=tab.loc[panel.columns,[getattr(qis.PerfStat,s).to_str() for s in METRICS]].copy()
    values.columns=METRICS
    assert np.isfinite(values).all().all()
    check(values.TOTAL_RETURN,panel.iloc[-1]/panel.iloc[0]-1)
    obs=sample(prices=panel,freq=params.freq_reg)
    rf=rates.reindex(obs.index,method='ffill').shift(1)*obs.index.to_series().diff().dt.days/365
    weekly=obs.pct_change(fill_method=None)
    ex=weekly.sub(rf,axis=0).dropna()
    check(values.MAX_DD,(obs/obs.cummax()-1).min())
    for s in panel.columns[1:]:
        reg=linregress(ex.iloc[:,0],ex[s])
        check([reg.intercept*qis.get_annualization_factor(params.freq_reg),reg.slope,reg.rvalue**2],
              [values.at[s,'ALPHA_AN'],values.at[s,'BETA'],values.at[s,'R2']])
        from scipy.stats import t
        check(2*t.sf(abs(reg.intercept/reg.intercept_stderr),len(ex)-2),values.at[s,'ALPHA_PVALUE'])
    return values,obs,ex,weekly,rf


def read(f):
    return pd.read_csv(f,index_col='date',parse_dates=['date'],float_precision='round_trip')
def save(df,name):
    df.to_csv(O/(name+'.csv'),float_format='%.15g')
def paths(df,name):
    # Only complete Wednesday weeks. Store the actual date behind each weekly observation.
    z=df.dropna()
    nav=100*z/z.iloc[0]
    dd=100*(nav/nav.cummax()-1)
    save(nav,name+'_nav')
    save(dd,name+'_drawdown')
    d=z.index.to_series().resample('W-WED').last().loc[:z.index[-1]]
    assert d.notna().all()
    w=z.loc[d].set_axis(d.index)
    wret=w.pct_change(fill_method=None).dropna()
    rr=wret.iloc[:,:-1].rolling(26,min_periods=26).corr(wret.iloc[:,-1]).dropna()
    assert len(rr)==len(wret)-25 and len(rr)>0
    # Check every rolling correlation from independent slices of raw weekly closing values.
    v=w.to_numpy()
    raw=v[1:]/v[:-1]-1
    windows=np.lib.stride_tricks.sliding_window_view(raw,26,axis=0)
    windows=windows-windows.mean(axis=2,keepdims=True)
    std=windows/np.linalg.norm(windows,axis=2,keepdims=True)
    check(rr,(std[:,:-1]*std[:,[-1]]).sum(axis=2))
    save(w.assign(observed_close=d),name+'_weekly')
    save(rr,name+'_rolling_26w')
    result=[]
    for k in df.columns[:-1]:
        x=df[[k,df.columns[-1]]].pct_change(fill_method=None).dropna()
        result.append(dict(series=k,ref=df.columns[-1],start=z.index[0],end=z.index[-1],
            closes=len(z),n_daily=len(x),n_weekly=len(wret),rolling_count=len(rr),
            corr_day=x.iloc[:,0].corr(x.iloc[:,1]),corr_week=wret[k].corr(wret.iloc[:,-1]),
            annual_te_pct=100*np.sqrt(252)*(x.iloc[:,0]-x.iloc[:,1]).std(),
            rolling_min=rr[k].min(),low_week=rr[k].idxmin(),rolling_median=rr[k].median(),
            rolling_max=rr[k].max(),last=rr.index[-1],rolling_last=rr[k].iloc[-1],
            nav=nav[k].iloc[-1],benchmark_nav=nav.iloc[-1,-1],max_dd=dd[k].min(),ref_max_dd=dd.iloc[:,-1].min()))
    return pd.DataFrame(result).set_index('series')
def main():
    evidence=R.parent/'editions/20261206_advisor/evidence'
    hashes=json.loads((evidence/'source_hashes.json').read_bytes())
    def source(s):
        assert digest(R/s)==hashes[s]
        return R/s
    df=pd.read_parquet(source('validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet'))
    df=df.query("basis=='cash_backed' and composition=='individual'")
    book=df.pivot(index='date',columns='series',values='nav').sort_index()
    assert book.shape==(3749,10) and book.notna().all().all()
    fx=read(source('rosaa_snapshot/resources/fx_hedging_data_domestic_rates.csv')).USD.dropna()
    x=book.loc['2024-08-30':].copy()
    x['sspa']=read(A/'comparison_indices.csv')['SPBRCUSD Index']
    assert x.index[x.sspa.isna()].strftime('%Y%m%d').tolist()==['20250925','20260709']
    for k in ['medium_70','maturity_70']:
        f=df[df.series==k].set_index('date').loc[x.index]
        assert f.funded_lines.eq(12).all() and not f.nav_reconstructed.any()
        x[k+'_fee']=100*(1+x[k].pct_change(fill_method=None)-.01*x.index.to_series().diff().dt.days/365).fillna(1).cumprod()
    full=paths(x[['medium_70','sspa']],'sspa')
    prem=read(A/'comparison.csv')
    sol=prem[['SOLATCLU','SOLATCLU_bbg']].dropna()
    controls=read(E/'autocall/futures/data/controls.csv')
    check(controls.loc[sol.index,'SOLATCLU Index'],sol.SOLATCLU_bbg)
    replica=paths(sol,'autocall')
    joint=pd.concat([x.medium_70,x.sspa,sol.SOLATCLU_bbg,read(A/'comparison_indices.csv')['SPTGGUT Index'].rename('balanced')],axis=1,sort=True).dropna()
    mix=paths(joint,'common')
    save(pd.concat([full,replica,mix]),'summary')
    check(read(O/'sspa_weekly.csv').medium_70,read(A/'weekly_levels.csv')['70% BRC'])
    checks=pd.read_csv(A/'benchmark_tests.csv').query("period=='full'").set_index('case')
    for k,m in [('medium_70',full.iloc[0]),('reconstructed_SOLATCLU',replica.iloc[0])]:
        b=checks.loc[k]
        check([m.corr_day,m.corr_week,m.annual_te_pct,m.max_dd],[b.daily_correlation,b.weekly_correlation,b.annual_tracking_error_pct,b.model_max_dd_pct])
    rows=[]
    for k in ['medium_70','maturity_70','medium_70_fee','maturity_70_fee']:
        b=checks.loc[k.replace('_fee','_plus_fee')]
        r=x[[k,'sspa']].pct_change(fill_method=None).dropna()
        val=x[[k,'sspa']].dropna()
        check(r[k].corr(r.sspa),b.daily_correlation)
        check(100*((val[k].iloc[-1]/val[k].iloc[0])-(val.sspa.iloc[-1]/val.sspa.iloc[0])),b.cumulative_gap_pp)
        check(100*(r[k]-r.sspa).std()*np.sqrt(252),b.annual_tracking_error_pct)
        rows.append([k,b.model_return_pct,b.model_max_dd_pct,b.annual_tracking_error_pct,b.cumulative_gap_pp])
    save(pd.DataFrame(rows,columns=['series','total_pct','dd_pct','te_pct','gap_pp']).set_index('series'),'sspa_terms')
    # The two identical date ranges each use the autocall's own trading sessions.
    stress=[]
    for start,end in [('2020-01-31','2020-03-31'),('2024-01-31','2025-01-31')]:
        z=sol.loc[start:end]
        assert z.index[0]==pd.Timestamp(start) and z.index[-1]==pd.Timestamp(end)
        stress.append([start,end,len(z),*list(100*(z.iloc[-1]/z.iloc[0]-1)),*list(100*(z/z.cummax()-1).min())])
    save(pd.DataFrame(stress,columns=['start','end','closes','rebuilt_pct','published_pct','dd_pct','published_dd_pct']).set_index('start'),'autocall_stress')
    names=['sspa','medium_70']+[s+'_'+tier for s in ('accumulator','decumulator') for tier in ('low','medium','high')]
    panel=x[names].dropna()
    a=qstats(panel,fx)[0]
    prior=pd.read_csv(evidence/'qis_Sspa.csv',index_col=0)
    old=qstats(panel.loc[:'2026-11-20'],fx)[0]
    check(old,prior[METRICS].values)
    check(a.iloc[:,2:],old.iloc[:,2:])
    save(a,'sspa_qis')
    print(a.iloc[:,:5])
    print('Validated all windows, benchmark returns and the rev22 QIS table.')
if __name__=='__main__':main()

