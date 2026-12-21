"""Reproduce the monthly 80/20 client portfolios with the paper's pinned QIS and USD cash series."""
import argparse,sys,os,hashlib,tempfile,zipfile,json
from pathlib import Path
for k in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
p=argparse.ArgumentParser()
p.add_argument('--project',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
args=p.parse_args()
E=Path(__file__).resolve().parent
A=args.project.resolve()/'editions/20261221_benchmarks/inputs'
R=args.project.resolve()/'replication'
O=args.out.resolve()
assert not O.is_relative_to(args.project.resolve())
O.mkdir(exist_ok=True, parents=True)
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
    values=values.astype(float)
    assert np.isfinite(values).all().all()
    check(values.TOTAL_RETURN,panel.iloc[-1]/panel.iloc[0]-1)
    obs=sample(prices=panel,freq=params.freq_reg)
    rf=rates.reindex(obs.index,method='ffill').shift(1)*obs.index.to_series().diff().dt.days/365
    weekly=obs.pct_change(fill_method=None)
    ex=weekly.sub(rf,axis=0).dropna()
    # QIS includes the last actual close for drawdown even in an incomplete week.
    dd_obs = pd.concat([obs,panel.tail(1)]) if obs.index[-1] < panel.index[-1] else obs
    check(values.MAX_DD,(dd_obs/dd_obs.cummax()-1).min())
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

def jsonfile(f):
    return json.loads(f.read_bytes())


def inputs():
    advisor = R.parent/'editions/20261206_advisor/evidence'
    previous = R.parent/'editions/20261221_portfolio_history'
    release = jsonfile(previous/'verification.json')
    hashes = jsonfile(advisor/'source_hashes.json')
    history = R/'validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet'
    early = R/'.market_cache/SPTGGUT_Index_PX_LAST.csv'
    later = A/'comparison_indices.csv'
    cash = R/'rosaa_snapshot/resources/fx_hedging_data_domestic_rates.csv'
    ladder = A/'comparison.csv'
    assert digest(history) == release['brc_daily_sha256']
    assert digest(early) == release['benchmark_sha256']
    assert digest(ladder) == release['source_sha256']
    assert digest(cash) == hashes[cash.relative_to(R).as_posix()]
    assert digest(later) == jsonfile(A.parent/'verification.json')['edition_files']['inputs/comparison_indices.csv']
    old = read(early)['SPTGGUT Index'].dropna()
    new = read(later)['SPTGGUT Index'].dropna()
    joint = old.index.intersection(new.index)
    assert len(joint) == 507 and joint[-1] == old.index[-1]
    np.testing.assert_array_equal(old.loc[joint],new.loc[joint])
    benchmark = pd.concat([old,new.loc[new.index>old.index[-1]]])
    rates = read(cash).USD.dropna().sort_index()
    books = pd.read_parquet(history,columns=['date','series','nav','basis','composition'])
    brc = books.query("series=='medium_70' and composition=='individual' and basis=='cash_backed'")
    brc = brc.set_index('date').nav.sort_index()
    # The unsuffixed series is the ladder reconstructed from futures, with its own issue terms.
    auto = read(ladder).SOLATCLU.dropna()
    for x in [benchmark,brc,auto,rates]:
        assert x.index.is_unique and x.index.is_monotonic_increasing and np.isfinite(x).all()
    raw = pd.concat({'benchmark':benchmark,'brc':brc,'autocall':auto},axis=1,sort=True).dropna()
    assert len(raw) == 3748 and (raw>0).all().all()
    assert raw.index[[0,-1]].equals(pd.to_datetime(['2010-10-29','2026-11-24']))
    assert rates.index[0] <= raw.index[0] and rates.index[-1] >= raw.index[-1]
    # Reproduce the original 60/40 and 70% BRC rows through 10 September, before the extension.
    control = raw.loc[:old.index[-1],['benchmark','brc']]
    assert len(control)==3701
    earlier = pd.read_csv(advisor/'qis_Full.csv',index_col=0).loc[['6040','medium_70'],METRICS]
    actual = qstats(control,rates)[0]
    check(actual.to_numpy(),earlier.to_numpy(),1e-9)
    print('Verified the two prior QIS rows and all 507 duplicate benchmark levels.')
    return raw,rates


def wealth(raw):
    allocation = pd.DataFrame([[1.,0.,0.],[.8,.2,0.],[.8,0.,.2]],
                              index=['60/40','20% BRC','20% autocall'],columns=raw.columns)
    # Use each common month-end close for valuation first, then reset the units.
    # The first close is inception and the final partial month is valuation only.
    month_ends = raw.groupby(raw.index.to_period('M'),sort=True).tail(1).index
    assert month_ends[0] == raw.index[0] and month_ends[-1] == raw.index[-1]
    resets = month_ends[1:-1]
    assert resets.to_period('M').equals(pd.period_range('2010-11','2026-10',freq='M'))
    assert len(resets) == 192
    locations = raw.index.get_indexer(month_ends)
    target = allocation.to_numpy()
    px = raw.to_numpy()
    balances = np.empty((len(raw),len(target)))
    balances[0] = 100.
    log = []
    for left,right in zip(locations[:-1],locations[1:]):
        units = balances[left,:,None]*target/px[left]
        check(units@px[left],balances[left])
        balances[left+1:right+1] = px[left+1:right+1]@units.T
        marked = units*px[right]
        pre = marked/balances[right,:,None]
        if right==len(raw)-1:
            break
        assert raw.index[right] in resets
        after = balances[right,:,None]*target
        trade = after-marked
        check(trade.sum(axis=1),0)
        for i in [1,2]:
            log.append(dict(date=raw.index[right].date(),portfolio=allocation.index[i],
                            first_return_end=raw.index[right+1].date(),nav_usd=balances[right,i],
                            sp_before=pre[i,i],sp_after=target[i,i],benchmark_after=target[i,0],
                            sp_trade_usd=trade[i,i],benchmark_trade_usd=trade[i,0]))
    nav = pd.DataFrame(balances,index=raw.index,columns=allocation.index)
    check(nav['60/40'],100*raw.benchmark/raw.benchmark.iloc[0])
    ledger = pd.DataFrame(log).set_index(['date','portfolio'])
    assert len(ledger)==384 and ledger.index.is_unique
    check(ledger.sp_after,.2)
    check(ledger.benchmark_after,.8)
    save(ledger,'monthly_rebalances')
    dd = nav/nav.cummax()-1

    # Independent daily simulation resets the weights immediately before the first
    # return of a new calendar month and otherwise carries the prior close weights.
    returns = raw.pct_change(fill_method=None).to_numpy()
    weights = target.copy()
    state = np.full(len(target),100.)
    series = [state]
    for day in range(1,len(raw)):
        if raw.index[day].month != raw.index[day-1].month:
            weights = target.copy()
        growth = 1+weights@returns[day]
        state = state*growth
        series.append(state)
        weights = weights*(1+returns[day])/growth[:,None]
    check(series,nav.to_numpy(),1e-9)
    check(pre,weights)
    # Every monthly interval must earn the opening-weighted component returns.
    gross = raw.loc[month_ends].pct_change(fill_method=None).iloc[1:].to_numpy()
    check(nav.loc[month_ends].pct_change(fill_method=None).iloc[1:].to_numpy(),gross@target.T)
    rows = []
    for i,name in enumerate(nav):
        x = nav[name]
        trough = dd[name].idxmin()
        peak = x.loc[:trough].idxmax()
        check(x[trough]/x[peak]-1,dd[name].min())
        rows.append(dict(portfolio=name,opening_nav=x.iloc[0],ending_nav=x.iloc[-1],
                         max_dd_daily=dd[name].min(),peak_date=peak.date(),trough_date=trough.date(),
                         opening_sp_weight=1-target[i,0],ending_sp_weight=1-weights[i,0],
                         subsequent_resets=192 if i else 0))
    summary = pd.DataFrame(rows).set_index('portfolio')
    daily = pd.concat([nav.add_suffix('_nav'),dd.add_suffix('_drawdown'),
                       nav.sub(nav.iloc[:,0],axis=0).iloc[:,1:].add_suffix('_vs_6040_usd')],axis=1)
    daily.index.name='date'
    save(daily,'daily_portfolios')
    save(summary,'daily_summary')
    return nav,dd,summary


def compute():
    raw,rates = inputs()
    nav,dd,summary = wealth(raw)
    stats,weekly,excess,ret,rf = qstats(nav,rates)
    stats.index.name='portfolio'
    previous = R.parent/'editions/20261221_portfolio_history'
    prior = jsonfile(previous/'verification.json')
    for f in ['daily_portfolios.csv','qis_ra.csv']:
        assert digest(previous/'evidence'/f)==prior['edition_files']['evidence/'+f]
    old_daily = read(previous/'evidence/daily_portfolios.csv')
    old_qis = pd.read_csv(previous/'evidence/qis_ra.csv',index_col=0)
    assert nav.index.equals(old_daily.index)
    check(old_daily['60/40_nav'],nav['60/40'])
    check(old_daily['60/40_drawdown'],dd['60/40'])
    check(old_qis.loc['60/40'],stats.loc['60/40'])
    for i in [1,2]:
        name = nav.columns[i]
        check(nav.loc[:'2010-11-30',name],old_daily.loc[:'2010-11-30',name+'_nav'])
        assert abs(nav[name].iloc[-1]-old_daily[name+'_nav'].iloc[-1])>1
    print('Verified 192 resets per portfolio, daily return chains and unchanged 60/40 benchmark.')
    # A self-regression has no meaningful alpha test. Keep the output numeric in the CSV.
    assert weekly.index.is_unique and not weekly.isna().any().any()
    assert weekly.index[-1] == pd.Timestamp('2026-11-18')
    check(weekly.to_numpy(),nav.reindex(weekly.index,method='ffill').to_numpy())
    check(stats.PA_RETURN,(nav.iloc[-1]/nav.iloc[0])**(365.25/(nav.index[-1]-nav.index[0]).days)-1,1e-10)
    assert len(weekly) == 838 and len(excess) == 837
    save(stats,'qis_ra')
    save(weekly.rename_axis('date').assign(interval_cash_return=rf),'qis_weekly')
    print(len(nav),'common closes',len(weekly),'QIS observations',len(excess),'regression returns')
    print(summary.to_string())
    print(stats.to_string())
    print(weekly.iloc[[0,-1]].to_string())
    return nav,dd,summary,stats


if __name__=='__main__':
    nav,dd,summary,stats = compute()
