"""Self-financing index account. Only reference prices, the computed note book and rates are inputs."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from market import Market
from engine import Book

@dataclass
class Replay:
    nav:pd.DataFrame
    units:np.ndarray
    opening:np.ndarray
    settled:np.ndarray
    events:pd.DataFrame
    issues:pd.DataFrame

def payout(label,ratio,k,coupon):
    if label in ('early_call','maturity_call'): return 1.,coupon*k
    if label=='par_maturity': return 1.,0.
    if label=='loss_maturity': return ratio,0.
    return 0.,0.

def replay(m:Market,b:Book,rule='expired',initialize=True):
    nd,nn=len(m.dates),len(m.starts)
    start_id=np.full(nd,-1)
    start_id[m.starts]=np.arange(nn)
    byday=np.argsort(b.dates,kind='stable')
    bounds=np.searchsorted(b.dates[byday],np.arange(nd+1))
    endings=[[] for _ in range(nd+1)]
    for i,j in enumerate(b.end):endings[j].append(i)
    units=np.zeros(nn)
    before=np.zeros(len(b.mark))
    after=np.zeros(len(b.mark))
    previous=np.full(nn,np.nan)
    principal=np.zeros(nn)
    coupon_per_unit=np.zeros(nn)
    for i,t,k,ratio,label in b.logs:
        principal[i],coupon_per_unit[i]=payout(label,ratio,k,b.coupons[i])
    settled=np.zeros(nn)
    record=[]
    cash=nav=100.
    calendar=m.dates.to_numpy('datetime64[D]').astype(int)
    for t,date in enumerate(m.dates):
        rows=byday[bounds[t]:bounds[t+1]]
        ids=b.note[rows]
        old=ids[m.starts[ids]<t]
        new=start_id[t]
        exiting=np.array(endings[t],int)
        if not initialize: old=old[old!=0]
        days=calendar[t]-calendar[t-1] if t else 0
        interest=cash*m.rate[t]*days/360
        begin=cash
        before[rows]=units[ids]
        settled[exiting]=units[exiting]
        redeem=units[exiting]@principal[exiting]
        coupons=units[exiting]@coupon_per_unit[exiting]
        units[exiting]=0
        value=units[ids]@b.mark[rows]
        prior=nav
        nav=begin+interest+redeem+coupons+value
        weights=0
        issue=rebalance=buys=sales=0.
        if t and new>=0:
            # Section 4.1.2 uses the prior active set less expired (not called) notes.
            calls=int(np.isin(b.kind[exiting],['early_call','maturity_call']).sum())
            weights=len(old)+1+(calls if rule=='expired' else 0)
            target=prior/weights
            units[old]=target/previous[old]
            issue=target
            units[new]=issue
            flows=(before[rows]-units[ids])*b.mark[rows]
            flows[ids==new]=0
            sales=np.maximum(flows,0).sum()
            buys=-np.minimum(flows,0).sum()
            rebalance=sales-buys
        cash=begin+interest+redeem+coupons+rebalance-issue
        after[rows]=units[ids]
        eod=units[ids]@b.mark[rows]
        assert abs(nav-cash-eod)<1e-9 and nav>0
        previous[ids]=b.mark[rows]
        record.append((date,m.spot[t],nav,begin,interest,redeem,coupons,issue,buys,sales,rebalance,cash,eod,
                       len(ids),new>=0,weights,len(exiting),nav-cash-eod))
    daily=pd.DataFrame(record,columns=['date','sous20rc','model','cash_open','cash_interest','principal','coupon_cash',
         'new_issue_cost','continuing_buys','continuing_sales','net_rebalance_cash','cash_close','notes_close',
         'active','selection','weight_denominator','settlements','account_residual']).set_index('date')
    start=m.dates[m.starts]
    events=[]
    for i,t,k,ratio,category in b.logs:
        hit=category!='missed'
        u=settled[i] if hit else 0.
        events.append((i+1,start[i],m.dates[t],k,ratio,category,b.coupons[i]*100,
            u,principal[i]*u,coupon_per_unit[i]*u,(principal[i]+coupon_per_unit[i])*u))
    events=pd.DataFrame(events,columns=['note_id','issue_date','date','observation','reference_ratio','event','annual_coupon_pct',
                                         'units_redeemed','principal','coupon_cash','total_cash'])
    issues=pd.DataFrame(dict(note_id=np.arange(1,nn+1),issue_date=start,reference=m.spot[m.starts],
         annual_coupon_pct=100*b.coupons,initial_pv_per100=100*(b.base[m.starts[b.note]==b.dates]+
         b.annuity[m.starts[b.note]==b.dates]*b.coupons),units_at_issue=after[m.starts[b.note]==b.dates],
         status=b.kind,observations_elapsed=b.count,
         settlement_date=[m.dates[t] if t<nd else pd.NaT for t in b.end],
         units_settled=settled,redemption_cash=settled*principal,coupon_cash=settled*coupon_per_unit,
         units_final=units))
    for k in range(6):issues[f'observation_{k+1}']=m.obs[:,k]
    assert abs(issues.coupon_cash.sum()-daily.coupon_cash.sum())<1e-8
    assert abs(issues.redemption_cash.sum()-daily.principal.sum())<1e-8
    assert np.isclose(issues.units_at_issue.sum(),daily.new_issue_cost.sum())
    return Replay(daily,after,before,settled,events,issues)

