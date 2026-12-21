"""Finance an underlying share reserve and a cash-settled decumulator in twelve monthly accounts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

def run(p,out):
    v=p/"replication/validation_candidates"
    book=v/"20261203/embedded_fee_2pct/estimated_6m"
    series=pd.read_parquet(book/"daily.parquet").query("series=='decumulator_medium' and composition=='individual' and basis=='cash_backed'").set_index("date").sort_index()
    days=series.index
    market=pd.read_csv(p/"replication/.market_cache/market.csv",index_col="date",parse_dates=True).loc[days]
    names=["SPX","SX5E","NKY"]
    fx=pd.DataFrame({"SPX":1.,"SX5E":market.EURUSD,"NKY":1/market.USDJPY},index=days)
    tr=pd.read_csv(out/"stock_gross_return.csv",index_col="date",parse_dates=True)[names].reindex(days)
    assert tr.notna().all().all() and (tr>0).all().all()
    stock=(tr*fx)[names]
    bill=pd.read_csv(v/"20261127/stage5/paired_exhibits/inputs/bil_total_return.csv",index_col="date",parse_dates=True).BIL_TR.loc[days].pct_change().fillna(0)
    q=pd.read_parquet(book/"accrual_issues.parquet").query("side=='decumulator'").copy()
    q["col"]=q.name.map(dict(zip(names,range(3))))
    q["slot"]=q.issue.dt.month-1
    by_day={d:tuple(g.itertuples()) for d,g in q.groupby("issue")}
    assert all(len(group)==3 for group in by_day.values())
    amounts=pd.read_parquet(book/"accrual_payments.parquet").merge(q[["trade_id","slot","col"]],on="trade_id",validate="many_to_one")
    flows={d:tuple(g.itertuples()) for d,g in amounts.groupby("payment_date")}
    marks=pd.read_parquet(book/"accrual_marks.parquet")
    marks=marks[marks.trade_id.isin(q.trade_id)]
    parts=[];roll=[]
    for tier,lev in (("low",.5),("medium",1.),("high",1.5)):
        units=np.zeros((12,3));cash=np.full((12,3),100/36)
        qty={};rows=[];last=stock.iloc[0].values
        for day,px,rate in zip(days,stock.values,bill,strict=True):
            equity_pnl=np.sum(units*(px-last))
            interest=np.sum(cash.clip(min=0)*rate)
            cash+=cash.clip(min=0)*rate
            paid=0.
            for row in flows.get(day,()):
                amount=qty[row.trade_id]*row.fee_cash/100
                cash[row.slot,row.col]+=amount;paid+=amount
            if day in by_day:
                ts=by_day[day];slot=ts[0].slot
                capital=(cash[slot]+units[slot]*px).sum()
                cash[slot]=capital/3
                units[slot]=0.
                for row in ts:
                    j=row.col
                    n=lev*cash[slot,j]/(1+2*lev) if row.issued else 0.
                    qty[row.trade_id]=n
                    usd_shares=2*n
                    cash[slot,j]-=usd_shares
                    units[slot,j]=usd_shares/px[j]
                    roll.append(dict(series="covered_"+tier,day=day,contract=row.trade_id,asset=row.name,
                        issued=row.issued,cell_capital=capital/3,base_notional=n,equity_cost=usd_shares,
                        reserved_cash=cash[slot,j],physical_index_units=usd_shares/(market.at[day,row.name]*fx.at[day,row.name])))
            assert cash.min()>-1e-10
            rows.append((day,cash.sum(),np.sum(units*px),equity_pnl,interest,paid,*np.sum(units*px,axis=0)))
            last=px
        d=pd.DataFrame(rows,columns=["date","cash","equity","stock_pnl","bill_income","settlements",*names]).set_index("date")
        np.testing.assert_allclose(d.cash+d.equity,100+(d.stock_pnl+d.bill_income+d.settlements).cumsum(),atol=2e-9)
        marked=marks.assign(size=marks.trade_id.map(qty))
        assert marked["size"].notna().all()
        values=marked["size"]*marked.net_pv/100
        d["derivative"]=values.groupby(marked.date).sum().reindex(days,fill_value=0)
        d["nav"]=d.cash+d.equity+d.derivative
        assert d.nav.min()>0
        d["quote_estimated"]=series.nky_estimated
        d["nav_reconstructed"]=(marked.unit_reconstructed & marked["size"].gt(0)).groupby(marked.date).any().reindex(days,fill_value=False)
        np.testing.assert_array_equal(d.nav_reconstructed,series.nav_reconstructed)
        d["issued_on_estimate"]=series.funded_contracts_issued_on_estimate
        parts.append(d.reset_index().assign(series="covered_"+tier))
    pd.concat(parts).to_parquet(out/"covered_daily.parquet",index=False)
    pd.DataFrame(roll).to_csv(out/"covered_issues.csv",index=False)
    print("Funded and reconciled",len(days),"daily closes for three covered strategies")
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

