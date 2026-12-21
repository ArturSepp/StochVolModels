"""Reprice the US ladder from dated futures and USD rates before reading benchmarks."""
import os,sys,json,argparse
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
E=Path(__file__).resolve().parent
sys.path[:0]=[str(E/'autocall'/d) for d in ['historical','futures']]
from roll import reconstruct,pd,np
import market,engine,account

def check(x,y,atol=2e-8):
    np.testing.assert_allclose(x,y,rtol=0,atol=atol)
def run(out):
    out.mkdir(parents=True,exist_ok=False)
    ledger,rolls,tests=reconstruct()
    m=market.load(ledger.SOUS20RC)
    b=engine.generate(m)
    r=account.replay(m,b)
    print('Priced positions',len(b.mark),'daily closes',len(r.nav))
    # Reference files enter only after issuance, valuation, settlement and reinvestment.
    a=E/'inputs'
    old=pd.read_csv(a/'comparison.csv',index_col=0,parse_dates=True)
    for k in ['SOF5ESS0','SOUS20RC']:check(ledger[k],old[k])
    check(r.nav.model,old.loc[r.nav.index,'SOLATCLU'])
    check(r.nav.model,r.nav.notes_close+r.nav.cash_close)
    check(r.nav.account_residual,0)
    ev=r.events.sort_values(['date','note_id']).reset_index(drop=True)
    prior=pd.read_csv(a/'observations.csv',parse_dates=['date','issue_date'])
    assert len(ev)==len(prior)==1839
    for k in ['date','issue_date','event','note_id','observation']:
        np.testing.assert_array_equal(ev[k].to_numpy(),prior[k].to_numpy())
    for k in ['reference_ratio','principal','coupon_cash','units_redeemed']:check(ev[k],prior[k])
    issues=pd.read_csv(a/'weekly_issues.csv')
    for k in ['reference','annual_coupon_pct','units_at_issue','units_settled','units_final']:check(issues[k],r.issues[k])
    assert issues.status.tolist()==r.issues.status.tolist()
    ref=pd.read_csv(a/'final_holdings.csv',parse_dates=['issue_date'])
    ids=np.where(b.dates==len(m.dates)-1)[0]
    live=b.note[ids]
    np.testing.assert_array_equal(m.dates[m.starts[live]].values,ref.issue_date.values)
    check(b.missed[ids],ref.missed)
    check(b.coupons[live]*100,ref.replay_coupon_pct)
    check(b.mark[ids]*100,ref.replay_mark_per100)
    prices=pd.read_csv(E/'autocall/futures/data/controls.csv',index_col=0,parse_dates=True)
    check(prices.loc[r.nav.index,'SOLATCLU Index'],old.loc[r.nav.index,'SOLATCLU_bbg'])
    assert len(b.mark)==468058 and len(rolls)==108 and len(ids)==67
    tests.update(notes=len(issues),redemptions=int(sum(issues.status!='active')),events=len(ev),
        marks=len(b.mark),closes=len(r.nav),live=len(ids),max_nav_difference=float(np.max(np.abs(r.nav.model-old.loc[r.nav.index,'SOLATCLU']))))
    (out/'replay_checks.json').write_text(json.dumps(tests,indent=2),encoding='utf8')
    r.nav.to_csv(out/'replayed_nav.csv')
    print(tests)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    run(p.parse_args().out.resolve())

