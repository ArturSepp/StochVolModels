"""Production counterfactual. Remove daily discount-curve P&L at actual positions."""
from pathlib import Path
import pandas as pd,numpy as np,sys
P,O=map(Path,sys.argv[1:])
D=O
E=P/'editions/20261221_long_only'
sys.path[:0]=[str(E),str(P/'editions/20261206_review_stage5')]
from matf import setup
from model import family_fit
prior,books,prices,inputs,refs=setup(P)
def data(name):return pd.read_csv(D/name,parse_dates=[0],index_col=0)
a=data('auto_curve.csv'); b=data('brcs.csv')
f=pd.read_csv(E/'evidence/monthly.csv',parse_dates=[0],index_col=0)
est=pd.read_csv(E/'evidence/annual.csv').query('year==2026 and span==120').set_index('series')
F=prior.old.FACTORS
brc=prior.old.FAMILIES['BRC']
curve=pd.DataFrame(index=f.index)
curve['autocall']=a.curve.cumsum().loc[f.index].diff()
exit_marks=f.copy()
for k in brc:
    curve[k]=b[k+'_curve'].cumsum().loc[f.index].diff()
    exit_marks[k]=np.log(b[k+'_clean_nav'].loc[f.index]).diff()-f.usd_log_cash
records=[]
for keys in [brc,['autocall']]:
    for state in ['production','remove_curve','drop_2022','drop_2022_23','exit_marks','curve_only','post_2021']:
        if keys==['autocall'] and state=='exit_marks':continue
        sel=f.loc['2015-12-30':'2025-12-30'].index
        if state=='drop_2022':sel=sel[sel.year!=2022]
        if state=='drop_2022_23':sel=sel[~sel.year.isin([2022,2023])]
        if state=='post_2021':sel=f.loc['2021-12':'2025-12'].index
        y=f.loc[sel,keys].copy()
        if state=='remove_curve':y-=curve.loc[sel,keys]
        if state=='curve_only':y=curve.loc[sel,keys].copy()
        if state=='exit_marks':y=exit_marks.loc[sel,keys].copy()
        y.iloc[0]=np.nan
        x=inputs.loc[sel,F].copy()
        x.iloc[0]=0.
        if state in ['drop_2022','drop_2022_23']:
            # Preserve the order of retained monthly returns, fitting contiguous time steps.
            ii=f.loc[:'2025-12-30'].index[-len(sel):]
            x.index=ii;y.index=ii
        pp=100*np.exp(x.cumsum())
        beta,_,alpha=family_fit(prior,pp,y,120)
        if state=='production':np.testing.assert_allclose(beta,est.loc[keys,F],atol=1e-6)
        for k in keys:records.append(dict(series=k,state=state,**beta.loc[k].to_dict()))
        print(state,beta.Rates.round(4).to_dict(),flush=True)
pd.DataFrame(records).to_csv(O/'reruns.csv',index=False)
pd.testing.assert_frame_equal(pd.read_csv(O/'reruns.csv'),pd.read_csv(Path(__file__).parent/'evidence/reruns.csv'),rtol=1e-6,atol=1e-6)



