"""Compare active market conventions to the three archived constructors on the real session grid."""
import importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m

def run(p,output):
    active=Path(__file__).resolve().parent;rep=p/"replication"
    sys.path[:0]=[str(active),str(rep)]
    br=[module(path,"basket_"+n) for n,path in (("old",rep/"svm_brc_inputs.py"),("new",active/"market/svm_brc_inputs.py"))]
    acc=[module(path,"accrual_"+n) for n,path in (("old",rep/"accumulator_inputs.py"),("new",active/"market/accumulator_inputs.py"))]
    fee=[module(path,"fee_"+n) for n,path in (("old",rep/"validation_candidates/20261203/embedded_fee_2pct/code/price_fee.py"),("new",active/"fees/price_fee.py"))]
    m=br[0].load_market(rep/".market_cache")
    dates=m.panel.index
    raw=m.raw
    report={"weekly":{},"forwards":{}}
    for cutoff in [dates[10],pd.Timestamp("2010-10-29"),pd.Timestamp("2014-04-10"),pd.Timestamp("2014-04-11"),pd.Timestamp("2020-04-09"),pd.Timestamp("2020-04-14"),dates[-1]]:
        ix=dates[dates<=cutoff]
        risk=[a.weekly_risk(raw,ix) for a in br]
        assert risk[0].keys()==risk[1].keys()
        for day in risk[0]:
            for left,right in zip(risk[0][day],risk[1][day],strict=True):np.testing.assert_array_equal(left,right)
        diffs=[]
        for j,name in enumerate(("SX5E","NKY"),1):
            orig,trial=[a.weekly_quanto(raw,ix,name) for a in acc]
            pd.testing.assert_frame_equal(orig,trial,check_exact=True)
            mask=trial.index<=cutoff
            assert (trial.loc[mask,"observed"]<=trial.index[mask]).all()
            if len(trial) and len(risk[0]):
                common=trial.index.intersection(pd.DatetimeIndex(risk[0]))
                diffs.extend(abs(trial.at[d,"equity_fx"]-risk[0][d][2][j]) for d in common)
        report["weekly"][str(cutoff.date())]=dict(joint_sessions=len(ix),basket_weeks=len(risk[0]),max_calendar_scope_corr_difference=max(diffs,default=0.))
    # Check daily as-of selection, including Friday labels after holiday closes.
    for name in ("SX5E","NKY"):
        a,b=[lib.weekly_quanto(raw,dates,name).reindex(dates,method="ffill") for lib in acc]
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        assert (a.observed.dropna()<=a.observed.dropna().index).all()
    main=br[0].load_market(rep/"validation_candidates/20261128/estimated_6m_replay/estimated_6m/market_cache")
    panel=main.panel.loc["2010-10-29":]
    rolls=set(main.rolls)
    n=failed=single=0;horizons=(179,360,361,365,371,395)
    class Access:
        def __getitem__(self,k):return SimpleNamespace(inputs_ok=True,fx_vol=.08,equity_fx=-.2)
    from stochvolmodels.models import basket
    for lib in acc:
        lib.surface=lambda fit:None
        lib.CorrelatedLocalVolModel=lambda **kwargs:kwargs
    for lib in fee:lib.fitted=lambda i:None
    with patch.object(basket,"CorrelatedLocalVolModel",lambda **kwargs:kwargs):
        for d,row in panel.iterrows():
            cols=[*br[0].NAMES,*br[0].FWD_COLS]
            valid=np.isfinite(row[cols]).all() and (row[cols]>0).all()
            if not valid:
                for lib in br:
                    try:lib.forward_curve(row,371)
                    except ValueError:continue
                    raise ValueError("Invalid native pillar accepted")
                failed+=1;continue
            n+=1
            for horizon in horizons if d in rolls else (371,):
                (t,level),(ct,cl)=[a.forward_curve(row,horizon) for a in br]
                np.testing.assert_array_equal(t,ct);np.testing.assert_array_equal(level,cl)
                if d not in rolls:continue
                fits={d:{k:{} for k in br[0].NAMES}}
                for j,k in enumerate(br[0].NAMES):
                    args=(main,fits,SimpleNamespace(loc=Access()),d,k,d+pd.Timedelta(days=horizon))
                    vals=[m.marginal_model(*args) for m in acc]
                    for ff in fee:
                        ff.SNAPSHOTS=[(str(d.date()),k,level[:6,j],.08,-.2,None,None,None,None)]
                        vals.append(ff.model_for(0,horizon))
                    for res in vals:
                        np.testing.assert_array_equal(res["curve_times"],t)
                        np.testing.assert_allclose(res["forward_levels"][:,0],level[:,j],rtol=3e-15,atol=0)
                    for first,second in (vals[:2],vals[2:]):
                        np.testing.assert_array_equal(first["forward_levels"],second["forward_levels"])
                    single+=1
    report["forwards"]=dict(eligible_sessions=n,rejected_sessions=failed,native_roll_name_horizons=single,horizons=horizons)
    assert n>3600 and single>3000
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report["forwards"],flush=True)
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

