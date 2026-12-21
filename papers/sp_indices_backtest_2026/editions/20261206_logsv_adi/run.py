"""Rebuild the bounded LogSV ADI comparison from the installed Stage 7 wheel and the paper folder."""
import argparse,json,os,sys,zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from inputs import DAYS,NAMES,SIDES,inputs,load,sha
from calibration import fit,selfcheck
from study import one,setup_local
from reference_mc import check
from controls import flat
import numpy as np
from stochvolmodels.pricers import accumulator as engine

def write(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')

def group(task):
    p,out,day,name=task;data=load(p)
    _,terms,rows,k,iv,*_=inputs(data,day,name)
    key=day+'_'+name+'.json'
    info=fit(k,iv);write(out/'fits'/key,info)
    for mesh in ('base','fine','finer'):
        one(p,data,out/'fits',out/mesh,day,name,mesh)
    check((p,out/'finer',out/'mc',day,name))
    if day=='2020-03-31':one(p,data,out/'fits',out/'wide',day,name,'wide')
    if any(info['active_bounds']):
        assert (day,name)==('2020-03-31','SPX') and info['active_bounds']==[0,0,-1]
        write(out/'bound-fits'/key,fit(k,iv,min_rho=-.995))
        one(p,data,out/'bound-fits',out/'bound',day,name,'finer')
    fresh=[]
    for t in terms:
        row=rows.loc[t.direction.value]
        model=setup_local(p,data,int(row.market_id),(row.maturity-row.issue).days)
        quote=engine.quote_accumulator_strike(t,model,discount_factors=np.exp(-row.rate*t.payment_times),
            discount_currency='USD',target_pv=-2.,config=engine.AccumulatorPdeConfig(max_refinements=4))
        assert quote.status=='ok' and abs(quote.strike_ratio-row.fee_strike)<1e-9 and abs(quote.par_residual)<1e-8
        fresh.append(dict(trade_id=row.trade_id,ratio=quote.strike_ratio,target_residual=quote.par_residual))
    write(out/'local'/key,fresh)

def main(p,out,workers):
    p=p.resolve();out=out.resolve()
    if out.is_relative_to(p):raise ValueError('Use a fresh separate output folder')
    out.mkdir(parents=True,exist_ok=False);(out/'mc').mkdir()
    sys.path.insert(0,str(p/'replication'))
    from accumulator_inputs import verify_wheel
    dist,=(p/'private/review_stage7_20261206').glob('stochvolmodels*.whl')
    identity=verify_wheel(dist,installed=True)
    assert sha(dist)==json.loads((p/'editions/20261206_review_stage7/qualification.json').read_bytes())['wheel']['sha256']
    selfcheck()
    files=['private/review_stage3_20261206/numerical_run.zip','private/review_stage7_20261206/fee_control.zip',
        'replication/validation_candidates/20261203/embedded_fee_2pct/estimated_6m/accrual_issues.parquet',
        'editions/20261206_review_stage7/driver/price_fee.py','editions/20261206_review_stage7/verification.json']
    write(out/'inputs.json',dict(wheel=identity,inputs={k:sha(p/k) for k in files}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(group,[(p,out,day,name) for day in DAYS for name in NAMES]))
    write(out/'flat.json',flat(p,load(p)))
    from report import summarize
    summarize(out)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    a=parser.parse_args();main(a.project,a.out,a.workers)

