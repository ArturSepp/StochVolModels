"""Reprice three pilot dates with identical local-volatility paths and two barrier conventions."""
import argparse,hashlib,json,sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from density import solve
from simulation import estimate

DAYS=('2010-10-29','2020-03-31','2026-10-30')
NAMES=('SPX','SX5E','NKY')
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
def read(path):return json.loads(path.read_bytes())
def work(task):
    project,out,day,name,pairs=task
    old=project/'editions/20261206_logsv_adi'
    sys.path.insert(0,str(old))
    from inputs import load,inputs,SIDES
    from study import setup_local
    data=load(project)
    job,terms,rows,k,iv,forwards,df,q=inputs(data,day,name)
    first=rows.iloc[0]
    model=setup_local(project,data,int(first.market_id),(first.maturity-first.issue).days)
    surf=model.surfaces[0]
    assert len(surf.times)==1 and surf.coordinate.value=='log_forward'
    days=np.rint(365*terms[0].fixing_times).astype(int)
    ft=model.curve_times;lf=np.log(model.forward_levels[:,0]/terms[0].original_spot)
    np.testing.assert_allclose(np.exp(np.interp(days/365,ft,lf)),forwards)
    locked=rows.loc[list(SIDES)].fee_strike.to_numpy()
    prior=read(old/'evidence/finer'/(day+'_'+name+'.json'))
    np.testing.assert_array_equal(locked,[r['local_strike'] for r in prior['rows']])
    m=dict(fixings=days,df=df,ft=ft,lf=lf,x=surf.grid.nodes,vol=surf.values[0],q=q,
           levels=np.array([t.barrier/t.original_spot for t in terms]),locked=locked,width=3.2)
    assert abs(m['levels'][0]-1.05)<1e-10 and abs(m['levels'][1]-.95)<1e-10
    refs=[[solve(m,s,continuous,.0016,6) for continuous in (False,True)] for s in range(2)]
    coarse=[[solve(m,s,continuous,.0032,3) for continuous in (False,True)] for s in range(2)]
    wide = ([solve(m | {'width':4.4},s,True,.0016,6) for s in range(2)]
            if day=='2020-03-31' else [None,None])
    seed=1781+137*DAYS.index(day)+NAMES.index(name)
    sims=estimate(m,refs,pairs,seed)
    result=[]
    for s in range(2):
        result.append(dict(day=day,name=name,side=SIDES[s],direction=('upper','lower')[s],
            trade_id=rows.loc[SIDES[s],'trade_id'],barrier=m['levels'][s],fixings=len(days),
            horizon_days=int(days[-1]),quote_basis=prior['quote_basis'],archived_strike=locked[s],
            close_pv=prior['rows'][s]['local_pv_at_local'],pde_close=refs[s][0],pde_cont=refs[s][1],
            coarse_close=coarse[s][0],coarse_cont=coarse[s][1],wide_cont=wide[s],mc=sims[s],pairs=pairs,seed=seed))
    write(out/(day+'_'+name+'.json'),result)
    print(day,name,[(r['direction'],round(100*(r['pde_cont']['ko']-r['pde_close']['ko']),3),
        round(10000*(r['pde_cont']['strike']-r['archived_strike']),1)) for r in result],flush=True)

def main(project,out,workers,pairs):
    if out.is_relative_to(project):raise ValueError('Choose a new independent output directory')
    out.mkdir(parents=True,exist_ok=False)
    assert version('stochvolmodels')=='2.21.0.dev9+bridge.1'
    old=project/'editions/20261206_logsv_adi'
    inputs=read(old/'evidence/inputs.json')['inputs'].copy()
    from build_candidate import digest
    for name,h in inputs.items():assert digest(project/name)==h
    for f in [old/'verification.json',old/'inputs.py',old/'study.py',old/'evidence/comparison.csv',
              *(old/'evidence/finer').glob('*.json')]:
        inputs[f.relative_to(project).as_posix()]=digest(f)
    from accumulator_wheel import verify_candidate
    wheel=verify_candidate(project,Path(__file__).resolve().parent)
    write(out/'inputs.json',dict(inputs=inputs,wheel=wheel))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work,[(project,out,day,n,pairs) for day in DAYS for n in NAMES]))
    from report import summarize
    summarize(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--workers',type=int,default=3);ap.add_argument('--pairs',type=int,default=131072)
    args=ap.parse_args();main(args.project.resolve(),args.out.resolve(),args.workers,args.pairs)

