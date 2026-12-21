"""Independent simulation in the original equity/volatility Brownian drivers; no ADI grid or barrier projection."""
import json,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from numba import njit
from inputs import DAYS,NAMES,SIDES,load,inputs

@njit(cache=True)
def draws(s0,v,rho,q,days,fwds,df,barriers,strikes,groups,seed):
    np.random.seed(seed)
    # Rows are independent pairs. Use exactly the same Brownian increments for one and two steps per day.
    out=np.zeros((groups,2,2,2))
    beta=rho*v;nu=v*np.sqrt(1-rho*rho)
    pos=(-q*beta+np.sqrt((q*beta)**2+4))/2;neg=-1/pos
    daydt=1/365.;sqrt_dt=np.sqrt(daydt/2)
    for i in range(groups):
        x=np.zeros((2,2));sig=np.full((2,2),s0);alive=np.ones((2,2,2),np.bool_)
        previous=0
        for j in range(len(days)):
            for d in range(previous,days[j]):
                a=np.random.normal()*sqrt_dt;b=np.random.normal()*sqrt_dt
                c=np.random.normal()*sqrt_dt;f=np.random.normal()*sqrt_dt
                for mesh in range(2):
                    dt=daydt/(mesh+1)
                    decay=np.exp(-(pos-neg)*dt)
                    for half in range(mesh+1):
                        z=(a+c if mesh==0 else (a if half==0 else c))
                        z2=(b+f if mesh==0 else (b if half==0 else f))
                        for path in range(2):
                            sign=1-2*path;s=sig[mesh,path];w=sign*z;w2=sign*z2
                            x[mesh,path]+=(-.5*s*s-q*s)*dt+s*w+.5*s*(beta*(w*w-dt)+nu*w*w2)
                            y=s/s0*np.exp(beta*w+nu*w2-.5*v*v*dt)
                            u=(y-pos)/(y-neg)*decay
                            sig[mesh,path]=s0*(pos-u*neg)/(1-u)
            for mesh in range(2):
                for path in range(2):
                    spot=fwds[j]*np.exp(x[mesh,path])
                    for side in range(2):
                        if (side==0 and spot>=barriers[side]) or (side==1 and spot<=barriers[side]):alive[mesh,path,side]=False
                        if alive[mesh,path,side]:
                            for k in range(2):
                                signed=(1-2*side)*(spot-strikes[side,k])
                                out[i,mesh,side,k]+=.5*df[j]*100/len(days)*(signed+min(signed,0.))
            previous=days[j]
            if not alive.any():break
    return out

def check(task):
    p,results,dest,day,name=task
    j,terms,rows,k,iv,fwds,df,q=inputs(load(p),day,name)
    r=json.loads((results/(day+'_'+name+'.json')).read_bytes())
    strikes=np.array([[s['local_strike'],s['adi_strike']] for s in r['rows']])
    model_pvs=np.array([[s['adi_pv_at_local'],s['adi_pv_at_adi']] for s in r['rows']])
    key=19+71*DAYS.index(day)+NAMES.index(name)
    groups=32768
    a=draws(*r['fit']['params'],q,np.rint(365*terms[0].fixing_times).astype(int),fwds,df,
        np.array([t.barrier/t.original_spot for t in terms]),strikes,groups,key)
    v=a[:,1];delta=v-a[:,0];se=v.std(axis=0,ddof=1)/np.sqrt(groups)
    change=delta.mean(axis=0);change_se=delta.std(axis=0,ddof=1)/np.sqrt(groups)
    gap=model_pvs-v.mean(axis=0)
    result=dict(day=day,name=name,groups=groups,seed=key,legs=list(SIDES),strikes=strikes.tolist(),mc_pv=v.mean(axis=0).tolist(),
        mc_se=se.tolist(),adi_minus_mc=gap.tolist(),timestep_change=change.tolist(),timestep_se=change_se.tolist(),
        within_allowance=(np.abs(gap)<=4*se+.025).tolist())
    if not np.isfinite(v).all():raise ValueError('nonfinite simulation')
    (dest/(day+'_'+name+'.json')).write_text(json.dumps(result,indent=2))
    print(day,name,'maximum normalized error',np.max(np.abs(gap)/(4*se+.025)),flush=True)
if __name__=='__main__':
    p,r,d=map(Path,sys.argv[1:4]);d.mkdir(parents=True,exist_ok=True)
    tasks=[(p,r,d,day,name) for day in DAYS for name in NAMES if not (d/(day+'_'+name+'.json')).exists()]
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(check,tasks))

