"""Independent risk-neutral log-Euler check against the refined forward PDE on pilot marginals."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibrate import PILOT,NAMES,native,unpack,Grid1D,LocalVolPdePricer

@njit(cache=True)
def simulate(x,vols,strikes,n,seed):
    np.random.seed(seed)
    out=np.zeros((n,2,3))
    dt=1/730
    for i in range(n):
        a=b=0.
        for s in range(720):
            z=np.random.normal()
            k=int(s>=360)
            va=np.interp(a,x,vols[k]);vb=np.interp(b,x,vols[k])
            a+=va*z*np.sqrt(dt)-.5*va**2*dt
            b-=vb*z*np.sqrt(dt)+.5*vb**2*dt
            if s==359 or s==719:
                for j in range(3):
                    strike=strikes[k,j];side=1 if strike>=1 else -1
                    out[i,k,j]=.5*(max(0,side*(np.exp(a)-strike))+max(0,side*(np.exp(b)-strike)))
    return out

def run(project,folder):
    sys.path.insert(0,str(project/"replication"))
    from svm_brc_sensitivity import vanilla_chain,weekly_mesh
    import vanilla_option_pricers as vop
    records=[]
    for j in json.loads((folder/"jobs.json").read_bytes()):
        if j["day"] not in PILOT:continue
        for n,name in enumerate(NAMES):
            obj=json.loads((folder/"fits"/(j["day"]+"_"+name+".json")).read_bytes())
            for sc in ("two5","two6"):
                info=obj[sc]
                if info["status"]!="ok":continue
                law=unpack(info["law"])
                strikes=np.array([native(j,name,d,(70,100,120))[0] for d in (180,360)])
                draws=simulate(law.grid.nodes,law.values,strikes,16384,7921+n)
                pde=LocalVolPdePricer(grid=Grid1D.uniform(-2,2,2*info["grid"]-1))
                for t,d in enumerate((180,360)):
                    k,iv=native(j,name,d,(70,100,120))
                    vega=vop.compute_bsm_slice_vegas(d/365,1.,k,iv)
                    prices=pde.price_chain(vanilla_chain(d/365,k),law,time_grid=weekly_mesh(d/365,1.75))[0]
                    for m,strike in enumerate((70,100,120)):
                        a=draws[:,t,m];se=a.std(ddof=1)/np.sqrt(len(a));diff=a.mean()-prices[m]
                        records.append(dict(day=j["day"],asset=name,scenario=sc,days=d,strike=strike,
                            mc_minus_pde_face_bp=diff*1e4,se_face_bp=se*1e4,grid_allowance_face_bp=5*vega[m],
                            passed=abs(diff)<=4*se+.0005*vega[m]))
    dest=folder/"analysis";dest.mkdir(exist_ok=True)
    df=pd.DataFrame(records);df.to_csv(dest/"independent_vanillas.csv",index=False)
    print(df.passed.value_counts())
if __name__=="__main__":run(*map(Path,sys.argv[1:]))

