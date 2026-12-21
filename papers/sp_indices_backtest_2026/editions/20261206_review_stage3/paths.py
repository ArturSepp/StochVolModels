"""Antithetic group estimator of unit loss, hit probability and bridge-width uncertainty.

The bounded pilot compares groups with the installed wheel. The high-path prefix retains
its 2,048-pair block and seed, including the independent stream used by bridge refinement.
"""
import numpy as np
from numba import njit
from stochvolmodels.models.basket.simulation import monitoring_grid

@njit(cache=True)
def block(draw,split,refinement,root,logf,dt,sd,xnodes,values,nn,quanto,logfix,logbar,ends,maturity,touched):
    pairs=draw.shape[0]
    nstep=dt.size
    result=np.zeros((pairs,len(ends),3))
    loglevel=np.zeros((nstep+1,3))
    running=np.zeros((nstep+1,3))
    variance=np.zeros((nstep,3))
    for g in range(pairs):
        for sign in (1.,-1.):
            x=np.zeros(3)
            loglevel[0]=logf[0]
            running[0]=logf[0]
            for t in range(nstep):
                for j in range(3):
                    v=values[t,j,0]
                    for i in range(1,nn[j]):
                        if x[j]<xnodes[j,i]:
                            if x[j]>xnodes[j,i-1]:
                                z=(x[j]-xnodes[j,i-1])/(xnodes[j,i]-xnodes[j,i-1])
                                v=values[t,j,i-1]+z*(values[t,j,i]-values[t,j,i-1])
                            break
                        v=values[t,j,i]
                    normal=0.
                    for a in range(3):
                        if refinement:
                            z=(draw[g,t//2,a]+(1 if t%2==0 else -1)*split[g,t//2,a])/np.sqrt(2.)
                        else: z=draw[g,t,a]
                        normal+=root[j,a]*z
                    var=v*v*dt[t]
                    x[j]+=sign*normal*v*sd[t]-.5*var-v*quanto[j]*dt[t]
                    loglevel[t+1,j]=logf[t+1,j]+x[j]
                    running[t+1,j]=min(running[t,j],loglevel[t+1,j])
                    variance[t,j]=var
            for i,end in enumerate(ends):
                terminal=np.min(loglevel[end]-logfix[i])
                loss=max(0.,1.-np.exp(terminal))
                certain=touched[i] or np.any(running[end]<=logbar[i])
                if maturity[i]:
                    hit=1. if np.any(loglevel[end]<=logbar[i]) else 0.
                    width=0.
                elif certain:
                    hit=1.
                    width=0.
                else:
                    sl=1.; sm=1.; sh=1.
                    for t in range(end):
                        largest=0.; total=0.; prod=1.
                        for j in range(3):
                            exponent=-2*(loglevel[t,j]-logbar[i,j])*(loglevel[t+1,j]-logbar[i,j])/variance[t,j]
                            if exponent < -42: continue
                            prob=np.exp(exponent)
                            total+=prob;largest=max(largest,prob);prod*=-np.expm1(exponent)
                        sl*=max(0.,1.-total);sm*=prod;sh*=1.-largest
                    hit=1.-sm;width=sh-sl
                result[g,i,0]+=.5*loss*hit
                result[g,i,1]+=.5*hit
                result[g,i,2]+=.5*loss*width
    return result

def simulate(model,fixings,requests,paths,seed,level):
    base=monitoring_grid(model,fixings,252)
    if level:
        times=np.r_[np.concatenate([np.linspace(a,b,2,endpoint=False) for a,b in zip(base[:-1],base[1:])]),base[-1]]
    else: times=base
    times=np.asarray(times)
    dt=np.diff(times); mid=times[:-1]+dt/2
    nn=np.array([len(s.grid.nodes) for s in model.surfaces])
    axis=np.zeros((3,nn.max()));v=np.zeros((len(dt),3,nn.max()))
    for j,s in enumerate(model.surfaces):
        axis[j,:nn[j]]=s.grid.nodes
        v[:,j,:nn[j]]=s.values[np.minimum(np.searchsorted(s.times,mid),len(s.times)-1)]
    ends=np.searchsorted(times,[r["time"] for r in requests])
    assert np.array_equal(times[ends],np.array([r["time"] for r in requests]))
    fix=np.log([r["original"] for r in requests])
    barrier=np.log(np.array([r["original"] for r in requests])*np.array([r["barrier"] for r in requests])[:,None])
    maturity=np.array([r["label"]=="maturity_70" for r in requests]); touched=np.array([r["touch"]=="hit" for r in requests])
    args=(level,model.root,model.log_forwards(times),dt,np.sqrt(dt),axis,v,nn,model.fx_vols*model.equity_fx_correlations,
          fix,barrier,ends,maturity,touched)
    blocks=[]
    for i in range(paths//4096):
        def draws(sub):
            rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(i,sub)))
            return rng.standard_normal((len(base)-1,3,2048)).transpose(2,0,1).copy()
        d=draws(0)
        blocks.append(block(d,draws(1) if level else d, *args))
    return np.concatenate(blocks)

def resolve(model,fixings,requests,paths,seed):
    data=simulate(model,fixings,requests,paths,seed,0)
    def upper(g):
        return 1e4*(g[:,:,2].mean(axis=0)+1.6448536269514722*g[:,:,2].std(axis=0,ddof=1)/np.sqrt(len(g)))
    wide=upper(data)>1
    if wide.any():
        data[:,wide,:]=simulate(model,fixings,[r for r,fail in zip(requests,wide) if fail],paths,seed,1)
    return data,wide.astype(int),upper(data)

