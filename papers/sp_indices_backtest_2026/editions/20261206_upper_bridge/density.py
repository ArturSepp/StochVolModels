"""Independent forward finite-difference control in log spot, with an absorbing or close gate."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

def solve(market, side, continuous, dx, steps):
    h=market['levels'][side]
    sign=(1,-1)[side]
    # y is log distance from the barrier, positive on the surviving side.
    m=int(np.ceil(market['width']/dx))
    y=dx*(np.arange(1,m+1) if continuous else np.arange(-m,m)+.5)
    x=np.log(h)-sign*y
    spot=np.exp(x)
    initial=sign*np.log(h)
    right=np.searchsorted(y,initial)
    mass=np.zeros(len(y))
    weight=(initial-y[right-1])/dx
    mass[right-1:right+1]=[1-weight,weight]
    fixing=market['fixings']
    accrued=np.zeros_like(mass)
    dt=1/(365*steps)
    tnodes=np.arange(fixing[-1]*steps+1)*dt
    logf=np.interp(tnodes,market['ft'],market['lf'])
    next_fix=0
    restart=True
    edge=negative=0.
    for j in range(1,len(tnodes)):
        vol=np.interp(x-.5*(logf[j]+logf[j-1]),market['x'],market['vol'])
        drift=-sign*((logf[j]-logf[j-1])/dt-.5*vol**2-market['q']*vol)
        lower=.5*(vol**2/dx**2-drift/dx)
        upper=.5*(vol**2/dx**2+drift/dx)
        if min(lower.min(),upper.min())<0:raise ArithmeticError('Non-monotone generator')
        upper[-1]=0.
        if not continuous:lower[0]=0.
        diag=-lower-upper
        def step(state, size, theta):
            rhs=state.copy()
            if theta<1:
                rhs+=(1-theta)*size*diag*state
                rhs[:-1]+=(1-theta)*size*lower[1:]*state[1:]
                rhs[1:]+=(1-theta)*size*upper[:-1]*state[:-1]
            mat=np.zeros((3,len(state)))
            mat[1]=1-theta*size*diag
            mat[0,1:]=-theta*size*lower[1:]
            mat[2,:-1]=-theta*size*upper[:-1]
            return solve_banded((1,1),mat,rhs,check_finite=False,overwrite_ab=True,overwrite_b=True)
        if restart:
            mass=step(step(mass,dt/2,1.),dt/2,1.)
            restart=False
        else:
            mass=step(mass,dt,.5)
        if j==fixing[next_fix]*steps:
            if not continuous:
                mass[y<=0]=0.
                restart=True
            edge=max(edge,abs(mass[-1])+(0. if continuous else abs(mass[0])))
            negative=max(negative,-np.minimum(mass,0.).sum())
            accrued+=100/len(fixing)*market['df'][next_fix]*mass
            next_fix+=1
    def pv(k):
        d=sign*(spot-k)
        return np.dot(accrued,d+np.minimum(d,0.))
    strike=brentq(lambda k:pv(k)+2,.35,1.65,xtol=1e-12)
    return dict(strike=strike,pv_at_archived=pv(market['locked'][side]),ko=1-mass.sum(),
                edge_mass=edge,negative_mass=negative,pv_at_own=pv(strike))

