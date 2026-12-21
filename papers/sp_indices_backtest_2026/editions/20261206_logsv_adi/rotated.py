"""Orthogonal LogSV coordinates preserve both state variables and remove the mixed derivative."""
import numpy as np
from scipy.optimize import brentq
from stochvolmodels.models.logsv.params import LogSvParams
from stochvolmodels.models.logsv.coefficients import LogSvCoefficientProvider
from stochvolmodels.pde_solvers import Grid1D,TensorGrid2D,BoundaryPair1D,BoundarySet2D,PDE2DCoefficients,PDEDirection
from stochvolmodels.pde_solvers.operators_2d import SplitOperator2D
from stochvolmodels.pde_solvers.adi import douglas_step
from calibration import implied

MESH={'base':(241,71,1),'fine':(421,111,2),'finer':(641,171,3),'wide':(691,185,3)}
def operator(par,q,nx,ny,wider=False):
    s0,v,rho=par;beta=rho*v;a=rho/v if v else 0.
    width=max(4.5,13*s0)*(1.35 if wider else 1.)
    gx=Grid1D.concentrated(-width,width,nx,0.,max(.09,.5*s0))
    y_limit=4.5 if wider else 3.8
    gy=Grid1D.concentrated(-y_limit,y_limit,ny,0.,.85)
    g=TensorGrid2D(gx,gy)
    sigma=s0*np.exp(gy.nodes)
    raw_grid=TensorGrid2D(gx,Grid1D(sigma))
    params=LogSvParams(sigma0=s0,theta=s0,kappa1=1.,kappa2=1/s0,beta=beta,volvol=v*np.sqrt(1-rho*rho))
    b=LogSvCoefficientProvider(params).evaluate(0.,raw_grid)
    # U = log(S/F) - a*(sigma-s0), Y=log(sigma/s0).
    # FX covaries with the equity driver; its correlation with the independent volatility shock is zero.
    usd_vol_drift=b.drift_y-q*beta*sigma
    coeff=PDE2DCoefficients(variance_x=b.variance_x*(1-rho*rho),drift_x=b.drift_x-q*sigma-a*usd_vol_drift,
        variance_y=b.variance_y/sigma**2,drift_y=usd_vol_drift/sigma-b.variance_y/sigma**2,
        covariance_xy=np.zeros(g.shape),discount=b.discount)
    boundary=BoundaryPair1D.natural()
    return g,SplitOperator2D.build(g,coeff,BoundarySet2D(boundary,boundary)),a*(sigma-s0)

def advance(op,density,days,steps,startup=False):
    dt=1/(365*steps);direction=PDEDirection.FORWARD
    for i in range(days*steps):
        if startup and i==0:
            # Rannacher startup from a point source: two half-sized directional implicit steps.
            for _ in range(2):density=op.solve_a1(op.solve_a2(density,direction,dt/2,1.),direction,dt/2,1.)
        else:density=douglas_step(op,density,direction,dt,1.)
    return density

def native_check(par,k,mesh):
    nx,ny,steps=MESH[mesh];g,op,offset=operator(par,0.,nx,ny,mesh=='wide')
    den=advance(op,g.project_delta(0.,0.),180,steps,True)
    mass=den*g.quadrature_weights;levels=np.exp(g.x.nodes[:,None]+offset)
    puts=np.array([np.sum(mass*np.maximum(strike-levels,0.)) for strike in k])
    return dict(iv=implied(k,puts).tolist(),mass=float(mass.sum()),negative=float(-np.minimum(mass,0.).sum()),
        forward=float(np.sum(mass*levels)),edge=float(np.abs(mass[[0,-1],:]).sum()+np.abs(mass[:,[0,-1]]).sum()))

def issue_law(par,q,terms,fwds,discounts,mesh,locked):
    nx,ny,steps=MESH[mesh];g,op,offset=operator(par,q,nx,ny,mesh=='wide')
    times=np.rint(terms.fixing_times*365).astype(int)
    np.testing.assert_allclose(times/365,terms.fixing_times,atol=1e-12,rtol=0)
    density=g.project_delta(0.,0.).copy();edges=g.x.cell_edges;cell=np.diff(edges)[:,None]
    spot=np.exp(g.x.nodes[:,None]+offset);logbar=np.log(terms.barrier/terms.original_spot)
    acc=terms.direction.value=='accumulator'
    # Payoff is piecewise linear in strike. At each knot use exact sums of mass and spot below it.
    strike_grid=np.union1d(np.linspace(.2,2.,9001),[locked])
    prob=np.zeros(len(strike_grid)+1);first_moment=np.zeros_like(prob)
    expected=1.;mass_error=negative=boundary=0.;last=0
    for j,day in enumerate(times):
        density=advance(op,density,day-last,steps,startup=j==0)
        joint=density*g.quadrature_weights
        mass_error=max(mass_error,abs(joint.sum()-expected))
        negative=max(negative,-np.minimum(joint,0.).sum())
        boundary=max(boundary,np.abs(joint[[0,-1],:]).sum()+np.abs(joint[:,[0,-1]]).sum())
        keep=np.clip((logbar-np.log(fwds[j])-offset-edges[:-1,None])/cell,0.,1.)
        if not acc:keep=1.-keep
        density*=keep;surviving=joint*keep;expected=surviving.sum()
        levels=fwds[j]*spot;cat=np.searchsorted(strike_grid,levels.ravel());weight=(discounts[j]*surviving).ravel()
        prob+=np.bincount(cat,weights=weight,minlength=len(prob))
        first_moment+=np.bincount(cat,weights=weight*levels.ravel(),minlength=len(prob))
        last=day
    forward=first_moment.sum()-strike_grid*prob.sum()
    puts=strike_grid*prob.cumsum()[:-1]-first_moment.cumsum()[:-1]
    pv=terms.notional/len(times)*(forward-puts if acc else -2*forward-puts)
    def price(k):return float(np.interp(k,strike_grid,pv))
    root=brentq(lambda k:price(k)+2.,strike_grid[0],strike_grid[-1],xtol=1e-13)
    return price,root,dict(mass_error=float(mass_error),negative_mass=float(negative),edge_mass=float(boundary),survival=float(expected))

