"""Native LogSV calibration. Fourier transform in log-forward, finite differences in log volatility."""
import numpy as np
from numba import njit
from scipy.optimize import least_squares
from scipy.special import ndtr
from scipy.optimize import brentq

T = 180 / 365
STRIKES = (80,90,100,110,120)

def black_put(k,vol):
    st=np.maximum(vol*np.sqrt(T),1e-12)
    d1=-np.log(k)/st+st/2
    return k*ndtr(-d1+st)-ndtr(-d1)

def implied(k,price):
    return np.array([brentq(lambda v:black_put(s,v)-p,.001,6.) for s,p in zip(k,price)])

@njit(cache=True)
def characteristic(s0,v,rho,frequencies,ny,nt):
    # y=log(sigma/sigma0), theta=sigma0, kappa1=1, kappa2=1/sigma0.
    # Integrated native transform on a reflecting outer vol domain.
    y=np.linspace(-4.,4.,ny)
    dy=y[1]-y[0]; sigma=s0*np.exp(y)
    drift=np.exp(-y)-np.exp(y)-.5*v*v
    result=np.empty(len(frequencies),np.complex128)
    dt=T/nt
    for h,u in enumerate(frequencies):
        drift_u=drift+1j*u*rho*v*sigma
        lower=.5*v*v/dy**2-drift_u/(2*dy)
        upper=.5*v*v/dy**2+drift_u/(2*dy)
        killing=-.5*sigma**2*(u*u+1j*u)
        diagonal=-lower-upper+killing
        lower[0]=0.;upper[0]=v*v/dy**2
        upper[-1]=0.;lower[-1]=v*v/dy**2
        # Two half implicit steps, then Crank-Nicolson. All implicit factors coincide.
        piv=1.-.5*dt*diagonal
        up=-.5*dt*upper; mult=-.5*dt*lower
        for j in range(1,ny):
            mult[j]/=piv[j-1]
            piv[j]-=mult[j]*up[j-1]
        f=np.ones(ny,np.complex128)
        for n in range(nt+1):
            if n>=2:
                rhs=(1.+.5*dt*diagonal)*f
                rhs[1:]+=.5*dt*lower[1:]*f[:-1]
                rhs[:-1]+=.5*dt*upper[:-1]*f[1:]
            else:rhs=f.copy()
            for j in range(1,ny):rhs[j]-=mult[j]*rhs[j-1]
            f[-1]=rhs[-1]/piv[-1]
            for j in range(ny-2,-1,-1):f[j]=(rhs[j]-up[j]*f[j+1])/piv[j]
        result[h]=f[ny//2]
    return result

def put_prices(k,params,ny,nt,modes):
    a,b=-5.,3.
    u=np.arange(modes)*np.pi/(b-a)
    cf=characteristic(*params,u,ny,nt)
    density_coeff=(2/(b-a))*np.real(cf*np.exp(-1j*u*a))
    density_coeff[0]*=.5
    z=np.log(k)[:,None]
    angle=u*(z-a)
    psi=(z-a)*np.sinc(angle/np.pi)
    chi=(np.exp(z)*(np.cos(angle)+u*np.sin(angle))-np.exp(a))/(1+u*u)
    return (k[:,None]*psi-chi)@density_coeff

def fit(k,iv,min_rho=-.97):
    target=black_put(k,iv);st=iv*np.sqrt(T);d1=-np.log(k)/st+st/2
    vega=np.sqrt(T/(2*np.pi))*np.exp(-.5*d1**2)
    bounds=([.035,.08,min_rho],[1.25,3.,.97])
    def residual(parameters):return (put_prices(k,parameters,101,64,160)-target)/vega
    first=least_squares(residual,[np.interp(1.,k,iv),1.,-.65],bounds=bounds,ftol=1e-10,xtol=1e-9,gtol=1e-9)
    def refined(parameters):return (put_prices(k,parameters,161,100,192)-target)/vega
    sol=least_squares(refined,first.x,bounds=bounds,ftol=1e-10,xtol=1e-9,gtol=1e-9)
    if not sol.success:raise RuntimeError(sol.message)
    fine=implied(k,put_prices(k,sol.x,241,160,224))
    standard=implied(k,put_prices(k,sol.x,161,100,192))
    return dict(params=sol.x.tolist(),market_iv=iv.tolist(),native_strikes=k.tolist(),fourier_iv=fine.tolist(),
        fit_rms_iv_bp=float(1e4*np.sqrt(np.mean((fine-iv)**2))),max_fit_iv_bp=float(1e4*max(abs(fine-iv))),
        fourier_refinement_iv_bp=float(1e4*max(abs(standard-fine))),active_bounds=sol.active_mask.tolist())

def selfcheck():
    k=np.array([.8,.9,1.,1.1,1.2])
    np.testing.assert_allclose(put_prices(k,[.24,0.,0.],121,180,192),black_put(k,.24),atol=2e-6,rtol=0)

