"""Common-path simulated close and continuously monitored single-barrier accruals."""
import numpy as np
from numba import njit
from stochvolmodels.pricers._barrier_monitoring import bridge_step_weights

@njit(cache=True)
def simulate(xgrid, vols, logf, fx_loading, obs, fix_weights, barriers, strikes, pairs, seed):
    # Fine and coarse share Brownian increments. Each statistical unit is an antithetic pair.
    np.random.seed(seed)
    results=np.zeros((pairs,2,2,2,4))
    low, spacing, size=.35,.0001,13002
    histogram=np.zeros((2,2,2,size))
    sign=np.array([1.,-1.])
    for i in range(pairs):
        x=np.zeros((2,2))
        # close-only / bridge survival for each leg and monitoring direction
        weights=np.ones((2,2,2,2))
        for day in range(len(obs)):
            da=np.random.randn()/np.sqrt(730.)
            db=np.random.randn()/np.sqrt(730.)
            for mesh in range(2):
                steps=mesh+1
                dt=1/(365.*steps)
                for half in range(steps):
                    dW=da+db if mesh==0 else (da if half==0 else db)
                    start=2*day+half
                    end=2*day+(2 if mesh==0 else half+1)
                    for leg in range(2):
                        if weights[mesh,leg,0,0]+weights[mesh,leg,1,0]==0:continue
                        previous=x[mesh,leg]
                        vol=np.interp(previous,xgrid,vols)
                        x[mesh,leg]=previous-(.5*vol**2+fx_loading*vol)*dt+(1-2*leg)*vol*dW
                        left=previous+logf[start]
                        right=x[mesh,leg]+logf[end]
                        fixing=obs[day] and half==steps-1
                        spot=np.exp(right)
                        for side in range(2):
                            if weights[mesh,leg,side,0]==0:continue
                            gap0=sign[side]*(barriers[side]-left)
                            gap1=sign[side]*(barriers[side]-right)
                            if weights[mesh,leg,side,1]>0:
                                _,survive=bridge_step_weights(gap0,gap1,vol**2*dt)
                                weights[mesh,leg,side,1]*=survive
                            if not fixing:continue
                            if gap1<=0:
                                weights[mesh,leg,side,:]=0.
                                continue
                            for mode in range(2):
                                amount=.5*fix_weights[day]*weights[mesh,leg,side,mode]
                                if amount==0:continue
                                for k in range(2):
                                    difference=sign[side]*(spot-strikes[side,k])
                                    results[i,mesh,side,mode,k]+=amount*(difference+min(difference,0.))
                                # Local derivative supplies the sampling SE of the estimated fee strike.
                                diff=sign[side]*(spot-strikes[side,mode])
                                results[i,mesh,side,mode,2]+=-sign[side]*amount*(1+(diff<0))
                                if mesh==1:
                                    bucket=min(size-1,max(0,int(np.ceil((spot-low)/spacing))))
                                    histogram[side,mode,0,bucket]+=amount
                                    histogram[side,mode,1,bucket]+=amount*spot
            if np.sum(weights[:,:,:,0])==0:break
        for mesh in range(2):
            for side in range(2):
                for mode in range(2):
                    results[i,mesh,side,mode,3]=1-.5*(weights[mesh,0,side,mode]+weights[mesh,1,side,mode])
    return results,histogram

def estimate(market, refs, pairs, seed):
    n=market['fixings'][-1]
    logf=np.interp(np.arange(2*n+1)/730,market['ft'],market['lf'])
    obs=np.zeros(n,np.bool_);obs[market['fixings']-1]=True
    fw=np.zeros(n);fw[obs]=100*market['df']/len(market['fixings'])
    strikes=np.column_stack((market['locked'],[r[1]['strike'] for r in refs]))
    results,hist=simulate(market['x'],market['vol'],logf,market['q'],obs,fw,
                          np.log(market['levels']),strikes,pairs,seed)
    def stats(x):
        return dict(value=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(pairs)))
    rows=[]
    for s in range(2):
        row={}
        fine=results[:,1,s]
        coarse=results[:,0,s]
        assert np.all(fine[:,1,3]>=fine[:,0,3]-1e-12)
        for m,mode in enumerate(('close','continuous')):
            weighted,moment=hist[s,m]/pairs
            grid=.35+np.arange(len(weighted)-1)*.0001
            forward=moment.sum()-grid*weighted.sum()
            put=grid*np.cumsum(weighted)[:-1]-np.cumsum(moment)[:-1]
            pvs=forward-put if s==0 else -2*forward-put
            if not min(pvs[0],pvs[-1]) < -2 < max(pvs[0],pvs[-1]):raise ArithmeticError('No quote')
            quote=np.interp(-2,pvs[::-1],grid[::-1]) if s==0 else np.interp(-2,pvs,grid)
            row[mode]=dict(strike=float(quote),strike_se=stats(fine[:,m,m])['se']/abs(fine[:,m,2].mean()),
                pv=stats(fine[:,m,0]),pv_at_continuous_pde_strike=stats(fine[:,m,1]),ko=stats(fine[:,m,3]),
                pv_time_step=stats(fine[:,m,0]-coarse[:,m,0]),ko_time_step=stats(fine[:,m,3]-coarse[:,m,3]))
            # Accumulated cashflow histogram and individually tracked PV must agree at both knots.
            np.testing.assert_allclose(np.interp(strikes[s],grid,pvs),fine[:,m,:2].mean(axis=0),atol=3e-6,rtol=0)
        row['paired_pv']=stats(fine[:,1,0]-fine[:,0,0])
        row['paired_ko']=stats(fine[:,1,3]-fine[:,0,3])
        row['paired_strike_se']=float(np.std(-fine[:,1,1]/fine[:,1,2].mean()
                          +fine[:,0,0]/fine[:,0,2].mean(),ddof=1)/np.sqrt(pairs))
        rows.append(row)
    return rows

