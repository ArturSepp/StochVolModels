"""Flat-volatility reflection and backward compatibility controls for the directional monitor."""
import importlib.util,json,sys,tempfile,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
sys.path.insert(0,str(Path(__file__).resolve().parent))
from density import solve
from stochvolmodels.pricers._barrier_monitoring import barrier_hit_weights

def flat():
    sigma=.24; annual_carry=.025; rate=.02; q=.04
    days=np.unique(np.rint(np.linspace(1,365,252)).astype(int))
    t=days/365
    market=dict(fixings=days,df=np.exp(-rate*np.ceil(t*12)/12),ft=[0,1],lf=[0,annual_carry],
                x=[-3.,3.],vol=[sigma,sigma],q=q,levels=[1.05,.95],locked=[.90,1.10],width=3.2)
    mu=annual_carry-q*sigma-.5*sigma**2
    rows=[]
    for side,h in enumerate(market['levels']):
        b=np.log(h)
        lo,hi=(-np.inf,b) if side==0 else (b,np.inf)
        def moment(left,right,order):
            if right<=left:return np.zeros_like(t)
            var=sigma**2*t
            def term(start):
                mean=start+mu*t
                return np.exp(order*mean+.5*order**2*var)*(ndtr((right-mean-order*var)/np.sqrt(var))
                       -ndtr((left-mean-order*var)/np.sqrt(var)))
            return term(0.)-np.exp(2*mu*b/sigma**2)*term(2*b)
        prob=moment(lo,hi,0);first=moment(lo,hi,1)
        def pv(k):
            cut=min(np.log(k),hi)
            put=k*moment(lo,cut,0)-moment(lo,cut,1)
            forward=first-k*prob
            leg=forward-put if side==0 else -2*forward-put
            return np.dot(market['df'],leg)*100/len(t)
        exact=brentq(lambda k:pv(k)+2,.35,1.65)
        result=solve(market,side,True,.0016,6)
        rows.append(dict(side=side,strike_error_bp=1e4*(result['strike']-exact),
            pv_error=result['pv_at_archived']-pv(market['locked'][side]),ko_error_pp=100*(result['ko']-(1-prob[-1]))))
    return rows

def check_lower(project):
    wheel,=(project/'private/review_stage7_20261206').glob('*.whl')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'prior_monitor.py'
        with zipfile.ZipFile(wheel) as z:path.write_bytes(z.read('stochvolmodels/pricers/_barrier_monitoring.py'))
        spec=importlib.util.spec_from_file_location('prior_monitor',path)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        rng=np.random.default_rng(217)
        levels=np.exp(np.cumsum(rng.normal(0,.06,(512,33,3)),axis=1))
        variances=np.cumsum(rng.uniform(0,.03,levels.shape),axis=1)
        eligible=rng.random((32,3))>.15
        args=(levels,variances,[2,0,1],[.65,.78,.70],eligible)
        prior=old.barrier_hit_weights(*args);new=barrier_hit_weights(*args)
        np.testing.assert_array_equal(prior,new)
        reverse=barrier_hit_weights(1/levels,variances,[2,0,1],1/np.array(args[3]),eligible,
            directions=['upper']*3)
        np.testing.assert_allclose(prior,reverse,rtol=0,atol=5e-14)
        return dict(paths=512,intervals=32,assets=3,lower_exact=True,reciprocal_upper_max_error=float(np.max(abs(prior-reverse))))

def run(project,out):
    flat_result=flat()
    for r in flat_result:
        assert abs(r['strike_error_bp'])<1 and abs(r['pv_error'])<.005 and abs(r['ko_error_pp'])<.01,r
    res=dict(reflection=flat_result,compatibility=check_lower(project))
    out.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))

