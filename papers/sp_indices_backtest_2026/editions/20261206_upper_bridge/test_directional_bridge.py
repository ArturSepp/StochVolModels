"""Upper/lower Brownian-bridge probabilities, marginal bounds and endpoint rules."""
import numpy as np
import pytest
from stochvolmodels.pricers._barrier_monitoring import barrier_hit_weights, bridge_step_weights

def test_single_step_reflection_and_zero_variance():
    for side in (1,-1):
        gaps=np.array([.07,.025])
        levels=np.exp(side*gaps)[None,:,None]
        direction='lower' if side==1 else 'upper'
        probability=np.exp(-2*np.prod(gaps)/.012)
        weights=barrier_hit_weights(levels,np.array([[[0.],[.012]]]),[0],[1.],[[True]],directions=[direction])
        np.testing.assert_allclose(weights,probability)
    assert bridge_step_weights(.3,.4,0.)==(0.,1.)
    for left,right in [(0.,.1),(.1,-.1),(-.2,-.2)]:
        assert bridge_step_weights(left,right,0.)==(1.,0.)

def test_mixed_directions_and_eligible_intervals():
    gap=np.array([.1,.05]);var=np.array([.05,.03])
    single=np.exp(-2*gap**2/var)
    levels=np.tile(np.exp([gap[0],-gap[1]]),(1,3,1))
    cumulative=np.arange(3)[None,:,None]*var
    weights=barrier_hit_weights(levels,cumulative,[0,1],[1.,1.],[[True,True],[False,False]],
        directions=['lower','upper'])
    np.testing.assert_allclose(weights,[[max(single),1-np.prod(1-single),min(1,sum(single))]])
    np.testing.assert_array_equal(barrier_hit_weights(levels,cumulative,[0],[1.],[[True],[True]]),
        barrier_hit_weights(levels,cumulative,[0],[1.],[[True],[True]],directions=['lower']))
    for bad in (['lower','up'],['upper'],['UPPER','LOWER']):
        with pytest.raises(ValueError,match='directions'):
            barrier_hit_weights(levels,cumulative,[0,1],[1.,1.],[[True,True]],directions=bad)

