"""Native outright forward extension and completed-Friday covariance for paper pricing."""
import numpy as np
import pandas as pd

def extend_forwards(days,levels,horizon):
    """Append a pillar at the required ACT/365 horizon using the last log-forward slope."""
    days=np.asarray(days,dtype=float)
    levels=np.asarray(levels,dtype=float)
    if horizon>days[-1]:
        slope=np.log(levels[-1]/levels[-2])/(days[-1]-days[-2])
        terminal=levels[-1]*np.exp(slope*(horizon-days[-1]))
        levels=np.concatenate((levels,np.expand_dims(terminal,0)),axis=0)
        days=np.r_[days,horizon]
    return days,levels

def completed_week_covariance(levels,inverse_column=None):
    """Keep each caller's eligible observations and index convention, using USD per foreign currency."""
    from qis.models.linear.ewm import compute_ewm_covar_tensor
    prices=levels.copy()
    if inverse_column is not None:prices[inverse_column]=1.0/prices[inverse_column]
    weekly=prices.resample("W-FRI").last()
    returns=np.log(weekly).diff().dropna()
    dates=returns.index[51:]
    observations=prices.index.to_series().resample("W-FRI").last().reindex(dates)
    if len(returns)<52:return dates,None,observations
    return dates,compute_ewm_covar_tensor(returns.to_numpy(),span=52)[51:],observations

