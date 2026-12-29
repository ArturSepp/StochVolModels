"""Provisional LogSV calibration on market option chains.

calibrate_logsv minimizes Eq. (6.3), sum_n w_n (sigma_n^model - sigma_n^market)^2,
and returns a CalibrationResult. The pricing facade returns the parameters alone.
"""

from stochvolmodels.calibration.model import CalibrationResult, calibrate_logsv

__all__ = ("CalibrationResult", "calibrate_logsv")
