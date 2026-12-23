"""Value cash flows on simulated paths or integrate a terminal density.

The package exports the original valuation entry points and result types.
Path valuation uses the declared pricing measure and discount convention.
Density valuation reports mass, forward moments and put-call parity residuals.
"""

from stochvolmodels.valuation.density_valuation import (
    DensityPricer,
    DensityPricingResult,
    _validated_strikes as _validated_strikes,
)
from stochvolmodels.valuation.mc_estimators import (
    DiscountedMcEstimate,
    FloatArray as FloatArray,
    IntArray as IntArray,
    mean_and_standard_error,
    reduce_discounted_mc,
)
from stochvolmodels.valuation.path_valuation import (
    LegacyAdditiveForwardRecenter,
    PathEstimator,
    PathValuationResult,
    RecenterMean,
    value_paths,
    value_paths_self_normalized,
)

# Keep the former direct import available to existing Monte Carlo callers.
_mean_and_standard_error = mean_and_standard_error

__all__ = (
    "DensityPricer",
    "DensityPricingResult",
    "LegacyAdditiveForwardRecenter",
    "PathEstimator",
    "PathValuationResult",
    "RecenterMean",
    "value_paths",
    "value_paths_self_normalized",
    "reduce_discounted_mc",
    "DiscountedMcEstimate",
)
