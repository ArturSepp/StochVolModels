"""Ordinary paired Monte Carlo reduction across trade and batch boundaries."""

import numpy as np
import pytest
from stochvolmodels.valuation import reduce_discounted_mc
from stochvolmodels.valuation.mc_estimators import mean_and_standard_error


def test_mean_and_standard_error_for_independent_groups() -> None:
    """Estimate uncertainty from group means and retain small signed contributions."""
    # Three independent group means have sample variance four.
    mean, error = mean_and_standard_error(np.array([3.0, 5.0, 7.0]))
    assert mean == 5.0
    assert error == pytest.approx(2.0 / np.sqrt(3.0))

    mean, error = mean_and_standard_error(np.array([1e16, 3.0, -1e16]))
    assert mean == 1.0
    assert error == pytest.approx(1e16 / np.sqrt(3.0))
    with pytest.raises(ValueError, match="at least two independent groups"):
        mean_and_standard_error(np.array([42.0]))


def test_merge_and_pair():
    x = np.array([84.48, 74.88, 103.68, 103.68])
    ids = np.array([7, 3, 7, 3])
    kw = dict(stream_id="s", group_size=2, keep_groups=True)
    estimate = reduce_discounted_mc(x, ids, **kw)
    chunks = [reduce_discounted_mc(x[ids == i], ids[ids == i], **kw) for i in (7, 3)]
    merged = chunks[0].merge(chunks[1])
    assert merged.value == pytest.approx(91.68)
    assert merged.standard_error == pytest.approx(2.4)
    assert merged.paired_difference(estimate).standard_error == 0.0
    with pytest.raises(ValueError, match="overlap"):
        merged.merge(chunks[0])
    with pytest.raises(ValueError, match="incomplete"):
        reduce_discounted_mc(x[:-1], ids[:-1], **kw)
    with pytest.raises(ValueError, match="stream"):
        estimate.paired_difference(
            reduce_discounted_mc(x, ids, group_size=2, stream_id="other", keep_groups=True)
        )
