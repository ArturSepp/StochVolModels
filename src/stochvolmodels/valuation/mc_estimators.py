"""Monte Carlo means, sampling errors and paired estimates for discounted cash flows.

An independent observation can be a single path or the mean of a complete group
of dependent paths. Batch merges and paired differences use explicit group IDs
within the same simulation stream. Callers supply all discount factors upstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum  # noqa: TID251 -- Retain small terms when signed payoffs cancel.

import numpy as np
from numpy.typing import NDArray

__all__ = ("DiscountedMcEstimate", "mean_and_standard_error", "reduce_discounted_mc")

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.integer]


@dataclass(frozen=True, slots=True)
class _Grouping:
    """Resolved equal-size independent-group structure."""

    inverse: IntArray
    n_groups: int
    group_size: int
    explicit: bool


def _validate_label(value: object, name: str) -> str:
    """Return a non-empty, trimmed label."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{name} must be non-empty and trimmed")
    return value


def _resolve_grouping(
    independent_group_ids: np.ndarray | None,
    *,
    n_paths: int,
) -> _Grouping:
    """Validate and encode caller-declared equal-size independent groups."""
    if independent_group_ids is None:
        if n_paths < 2:
            raise ValueError("path valuation requires at least two independent paths")
        return _Grouping(
            inverse=np.arange(n_paths, dtype=np.int64),
            n_groups=n_paths,
            group_size=1,
            explicit=False,
        )

    if not isinstance(independent_group_ids, np.ndarray):
        raise TypeError("independent_group_ids must be a NumPy array")
    if independent_group_ids.ndim != 1 or independent_group_ids.shape != (n_paths,):
        raise ValueError("independent_group_ids must have shape (n_paths,)")
    if independent_group_ids.dtype.kind not in "iu":
        raise TypeError("independent_group_ids must have an integer dtype")

    _, inverse, counts = np.unique(
        independent_group_ids,
        return_inverse=True,
        return_counts=True,
    )
    if counts.size < 2:
        raise ValueError("independent_group_ids must define at least two groups")
    if np.any(counts != counts[0]):
        raise ValueError("independent groups must all have the same positive size")
    return _Grouping(
        inverse=np.asarray(inverse, dtype=np.int64),
        n_groups=int(counts.size),
        group_size=int(counts[0]),
        explicit=True,
    )


def _stable_mean(values: FloatArray, name: str) -> float:
    """Return an overflow-resistant arithmetic mean of finite values."""
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    try:
        result = fsum(float(value) / values.size for value in values)
    except OverflowError as exc:
        raise FloatingPointError(f"{name} mean is not representable") from exc
    if not np.isfinite(result):
        raise FloatingPointError(f"{name} mean is not representable")
    return result


def _group_means(values: FloatArray, grouping: _Grouping) -> FloatArray:
    """Return equal-size group means while reducing avoidable sum overflow."""
    order = np.argsort(grouping.inverse, kind="stable")
    arranged = values[order].reshape(grouping.n_groups, grouping.group_size)
    with np.errstate(over="ignore", invalid="ignore"):
        means = np.sum(arranged / grouping.group_size, axis=1)
    means = np.asarray(means, dtype=np.float64)
    if not np.all(np.isfinite(means)):
        raise FloatingPointError("independent-group contributions must be finite")
    return means


def mean_and_standard_error(values: FloatArray) -> tuple[float, float]:
    """Return the arithmetic mean and standard error of independent observations.

    Supply a finite vector of at least two draws. For antithetic sampling, pass
    one mean per pair. The error uses the sample variance of the supplied values.
    """
    n_values = values.size
    if n_values < 2:
        raise ValueError("at least two independent groups are required")
    mean = _stable_mean(values, "estimator contributions")

    scale = max(float(np.max(np.abs(values))), abs(mean))
    if scale == 0.0:
        return mean, 0.0
    normalized_mean = mean / scale
    squared_deviations = fsum(
        (float(value) / scale - normalized_mean) ** 2 for value in values
    )
    standard_error = scale * float(np.sqrt(squared_deviations / (n_values - 1) / n_values))
    if not np.isfinite(standard_error):
        raise FloatingPointError("estimator standard error is not representable")
    return mean, standard_error


@dataclass(frozen=True, slots=True, eq=False)
class DiscountedMcEstimate:
    """Ordinary-MC estimate in input units with independent-group sampling moments."""

    value: float
    m2: float
    group_ids: np.ndarray
    group_size: int
    stream_id: str
    group_values: np.ndarray | None

    @property
    def n_groups(self) -> int:
        """Return the number of independent sampling groups."""
        return len(self.group_ids)

    @property
    def standard_error(self) -> float:
        """Return the group-based standard error, or NaN for fewer than two groups."""
        n = self.n_groups
        return float(np.sqrt(self.m2 / (n * (n - 1)))) if n > 1 else np.nan

    def merge(self, other: DiscountedMcEstimate) -> DiscountedMcEstimate:
        """Merge disjoint complete equal-size groups from the same logical stream."""
        if self.stream_id != other.stream_id or self.group_size != other.group_size:
            raise ValueError("incompatible sampling streams or group sizes")
        if np.intersect1d(self.group_ids, other.group_ids).size:
            raise ValueError("overlapping independent groups")
        ids = np.concatenate((self.group_ids, other.group_ids))
        ids.setflags(write=False)
        values = None
        if self.group_values is not None and other.group_values is not None:
            values = np.concatenate((self.group_values, other.group_values))
            values.setflags(write=False)
        n, k = self.n_groups, other.n_groups
        delta = other.value - self.value
        m2 = self.m2 + other.m2 + delta**2 * n * k / (n + k)
        return DiscountedMcEstimate(
            self.value + delta * k / (n + k), m2, ids, self.group_size, self.stream_id, values
        )

    def paired_difference(self, other: DiscountedMcEstimate) -> DiscountedMcEstimate:
        """Subtract aligned group means before estimating sampling uncertainty."""
        if (
            self.stream_id != other.stream_id
            or self.group_size != other.group_size
            or self.group_values is None
            or other.group_values is None
        ):
            raise ValueError("paired estimates need contributions from a common stream")
        a, b = np.argsort(self.group_ids), np.argsort(other.group_ids)
        if not np.array_equal(self.group_ids[a], other.group_ids[b]):
            raise ValueError("paired group IDs differ")
        values = self.group_values[a] - other.group_values[b]
        return _discounted_summary(values, self.group_ids[a], self.group_size, self.stream_id, True)


def _discounted_summary(
    means: FloatArray,
    ids: IntArray,
    group_size: int,
    stream_id: str,
    keep_groups: bool,
) -> DiscountedMcEstimate:
    """Summarize complete discounted groups and freeze any retained observations."""
    value = _stable_mean(means, "discounted group contributions")
    m2 = float(np.sum(np.square(means - value)))
    if not np.isfinite(m2):
        raise FloatingPointError("group second moment overflows")
    ids.setflags(write=False)
    means.setflags(write=False)
    return DiscountedMcEstimate(
        value, m2, ids, group_size, stream_id, means if keep_groups else None
    )


def reduce_discounted_mc(
    amounts, independent_group_ids, *, stream_id: str, group_size: int, keep_groups: bool = False
) -> DiscountedMcEstimate:
    """Reduce already-discounted ordinary-MC amounts from complete independent groups.

    A single-group chunk has undefined standalone error and can be merged. Callers
    must use absolute IDs within each stream when partitioning a simulation.
    """
    data = np.asarray(amounts, dtype=float)
    ids = np.asarray(independent_group_ids)
    _validate_label(stream_id, "stream_id")
    if (
        data.ndim != 1
        or not len(data)
        or not np.all(np.isfinite(data))
        or ids.shape != data.shape
        or ids.dtype.kind not in "iu"
    ):
        raise ValueError("expected finite path amounts and aligned integer group IDs")
    labels, counts = np.unique(ids, return_counts=True)
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, (int, np.integer))
        or group_size < 1
        or not np.all(counts == group_size)
    ):
        raise ValueError("incomplete independent groups")
    if len(labels) == 1:
        means = np.array([_stable_mean(data, "discounted group")])
    else:
        means = _group_means(data, _resolve_grouping(ids, n_paths=len(data)))
    return _discounted_summary(means, labels, group_size, stream_id, keep_groups)
