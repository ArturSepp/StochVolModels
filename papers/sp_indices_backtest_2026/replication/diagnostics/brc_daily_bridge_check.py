"""Paired diagnostic for the impact of monitoring between daily BRC observations.

Uses 252 synchronous monitored intervals, frozen daily local vol, zero quanto drift
and flat annual carry implied by each six-month forward. All methods share endpoints.
The joint bridge is bounded by conditional Frechet inequalities on each interval.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from brc_six_month_fit_check import fit_slice
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig, _normals


ASSETS = ["SPX", "SX5E", "NKY"]
BARRIERS = np.array([0.60, 0.70, 0.80])


def pricing_correlation(market, asof):
    weekly = market.loc[:asof, ASSETS].dropna().resample("W-FRI").last().loc[:asof]
    returns = np.log(weekly).diff().dropna().to_numpy()
    if len(returns) < 52:
        raise ValueError("At least 52 common weekly returns are needed")
    weights = (51 / 53) ** np.arange(len(returns) - 1, -1, -1)
    covariance = (returns.T * weights) @ returns
    scale = np.sqrt(np.diag(covariance))
    return 0.60 * covariance / np.outer(scale, scale) + 0.40 * np.ones_like(covariance)


@njit
def update_survival(start, end, variance, barriers, survival):
    """Update maximum, independent and minimum survival over monitored intervals."""
    for path in range(len(start)):
        for j, barrier in enumerate(barriers):
            if survival[path, j, 0] == 0.0:
                continue
            maximum_hit = 0.0
            sum_hits = 0.0
            independent_survival = 1.0
            for asset in range(start.shape[1]):
                d0 = start[path, asset] - barrier
                d1 = end[path, asset] - barrier
                if min(d0, d1) <= 0.0:
                    maximum_hit = 1.0
                    sum_hits = 1.0
                    independent_survival = 0.0
                    break
                hit = np.exp(-2.0 * d0 * d1 / variance[path, asset])
                maximum_hit = max(maximum_hit, hit)
                sum_hits += hit
                independent_survival *= 1.0 - hit
            survival[path, j, 0] *= 1.0 - maximum_hit
            survival[path, j, 1] *= independent_survival
            survival[path, j, 2] *= max(0.0, 1.0 - sum_hits)


def simulate_batch(surfaces, carry, root, config, rng, size):
    dt = 1.0 / config.steps_per_year
    log_barriers = np.log(BARRIERS)
    log_forward_returns = np.zeros((size, len(surfaces)))
    start = log_forward_returns.copy()
    min_close = np.zeros(size)
    survival = np.ones((size, len(BARRIERS), 3))
    for day in range(config.steps_per_year):
        t = day * dt
        vols = np.column_stack(
            [surface.evaluate(t, log_forward_returns[:, i]) for i, surface in enumerate(surfaces)]
        )
        normals = np.column_stack([_normals(rng, size, config.antithetic) for _ in surfaces])
        daily_vol = vols * np.sqrt(dt)
        variance = daily_vol**2
        log_forward_returns += (normals @ root.T) * daily_vol - 0.5 * variance
        end = log_forward_returns + (day + 1) * dt * carry
        update_survival(start, end, variance, log_barriers, survival)
        min_close = np.minimum(min_close, end.min(axis=1))
        start = end

    close_hit = (min_close[:, None] <= log_barriers).astype(float)
    extra_hit = (1.0 - survival) - close_hit[:, :, None]
    if np.min(extra_hit) < -1e-12 or np.min(np.diff(extra_hit, axis=2)) < -1e-12:
        raise ArithmeticError("Daily touch or bridge bounds violated")
    loss = np.maximum(1.0 - np.exp(start.min(axis=1)), 0.0)
    coupon_delta = loss[:, None, None] * extra_hit
    # Close-to-continuous hit change (pp), coupon change (bp), dependence bound width (bp).
    width = coupon_delta[:, :, 2:] - coupon_delta[:, :, :1]
    metrics = np.concatenate([100 * extra_hit, 1e4 * coupon_delta, 1e4 * width], axis=2)
    half = size // 2
    return (metrics[:half] + metrics[half:]) / 2


def one_day_check():
    # Three identical starting/ending levels, with marginal bridge touch probability 1/2.
    distance = np.sqrt(np.log(2) / 2)
    endpoints = np.full((1, 3), distance)
    survival = np.ones((1, 1, 3))
    update_survival(endpoints, endpoints, np.ones_like(endpoints), np.zeros(1), survival)
    np.testing.assert_allclose(survival.ravel(), [0.5, 0.125, 0.0], atol=1e-14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--date", default="2026-10-30")
    parser.add_argument("--paths", default=131072, type=int)
    parser.add_argument("--seed", default=761093, type=int)
    args = parser.parse_args()
    config = LSVMonteCarloConfig(
        paths=args.paths, steps_per_year=252, seed=args.seed, antithetic=True
    )
    one_day_check()
    market = pd.read_csv(args.cache, index_col="date", parse_dates=True)
    asof = pd.Timestamp(args.date)
    row = market.loc[asof]
    correlation = pricing_correlation(market, asof)
    eigvals, eigvecs = np.linalg.eigh(correlation)
    if eigvals.min() < -1e-12:
        raise ValueError("Correlation is not positive semidefinite")
    root = eigvecs * np.sqrt(np.maximum(0, eigvals))
    np.testing.assert_allclose(root @ root.T, correlation, atol=1e-12)
    carry = np.array([np.log(row[f"{name}_180_F"] / row[name]) / (180 / 365) for name in ASSETS])
    print("Pricing correlation", correlation, "annual carry", carry, flush=True)
    surfaces = [fit_slice(row, name, None, False) for name in ASSETS]
    rng = np.random.default_rng(config.seed)
    groups = np.concatenate(
        [
            simulate_batch(surfaces, carry, root, config, rng, min(8192, config.paths - start))
            for start in range(0, config.paths, 8192)
        ]
    )
    averages = groups.mean(axis=0)
    errors = groups.std(axis=0, ddof=1) / np.sqrt(len(groups))
    print(
        "Columns: hit increment lower/independent/upper (pp), coupon increment lower/independent/"
        "upper (bp), width of dependence bounds (bp)."
    )
    print("95% MC half-widths use independent antithetic pairs.")
    for barrier, avg, error in zip(BARRIERS, averages, errors):
        print(f"{barrier:.0%} mean {avg.round(6)} 95% half-width {(1.96 * error).round(6)}")


if __name__ == "__main__":
    main()
