"""Stationary log-volatility and index diagnostics for the four Appendix D estimates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import digamma, gammainc, gammaincc, ndtr, polygamma, roots_legendre

from ..warmup_21_20261221 import densities as wd

density, hf, panel = wd.density, wd.hf, wd.h.old
HERE = Path(__file__).resolve().parent
PROD = HERE.parent / "direct_c" / "results"
PNG = Path("figures/stationary_log_vol_densities.png")
INDEX = {"SPXW": "VIX", "GLD": "GVZ", "TLT": "VXTLT", "BTC": "BTC DVOL"}
MODELS = tuple(density.MODELS)
QUANTILES = ["p001_pct", "p05_pct", "median_pct", "p95_pct", "p999_pct"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cases():
    all_cases = panel.roster()
    return {k: all_cases[k] for k in wd.EXAMPLES}


def inputs():
    """Use round-trip floats. The filter and the old figure used unrounded estimates."""

    def read(file):
        return pd.read_csv(PROD / file, float_precision="round_trip")

    history = read("historical.csv")
    summary = read("stationary_summary.csv")
    h = history.loc[history.example & history.model.isin(MODELS)]
    s = summary.loc[summary.market.isin(wd.EXAMPLES) & summary.model.isin(MODELS)]
    keys = ["market", "model"]
    h = h.set_index(keys)
    check(h.index.is_unique and not s.duplicated(keys).any(), "Duplicate production rows")
    check(
        set(s.set_index(keys).index)
        == set(h.index)
        == {(k, m) for k in wd.EXAMPLES for m in MODELS},
        "Incomplete production examples",
    )
    return h, s


def observed(meta, dates, log_index, r, h, row):
    """The final array element belongs to the option date. Dates already exclude it."""
    check(all(r[k] == v for k, v in meta.items()), "Source hashes or filter metadata changed")
    check(
        len(log_index) == len(dates) + 1 and dates.is_unique and dates.is_monotonic_increasing,
        "Unexpected index alignment",
    )
    check(r["index_n"] == r["n"] == h.n == len(dates) and r["warmup"] == 21, "Warm-up")
    check(r["date"] == h.date == row.date and r["model"] == row.model, "History key")
    scored = dates[21:]
    obs = log_index[21:-1]
    if row.asset == "BTC":
        check(
            str(dates.tz) == "UTC" and (dates == dates.normalize() + pd.Timedelta(hours=8)).all(),
            "BTC observations must be at 08:00 UTC",
        )
    check(
        r["start"] == row.sample_start == h.start == dates[0].date().isoformat()
        and r["score_start"] == row.score_start == h.scored_from == scored[0].date().isoformat()
        and r["end"] == row.sample_end == h.end == scored[-1].date().isoformat() < row.date
        and r["n_scored"] == h.scored == len(obs) == len(scored)
        and np.isfinite(obs).all(),
        f"K4 {row.market} {row.model}",
    )
    return np.sort(obs)


def checked_law(p, h, row):
    for key, value in p.items():
        check(value == h[key], f"Historical estimate mismatch {row.market} {key}")
    for key in density.FIELDS:
        if pd.notna(row[key]) or key in p:
            check(row[key] == p.get(key), f"K1 {row.market} {row.model} {key}")
    law = density.stationary(dict(p, model=row.model))
    check(
        law.family == row.family and row.native_state == {1: "sigma", 2: "V"}[law.power],
        "Stationary family",
    )
    for name, value in dict(eta=law.eta, q=law.q, b=law.b, log_sigma_sd=law.sd).items():
        check(pd.isna(row[name]) if value is None else row[name] == value, f"K1 {name}")
    if row.model == "ThreeHalves":
        check(-law.eta >= 2.01 - 1e-12, "Direct-c shape floor")
    np.testing.assert_allclose(
        100 * law.quantiles(), row[QUANTILES].to_numpy(float), rtol=0, atol=1e-10
    )
    return law


def integrate(f, lo, hi):
    return quad(f, lo, hi, epsabs=1.0e-13, epsrel=2.0e-13, limit=200)[0]


def moments(law):
    """Independent infinite-domain check on mass and the first four log moments."""
    center = law.mode_u

    def moment(k, shift, scale=1.0):
        def f(u):
            return law.density(u) * ((u - shift) / scale) ** k

        return integrate(f, -np.inf, center) + integrate(f, center, np.inf)

    mass = moment(0, center)
    mean = center + moment(1, center) / mass
    sd = np.sqrt(moment(2, mean) / mass)
    numeric = np.array([mean, sd, moment(3, mean, sd) / mass, moment(4, mean, sd) / mass - 3])
    if law.family == "GIG":
        result = numeric
    elif law.family == "Normal":
        result = np.array([law.mean, law.sd, 0.0, 0.0])
    else:
        a = abs(law.eta)
        sign = np.sign(law.eta)
        location = np.log(law.b if sign > 0 else law.q)
        trigamma = polygamma(1, a)
        result = np.array(
            [
                sign * (digamma(a) - location) / law.power,
                np.sqrt(trigamma) / law.power,
                sign * polygamma(2, a) / trigamma**1.5,
                polygamma(3, a) / trigamma**2,
            ]
        )
    error = np.max(abs(result - numeric))
    check(abs(mass - 1) < 1e-10 and error < 1e-8, f"K1/K2 {law.family} {mass} {error}")
    return result, abs(mass - 1), error if law.family != "GIG" else None


def cdf(law, u):
    if law.family == "Gamma":
        return gammainc(law.eta, law.b * np.exp(law.power * u))
    if law.family == "Inverse gamma":
        return gammaincc(-law.eta, law.q * np.exp(-law.power * u))
    if law.family == "Normal":
        return ndtr((u - law.mean) / law.sd)
    if u < law.mode_u:
        return integrate(law.density, -np.inf, u)
    return 1 - integrate(law.density, u, np.inf)


def gaussian_distance(law, mean, sd):
    """All interior extrema of the CDF difference are density crossings."""
    if law.family == "Normal":
        return 0.0

    def gap(z):
        return sd * law.density(mean + sd * z) - np.exp(-z * z / 2) / np.sqrt(2 * np.pi)

    z = np.linspace(-12, 12, 4097)
    diff = gap(z)
    roots = [
        brentq(gap, z[i], z[i + 1])
        for i in np.flatnonzero(np.signbit(diff[:-1]) != np.signbit(diff[1:]))
    ]
    # The log-density ratio has a strictly signed third derivative for one-sided
    # exponentials, or fourth derivative for GIG. These exhaust its possible roots.
    check(len(roots) == (4 if law.family == "GIG" else 3), f"Check crossings {roots}")
    return max(abs(cdf(law, mean + sd * t) - ndtr(t)) for t in roots)


def empirical_distance(values):
    """Continuous CDF at sorted observations, including both sides of ties."""
    n = len(values)
    check(np.all(np.diff(values) >= -1e-12) and np.isfinite(values).all(), "Invalid index CDF")
    return max(np.max(values - np.arange(n) / n), np.max(np.arange(1, n + 1) / n - values))


def map_index(law, grid, mapping, u):
    """Log index as a function of u=log(sigma), on the filter's native grid."""
    x = law.power * u
    if len(grid):
        return np.interp(x, grid, mapping)
    return 0.5 * np.log(np.polynomial.polynomial.polyval(np.exp(x), mapping))


def filter_median(m, p, sigma):
    """Scalar check in filter coordinates, separate from the integration evaluator."""
    grid, values = hf.vix_map(m, p)
    if len(grid):
        x = np.log(sigma**2) if m == hf.THREE else np.log(sigma)
        i = np.searchsorted(grid, x)
        check(0 < i < len(grid), "Median outside filter domain")
        t = (x - grid[i - 1]) / (grid[i] - grid[i - 1])
        return (1 - t) * values[i - 1] + t * values[i]
    x = sigma**2 if m in (hf.HESTON, hf.GARCH) else sigma
    return 0.5 * np.log(values[0] + x * (values[1] + values[2] * x))


def mixture(law, grid, mapping, order):
    """Composite Gauss-Legendre rule split at every knot, including clamped tails."""
    lo = hi = law.mode_u
    while law.density(lo) > 1e-23:
        lo -= 0.25
    while law.density(hi) > 1e-23:
        hi += 0.25
    knots = grid / law.power
    edges = np.union1d(
        np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.04)) + 1), knots[(knots > lo) & (knots < hi)]
    )
    x, w = roots_legendre(order)
    half = np.diff(edges)[:, None] / 2
    u = (edges[:-1, None] + half * (1 + x)).ravel()
    weights = (half * w).ravel() * law.density(u)
    mass = weights.sum()
    check(abs(mass - 1) < 1e-12, "Index integration mass")
    return map_index(law, grid, mapping, u), weights / mass


def index_statistics(law, grid, mapping, noise, obs, order):
    mu, w = mixture(law, grid, mapping, order)
    mean = w @ mu
    dx = mu - mean
    var = w @ (dx**2)
    sd = np.sqrt(var + noise**2)
    skew = (w @ (dx**3)) / sd**3
    excess = (w @ (dx**4) - 3 * var**2) / sd**4
    # Outside +/-10 measurement SDs the absolute CDF error is below 8e-24.
    ix = np.argsort(mu)
    mu, w = mu[ix], w[ix]
    prefix = np.r_[0, np.cumsum(w)]
    values, back = np.unique(obs, return_inverse=True)
    probs = np.empty_like(values)
    for i in range(0, len(values), 64):
        block = values[i : i + 64]
        l, r = np.searchsorted(mu, [block[0] - 10 * noise, block[-1] + 10 * noise])
        probs[i : i + len(block)] = prefix[l] + ndtr((block[:, None] - mu[l:r]) / noise) @ w[l:r]
    probs = np.clip(probs[back], 0, 1)
    return np.array([mean, sd, skew, excess, empirical_distance(probs)]), probs


def diagnose(law, p, row, obs):
    (mean, sd, skew, excess), mass_error, moment_error = moments(law)
    normal = gaussian_distance(law, mean, sd)
    m = hf.MODELS.index(row.model)
    coeff = hf.PRICING[m]
    grid, mapping = hf.vix_map(m, p, 301, 48)
    grid = np.asarray(grid)
    median = row.median_pct / 100
    mapped = map_index(law, grid, mapping, np.log(median))
    ref = filter_median(m, p, median)
    gap = max(abs(mapped - ref), abs(np.exp(mapped) - np.exp(ref)))
    check(gap < 1e-8, "K3 median index")
    tail = (
        (cdf(law, grid[0] / law.power) + (1 - cdf(law, grid[-1] / law.power))) if len(grid) else 0.0
    )
    noise = p["log_VIX_noise"]
    check(noise > 0 and abs(hf.TAU - 30 / 365) < 1e-12, "Index horizon or measurement error")
    a, f = index_statistics(law, grid, mapping, noise, obs, 12)
    b, g = index_statistics(law, grid, mapping, noise, obs, 24)
    refinement = max(np.max(abs(a - b)), np.max(abs(f - g)))
    check(refinement < 1e-8, f"Index refinement {row.market} {row.model} {refinement}")
    return dict(
        model=row.model,
        specification=row.specification,
        family=law.family,
        log_sigma_mean=mean,
        log_sigma_sd=sd,
        log_sigma_skewness=skew,
        log_sigma_excess=excess,
        normal_distance=normal,
        index_distance=b[4],
        log_index_mean=b[0],
        log_index_sd=b[1],
        log_index_skewness=b[2],
        log_index_excess=b[3],
        index_coefficient=coeff,
        coefficient_value=p[coeff],
        measurement_sd=noise,
        median_sigma=median,
        index_at_median=np.exp(mapped),
        filter_at_median=np.exp(ref),
        mass_error=mass_error,
        moment_error=moment_error,
        map_error=gap,
        clamped_mass=tail,
        refinement_error=refinement,
    )


def compute():
    hist, summary = inputs()
    data = panel.samples(cases())
    rows, laws = [], {}
    panel_rows = summary.set_index(["market", "model"], drop=False)
    for market, asset in wd.EXAMPLES.items():
        meta, arrays, _, _, dates = data[market]
        for model in MODELS:
            row = panel_rows.loc[market, model]
            h = hist.loc[market, model]
            r = json.loads((hf.REPO / h.history_file).read_bytes())
            obs = observed(meta, dates, arrays[2], r, h, row)
            common = dict(
                asset=asset,
                market=market,
                index_name=INDEX[asset],
                surface_date=row.date,
                sample_start=row.sample_start,
                score_start=row.score_start,
                sample_end=row.sample_end,
                sample_n=h.n,
                scored_n=len(obs),
            )
            law = checked_law(r["parameters"], h, row)
            laws[asset, model] = law
            stats = diagnose(law, r["parameters"], row, obs)
            rows.append(common | stats)
        full = arrays[2][:-1]
        full_skew = np.mean(((full - full.mean()) / full.std()) ** 3)
        z = (obs - obs.mean()) / obs.std()
        rows.append(
            common
            | dict(
                model="Observed",
                specification="Observed index",
                full_sample_log_index_skewness=full_skew,
                normal_distance=empirical_distance(ndtr(z)),
                log_index_mean=obs.mean(),
                log_index_sd=obs.std(),
                log_index_skewness=np.mean(z**3),
                log_index_excess=np.mean(z**4) - 3,
            )
        )
        print(
            asset,
            len(obs),
            "full / scored skew",
            round(float(full_skew), 5),
            round(float(np.mean(z**3)), 5),
            flush=True,
        )
    return pd.DataFrame(rows), summary.to_dict("records"), laws


if __name__ == "__main__":
    results, _, _ = compute()
    print(
        results[
            [
                "asset",
                "model",
                "log_sigma_skewness",
                "log_sigma_excess",
                "clamped_mass",
                "refinement_error",
            ]
        ].to_string(index=False)
    )
