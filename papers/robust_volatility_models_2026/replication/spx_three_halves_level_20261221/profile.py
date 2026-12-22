"""Profile the physical 3/2 coefficient with a common prior and reconcile the likelihood by channel."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from .fit import HERE, NAME, cases, check, coordinate, h, hf, input_set, output, read, write

CAPS = (0.75, 2.50, 5.0)
CHANNELS = ["return", "rv_given_return", "vix_given_both"]
DT = 1 / 252
WARM = h.WARMUP


@njit(nogil=True)
def direct_path(x, initial, ret, rv, iv, grid, mapping, nodes, weights):
    """Three-halves projection in log V. Separate initial scale, c and the three log scores.

    The joint return and realised-variance density is split by the probability chain rule.
    The sequential filter and the quadrature weights are unchanged. Verify this identity
    against every original daily projection before using the limiting parameterisation.
    """
    c, a, nu, rho, _, offset, sr, si = x
    m, var = 2 * np.log(initial), 0.70**2
    logw = np.log(weights)
    series = np.zeros((len(ret), 5))
    for i in range(len(ret)):
        state = m + np.sqrt(var) * nodes
        v = np.exp(state)
        mu = state + (a - (c + 0.5 * nu**2) * v) * DT + rho * nu * ret[i]
        logp = logw - 0.5 * (np.log(2 * np.pi * DT) + state + ret[i] ** 2 / (DT * v))
        top = logp.max()
        rscore = top + np.log(np.exp(logp - top).sum())
        if np.isfinite(rv[i]):
            logp -= 0.5 * (
                np.log(2 * np.pi * sr**2) + ((rv[i] - np.log(DT) - state - offset) / sr) ** 2
            )
        top = logp.max()
        w = np.exp(logp - top)
        joint = top + np.log(w.sum())
        w /= w.sum()
        m = np.sum(w * mu)
        var = nu**2 * (1 - rho * rho) * DT * np.sum(w * v) + np.sum(w * (mu - m) ** 2)
        if not np.isfinite(m + var) or abs(m) > 15 or var <= 0:
            return series, False
        vscore = 0.0
        if np.isfinite(iv[i]):
            z = m + np.sqrt(var) * nodes
            if z.min() < grid[0] or z.max() > grid[-1]:
                return series, False
            mapped = np.interp(z, grid, mapping)
            expected = np.sum(weights * mapped)
            diff = iv[i] - expected
            vy = si**2 + np.sum(weights * (mapped - expected) ** 2)
            cov = np.sum(weights * (mapped - expected) * (z - m))
            m += cov * diff / vy
            var -= cov**2 / vy
            vscore = -0.5 * (np.log(2 * np.pi * vy) + diff**2 / vy)
        if not np.isfinite(m + var + joint + vscore) or var <= 0:
            return series, False
        series[i, 0] = m
        series[i, 1] = var
        series[i, 2] = rscore
        series[i, 3] = joint - rscore
        series[i, 4] = vscore
    return series, True


def path(x, initial, arrays, nodes=301):
    # The historical Q map uses a, nu and c_Q and is independent of c_P.
    v = x.copy()
    v[0] = initial
    p = hf.parameters(hf.THREE, v)
    p["c"] = x[0]
    grid, mapping = hf.three_halves_map(p, nodes)
    series, ok = direct_path(x, initial, *arrays, grid, mapping, hf.Z, hf.W)
    return series if ok else None


def native(r):
    x = coordinate(r)
    x[0] = r["parameters"]["c"]
    return x


def optimise(starts, base, arrays, initial, level=None):
    """Use the same nuisance bounds and quadrature. Only for the diagnostic, permit c=0."""
    scale = np.array(base["scale"])
    scale[0] = 10.0
    bounds = np.array(base["bounds"], float) / scale[:, None]
    bounds[0] = (0.0, np.inf)
    if level is not None:
        bounds[0] = (0.0, 0.0)

    def decode(u):
        x = u * scale
        if level is not None:
            x[0] = x[1] / level**2
        return x

    def fun(u):
        series = path(decode(u), initial, arrays)
        if series is None:
            return 1e8
        return -series[WARM:, 2:].sum(axis=1).mean()

    records = []
    for start in starts:
        opt = minimize(
            fun,
            start / scale,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(hf.OPTIONS, gtol=1e-7, ftol=1e-12),
        )
        check(opt.success and opt.fun < 1e8, str(opt.message))
        records.append(dict(native=decode(opt.x).tolist(), score=-float(opt.fun), nfev=opt.nfev))
    return sorted(records, key=lambda r: -r["score"])


def histories(c):
    return {cap: read(h.dest(c, NAME) if cap == 0.75 else output(cap, c)) for cap in CAPS}


def analyse(item):
    market, c, sample = item
    meta, full, median, _, dates = sample
    arrays = tuple(a[:-1] for a in full)
    rows = histories(c)
    n = len(dates) - WARM
    base = rows[0.75]
    check(n == base["n_scored"] and base["hashes"] == meta["hashes"], market)
    comparison = []
    fixed = {}
    originals = {}
    for cap, r in rows.items():
        x = native(r)
        series = path(x, coordinate(r)[0], arrays)
        production, ok = hf.evaluate(hf.THREE, arrays, coordinate(r), DT)
        check(ok and series is not None, market)
        actual = np.column_stack([series[:, :2], series[:, 2:].sum(axis=1)])
        error = float(np.max(abs(actual - production[:, :3])))
        np.testing.assert_allclose(actual, production[:, :3], atol=2e-9, rtol=1e-10)
        original = series[WARM:, 2:]
        originals[cap] = original
        np.testing.assert_allclose(original.sum() / n, r["mean_score"], atol=1e-11, rtol=0)
        common = path(x, median, arrays)[WARM:, 2:]
        fixed[cap] = common
        effect = original - originals[0.75]
        p = r["parameters"]
        # Freeze all coefficients except c and the initial state at the baseline.
        isol = native(base)
        isol[0] = isol[1] / cap**2
        isolated = path(isol, median, arrays)[WARM:, 2:]
        # The previous close is known at the start of the scored date.
        stress = np.exp(arrays[2][WARM - 1 : -1]) >= 0.30
        shift = (common - original).sum()
        gap = abs(r["runs"][0]["mean_nll"] - r["runs"][1]["mean_nll"]) * n
        comparison.append(
            dict(
                market=market,
                date=meta["date"],
                cap=cap,
                level=coordinate(r)[0],
                **p,
                score=r["mean_score"],
                scored=n,
                log_gain=effect.sum(),
                **dict(zip(CHANNELS, effect.sum(axis=0), strict=True)),
                fixed_initial_score_change=shift,
                isolated_c_gain=(isolated - fixed[0.75]).sum(),
                high_vix_days=int(stress.sum()),
                high_vix_gain=effect[stress].sum(),
                other_gain=effect[~stress].sum(),
                high_vix_vix_gain=effect[stress, 2].sum(),
                rms=r["stationary_rms_vol"],
                alpha=2 + 2 * p["c"] / p["nu"] ** 2,
                log_drift_slope=p["c"] + 0.5 * p["nu"] ** 2,
                half_life=r["half_life"],
                start_score_gap=gap,
                replay_max_error=error,
                map_error=r["checks"]["log_map_max_abs"],
                fine_score_change=n * r["checks"]["refined_score_gap"],
            )
        )
    # Recover previous physical results with c as a free coordinate, a common initial
    # volatility scale and two distinct starts. The closure at c=0 is a diagnostic.
    runs = optimise([native(rows[0.75]), native(rows[5.0])], base, arrays, median)
    x = np.asarray(runs[0]["native"])
    eps = 0.01
    right = x.copy()
    right[0] += eps
    series = path(x, median, arrays)[WARM:, 2:]
    delta = (path(right, median, arrays)[WARM:, 2:] - series).sum(axis=0) / eps
    # Hold the index-map coefficient above its own floor as a separate one-sided test.
    higher_q = x.copy()
    higher_q[4] += eps
    delta_q = (path(higher_q, median, arrays)[WARM:, 2:] - series).sum() / eps
    limit = dict(
        market=market,
        date=meta["date"],
        initial=median,
        c=x[0],
        a=x[1],
        nu=x[2],
        rho=x[3],
        q_excess=x[4],
        rms=np.sqrt(x[1] / (x[0] + 0.5 * x[2] ** 2)),
        gain=(series - fixed[0.75]).sum(),
        gain_over_5=(series - fixed[5.0]).sum(),
        dc=delta.sum(),
        dcq=delta_q,
        **{"dc_" + k: v for k, v in zip(CHANNELS, delta, strict=True)},
        start_score_gap=n * (runs[0]["score"] - runs[1]["score"]),
        second_c=runs[1]["native"][0],
        fine_change=(path(x, median, arrays, 601)[WARM:, 2:] - series).sum(),
    )
    profile = []
    for level in (
        [0.35, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0]
        if market == "SPXW"
        else [0.75, 1.0, 1.5, 2.5, 5.0]
    ):
        result = optimise(
            [native(rows[0.75 if level <= 1.0 else 2.5])], base, arrays, median, level
        )[0]
        co, a, nu, rho, q, *_ = result["native"]
        profile.append(
            dict(
                market=market,
                level=level,
                c=co,
                a=a,
                nu=nu,
                rho=rho,
                q_excess=q,
                gain=n * result["score"] - fixed[0.75].sum(),
                rms=np.sqrt(a / (co + 0.5 * nu**2)),
            )
        )
    print(
        market,
        "direct c %.6f a %.5f gain %.5f dc %.5f, channels @2.50"
        % (x[0], x[1], limit["gain"], limit["dc"]),
        [round(comparison[1][k], 4) for k in CHANNELS],
        flush=True,
    )
    return comparison, limit, profile, runs


def run_local(workers=5):
    start = perf_counter()
    _, hashes = input_set()
    data = h.old.samples(cases())
    tasks = [(m, c, data[m]) for m, c in cases().items()]
    with ThreadPoolExecutor(workers) as pool:
        outcomes = list(pool.map(analyse, tasks))
    for idx, name in enumerate(["history_comparison", "direct_c", "profile"]):
        rows = [r for result in outcomes for r in ([result[idx]] if idx == 1 else result[idx])]
        pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False)
    write(HERE / "direct_runs.json", {v[1]["market"]: v[3] for v in outcomes})
    inputs = [output(k, c) for k in CAPS[1:] for c in cases().values()]
    outputs = [
        HERE / k
        for k in ["history_comparison.csv", "direct_c.csv", "profile.csv", "direct_runs.json"]
    ]
    write(
        HERE / "profile_record.json",
        dict(
            seconds=perf_counter() - start,
            inputs=hashes | hf.digests(inputs + [Path(__file__)]),
            outputs=hf.digests(outputs),
        ),
    )


if __name__ == "__main__":
    run_local()
