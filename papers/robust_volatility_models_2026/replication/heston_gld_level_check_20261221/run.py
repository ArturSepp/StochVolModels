"""GLD Heston level restriction using the frozen Appendix C filter and sample.

Run with -B -m from the repository root with src on PYTHONPATH. The module uses
fit_history for both fits. A scoped design override fixes only L in the second fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import gamma

from ..historical_filter_all_models_20261220 import filter_models as hf

HERE = Path(__file__).resolve().parent
ARCHIVE = hf.HERE / "gld/2024-03-28/Heston/history.json"
MANIFEST = hf.HERE / "run_record.json"
FITS = HERE / "fits.json"
PATHS = HERE / "paths.csv"
REPORT = HERE / "REPORT.md"
RECORD = HERE / "run_record.json"
N = 3834
MASS_LIMIT = 1.0e-4


class Locals(Enum):
    FIT = "fit"
    VERIFY = "verify"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(file, value):
    file.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=float) + "\n",
        encoding="utf8",
        newline="\n",
    )


def inputs():
    """Hash only the sources and data used for this GLD Heston exercise."""
    bbg = hf.original.BBG
    models = hf.REPO / "src/stochvolmodels/models"
    paths = [
        ARCHIVE,
        MANIFEST,
        hf.REFS["gld"],
        bbg / "bloomberg_request.json",
        bbg / "inputs/bloomberg_reference_cash_adjusted.csv",
        bbg / "inputs/bloomberg_volatility.csv",
        hf.physical.OUT / "inputs/gld_risklab.txt",
        Path(hf.__file__),
        Path(hf.physical.__file__),
        Path(hf.original.__file__),
        Path(hf.risklab.__file__),
        hf.physical.OUT / "panel_inputs.py",
        hf.physical.OUT / "oca_inputs.py",
        models / "one_factor.py",
        models / "_factor.py",
        models / "heston/factor.py",
        models / "heston/params.py",
    ]
    return hf.digests(paths)


def sample(hashes):
    archived = hf.read(ARCHIVE)
    baseline = hf.read(MANIFEST)
    require(
        baseline.pop("payload_sha256") == hf.payload_hash(baseline), "Historical manifest changed"
    )
    expected = {**baseline["inputs"], **baseline["script"], **baseline["outputs"]}
    for name, value in hashes.items():
        if name != MANIFEST.relative_to(hf.REPO).as_posix():
            require(expected[name] == value, f"Historical dependency changed: {name}")
    require(hf.OPTIONS == baseline["optimizer"], "Optimizer options changed")
    z, w = np.polynomial.hermite.hermgauss(7)
    np.testing.assert_array_equal(hf.Z, z * np.sqrt(2))
    np.testing.assert_array_equal(hf.W, w / np.sqrt(np.pi))
    data = hf.sample("gld")
    meta, full, median, _, dates = data
    require(all(meta[k] == archived[k] for k in meta), "GLD sample differs from stored Heston fit")
    require(
        len(dates) == N == meta["n"] == meta["index_n"] and meta["rv_n"] == 3815, "Sample counts"
    )
    require(
        dates.is_unique and dates.is_monotonic_increasing and str(dates[-1].date()) == "2024-03-27",
        "Invalid GLD dates",
    )
    require(
        all(len(a) == N + 1 for a in full) and meta["date"] == "2024-03-28", "Missing closing row"
    )
    require(
        median == archived["median_index"] and abs(median - 0.1694) < 1e-14, "GVZ median changed"
    )
    starts, box, scale, fields = hf.design("gld", hf.HESTON, median)
    require(starts == [r["start"] for r in archived["runs"]] and len(starts) == 2, "Starts changed")
    require([list(pair) for pair in box] == archived["bounds"], "Bound inputs changed")
    require(
        list(fields) == archived["optimizer_fields"] and fields[0] == "L", "Parameter order changed"
    )
    np.testing.assert_array_equal(scale, archived["scale"])
    require(
        archived["year"] == 252 and archived["coordinate"] == "V", "Annualisation or state changed"
    )
    return archived, data


def refit(data, archived):
    """Use both stored starts and minimise the same loss with L fixed at the observed median."""
    free = hf.fit_history("gld", hf.HESTON, data)
    m = data[2]
    starts = [[m, *run["start"][1:]] for run in archived["runs"]]
    box = [(m, m), *map(tuple, archived["bounds"][1:])]
    design = starts, box, np.array(archived["scale"]), tuple(archived["optimizer_fields"])
    # Equal bounds remove this coordinate in SciPy's L-BFGS-B. The override
    # lasts for one call and leaves both the source and the stored designs intact.
    with patch.object(hf, "design", return_value=design):
        fixed = hf.fit_history("gld", hf.HESTON, data)
    return {"free": free, "restricted": fixed}


def active(fit, vector):
    """Identify active bounds on the estimated parameters, excluding the fixed level."""
    result = []
    for name, x, (lo, hi) in zip(fit["optimizer_fields"], vector, fit["bounds"], strict=True):
        if lo == hi:
            continue
        for side, bound in (("lower", lo), ("upper", hi)):
            if bound is not None and np.isclose(x, bound, rtol=1.0e-8, atol=1.0e-10):
                result.append(f"{name} {side} ({bound:g})")
    return result


def stats_pct(vol):
    low, med, high = np.quantile(100 * vol, [0.05, 0.50, 0.95])
    return dict(mean=float(np.mean(100 * vol)), median=float(med), p05=float(low), p95=float(high))


def prediction(history, arrays, x, mapping, dt):
    """Recover Appendix C pre-index moments and independently replay the GVZ update.

    The supplied path contains posterior means and variances but only the
    nonpositive-node mass from the prediction. Weight the previous posterior
    by today's return and any RV observation before propagating V to the close.
    """
    level, kappa, nu, rho, _, offset, rv_noise, index_noise = x
    theta = level**2
    ret, logrv, loggvz = arrays
    prior = np.vstack(([theta, (0.70 * theta) ** 2], history[:-1, :2]))
    state = prior[:, 0, None] + np.sqrt(prior[:, 1, None]) * hf.Z
    loading = np.sqrt(np.maximum(state, 0.0))
    sigma = np.maximum(loading, 1.0e-6)
    log_weights = np.log(hf.W) - np.log(sigma) - 0.5 * (ret[:, None] / (sigma * np.sqrt(dt))) ** 2
    use = np.isfinite(logrv)
    with np.errstate(divide="ignore"):
        residual = (logrv[use, None] - np.log(dt) - 2 * np.log(loading[use]) - offset) / rv_noise
    log_weights[use] -= 0.5 * residual**2
    weights = softmax(log_weights, axis=1)
    step = state + kappa * (theta - state) * dt + nu * rho * loading * ret[:, None] / sigma
    mean = (weights * step).sum(axis=1)
    var = (weights * ((step - mean[:, None]) ** 2 + nu**2 * (1 - rho**2) * dt * loading**2)).sum(
        axis=1
    )
    nodes = mean[:, None] + np.sqrt(var[:, None]) * hf.Z
    mass = (nodes <= 0) @ hf.W
    # Heston uses a linear polynomial in nonnegative variance before applying log.
    mapped = 0.5 * np.log(np.polynomial.polynomial.polyval(np.maximum(nodes, 0.0), mapping))
    forecast = mapped @ hf.W
    centered = mapped - forecast[:, None]
    innovation_var = index_noise**2 + centered**2 @ hf.W
    cov = ((nodes - mean[:, None]) * centered) @ hf.W
    filtered = mean + cov / innovation_var * (loggvz - forecast)
    filtered_var = var - cov**2 / innovation_var
    np.testing.assert_allclose(mass, history[:, 4], rtol=0, atol=1e-15)
    replay = np.column_stack((filtered, filtered_var))
    np.testing.assert_allclose(replay, history[:, :2], rtol=1e-11, atol=1e-13)
    return mean, float(np.max(np.abs(replay - history[:, :2])))


def recover_path(fit, arrays, dates):
    """Run the production filter on only the likelihood sample and recover its prediction."""
    x = np.array(fit["runs"][fit["selected_start"] - 1]["x"])
    p = hf.parameters(hf.HESTON, x)
    require(p == fit["parameters"], "Parameter conversion failed")
    dt = 1 / fit["year"]
    grid, mapping = hf.vix_map(hf.HESTON, p)
    path, ok = hf.filter_path(hf.HESTON, *arrays, x, grid, mapping, hf.Z, hf.W, dt)
    require(ok and np.isfinite(path).all() and (path[:, 0] > 0).all(), "Invalid Heston path")
    np.testing.assert_allclose(path[-1, :2], fit["prior_state"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(path[:, 2].mean(), fit["mean_score"], rtol=0, atol=1e-12)
    predicted, error = prediction(path, arrays, x, mapping, dt)
    mass = path[:, 4]
    diag = fit["diagnostics"]
    np.testing.assert_allclose(
        [mass.mean(), mass.max()],
        [diag["predicted_nonpositive_mean"], diag["predicted_nonpositive_max"]],
        rtol=0,
        atol=1e-15,
    )
    require(str(dates[mass.argmax()].date()) == diag["first_peak_date"], "Peak date mismatch")
    rate = 2 * p["kappa"] / p["nu"] ** 2
    shape = rate * p["theta"]
    stationary = 100 * np.sqrt(gamma.ppf([0.05, 0.50, 0.95], a=shape, scale=1 / rate))
    result = dict(
        L=x[0],
        shape=shape,
        rate=rate,
        feller=bool(shape >= 1),
        stationary_sigma_pct=dict(zip(("p05", "median", "p95"), stationary, strict=True)),
        filtered_sigma_pct=stats_pct(np.sqrt(path[:, 0])),
        total_score=float(path[:, 2].sum()),
        active_bounds=[active(fit, r["x"]) for r in fit["runs"]],
        posterior_replay_max_error=error,
        nonpositive_sessions=int((mass > 0).sum()),
    )
    return result, dict(
        filtered_V=path[:, 0],
        predicted_V_pre_GVZ=predicted,
        filtered_sigma_pct=100 * np.sqrt(path[:, 0]),
        score=path[:, 2],
        nonpositive_mass=mass,
    )


def compare(fits, data, archived):
    meta, full, m, _, dates = data
    arrays = tuple(x[:-1] for x in full)
    gvz = np.exp(arrays[2])
    np.testing.assert_allclose(np.median(gvz), m, rtol=0, atol=1e-15)
    frame = pd.DataFrame(dict(date=dates.strftime("%Y-%m-%d"), GVZ_pct=100 * gvz))
    f, g = fits["free"], fits["restricted"]
    for name in ("free", "restricted"):
        fit = fits[name]
        require(all(fit[k] == v for k, v in meta.items()), "Fit used a different sample")
        require(
            fit["optimizer_fields"] == f["optimizer_fields"] and fit["scale"] == archived["scale"],
            "Unexpected search coordinates",
        )
        require(len(fit["runs"]) == 2 and all(r["success"] for r in fit["runs"]), "Convergence")
        require(
            fit["selected_start"] - 1 == np.argmin([r["mean_nll"] for r in fit["runs"]]), "Winner"
        )
        for run, old in zip(fit["runs"], archived["runs"], strict=True):
            expected = old["start"].copy()
            if name == "restricted":
                expected[0] = m
            require(run["start"] == expected, "A start changed")
            if name == "restricted":
                require(run["x"][0] == m, "Level not fixed")
            path, ok = hf.evaluate(hf.HESTON, arrays, np.array(run["x"]), 1 / 252)
            require(
                ok and abs(path[:, 2].mean() + run["mean_nll"]) < 1e-12, "Endpoint score mismatch"
            )
        metrics, columns = recover_path(fit, arrays, dates)
        fit["summary"] = metrics
        for suffix, values in columns.items():
            frame[name + "_" + suffix] = values
    require([list(x) for x in f["bounds"]] == archived["bounds"], "Free bounds changed")
    require(
        [list(x) for x in g["bounds"]] == [[m, m], *archived["bounds"][1:]], "Restriction mismatch"
    )
    delta = f["mean_score"] - g["mean_score"]
    frame["score_gain_free"] = frame.free_score - frame.restricted_score
    loss = N * delta
    np.testing.assert_allclose(frame.score_gain_free.sum(), loss, rtol=0, atol=1e-10)
    f["summary"]["loss_vs_free"] = 0.0
    g["summary"]["loss_vs_free"] = loss
    errors = {
        key: abs(f["parameters"][key] - v) / abs(v) if v else abs(f["parameters"][key])
        for key, v in archived["parameters"].items()
    }
    old_x = archived["runs"][archived["selected_start"] - 1]["x"]
    errors["L"] = abs(f["summary"]["L"] / old_x[0] - 1)
    score_error = abs(f["mean_score"] - archived["mean_score"])
    gap = abs(g["runs"][0]["mean_nll"] - g["runs"][1]["mean_nll"])
    mass = g["diagnostics"]["predicted_nonpositive_mean"]
    checks = dict(
        K1=dict(
            passed=max(errors.values()) <= 1e-6 and score_error <= 1e-8,
            relative_errors=errors,
            max_relative_error=max(errors.values()),
            mean_score_error=score_error,
        ),
        K2=dict(
            passed=bool(gap <= 1e-6 and all(r["success"] for r in g["runs"])),
            restricted_score_gap=gap,
            active_bounds=g["summary"]["active_bounds"],
        ),
        K3=dict(
            passed=bool(mass <= MASS_LIMIT),
            restricted_mean=mass,
            threshold=MASS_LIMIT,
            restricted_max=g["diagnostics"]["predicted_nonpositive_max"],
        ),
    )
    fits.update(
        gvz_pct=stats_pct(gvz),
        checks=checks,
        fixed_theta_only_shape=f["summary"]["rate"] * m**2,
        total_log_likelihood_loss=loss,
        mean_score_loss=delta,
    )
    return frame


def interpretation(fits):
    f, g = fits["free"], fits["restricted"]
    a, b = f["summary"], g["summary"]
    loss = fits["total_log_likelihood_loss"]
    lower = g["parameters"]["nu"] < f["parameters"]["nu"]
    supported = (
        loss > 0
        and (b["shape"] <= 1 or lower)
        and a["filtered_sigma_pct"]["median"] < a["stationary_sigma_pct"]["median"]
    )
    if not fits["checks"]["K3"]["passed"]:
        verdict = "The negative-mass diagnostic makes the restriction test inconclusive"
    elif supported:
        verdict = "The comparison supports the lower-tail explanation"
    else:
        verdict = "The refit does not support the proposed lower-tail mechanism"
    return (
        f"The free fit has a filtered median of {a['filtered_sigma_pct']['median']:.2f}% "
        f"against a stationary median of {a['stationary_sigma_pct']['median']:.2f}%, "
        f"and fixing the level at {100 * g['median_index']:.2f}% costs {loss:.2f} log-likelihood units. "
        rf"{verdict} as $\kappa$ moves from {f['parameters']['kappa']:.2f} to {g['parameters']['kappa']:.2f}, "
        rf"$\nu$ from {f['parameters']['nu']:.4f} to {g['parameters']['nu']:.4f} "
        f"and the Gamma shape from {a['shape']:.3f} to {b['shape']:.3f}."
    )


def report(fits, frame):
    pair = [fits["free"], fits["restricted"]]
    f, g = pair
    rows = []

    def row(label, values, fmt=".6f"):
        cells = [format(v, fmt) if fmt else v for v in values]
        rows.append(f"| {label} | {cells[0]} | {cells[1]} |")

    def summary(label, key, fmt=".6f"):
        row(label, [fit["summary"][key] for fit in pair], fmt)

    summary(r"Physical RMS volatility $L=\sqrt{\theta}$", "L", ".6%")
    for label, field in [
        (r"Long-run variance $\theta$", "theta"),
        (r"Physical speed $\kappa$", "kappa"),
        (r"Diffusion loading $\nu$", "nu"),
        (r"Correlation $\rho$", "rho"),
        (r"Pricing speed $\kappa_Q$", "kappa_Q"),
        ("Log RV offset", "log_RV_offset"),
        ("Log RV noise", "log_RV_noise"),
        ("Log index noise", "log_VIX_noise"),
    ]:
        row(label, [r["parameters"][field] for r in pair], ".8f")
    row("Mean log score", [fit["mean_score"] for fit in pair], ".10f")
    summary("Total log score", "total_score")
    summary("Total log-likelihood loss relative to free", "loss_vs_free")
    summary(r"Gamma shape $2\kappa\theta/\nu^2$", "shape")
    row(
        "Feller condition (shape ≥ 1)",
        ["Yes" if r["summary"]["feller"] else "No" for r in pair],
        None,
    )
    for group, container in [
        ("Stationary volatility", "stationary_sigma_pct"),
        ("Filtered volatility", "filtered_sigma_pct"),
        ("GVZ", "gvz_pct"),
    ]:
        for key, label in [
            ("mean", "mean"),
            ("median", "median"),
            ("p05", "5th percentile"),
            ("p95", "95th percentile"),
        ]:
            if group == "Stationary volatility" and key == "mean":
                continue
            values = [
                (fits[container] if group == "GVZ" else r["summary"][container])[key] for r in pair
            ]
            row(f"{group}, {label} (%)", values, ".3f")
    for key, label in [("mean", "Mean"), ("max", "Maximum")]:
        row(
            label + " predicted nonpositive mass",
            [fit["diagnostics"]["predicted_nonpositive_" + key] for fit in pair],
            ".8g",
        )
    row(
        "Sessions with nonpositive nodes",
        [fit["summary"]["nonpositive_sessions"] for fit in pair],
        "d",
    )
    for j in (0, 1):
        row(f"Start {j + 1} mean score", [-fit["runs"][j]["mean_nll"] for fit in pair], ".10f")
        row(
            f"Start {j + 1} active bounds",
            [", ".join(fit["summary"]["active_bounds"][j]) or "None" for fit in pair],
            None,
        )
    k1, k2, k3 = [fits["checks"][name] for name in ("K1", "K2", "K3")]

    def status(check):
        return "Pass" if check["passed"] else "Review"

    caution = (
        "The average is below the diagnostic threshold."
        if k3["passed"]
        else "**The average exceeds 1e-4. The projection may contribute to the restricted score penalty.**"
    )
    text = rf"""# Why does the GLD Heston filter estimate a 27% level?

Artur Sepp and Parviz Rakhmonov · *What Is a Robust Stochastic Volatility Model?*

## Conclusion

{interpretation(fits)}

## Matched GLD fits

The two filters use 3,834 GLD sessions from 2 January 2009 through 27 March 2024. GVZ is available on all sessions and five-minute realised variance on 3,815. The 28 March 2024 surface close is excluded from fitting, scores and path statistics.

| Quantity | Free level | Level fixed at median GVZ |
|---|---:|---:|
{chr(10).join(rows)}

$L$ is the square root of the long-run mean of variance. For the physical Heston process the stationary law of $V$ is Gamma with shape $2\kappa\theta/\nu^2$ and rate $2\kappa/\nu^2$. Stationary volatility quantiles are the square roots of the corresponding variance quantiles. Filtered volatility is the square root of each day's posterior mean of $V$, expressed in annual percent. The GVZ rows give the common index benchmark.

Substituting $\theta=M^2$ at the free fit's $\kappa$ and $\nu$ gives shape {fits["fixed_theta_only_shape"]:.6f}. Below one the stationary density of variance diverges at zero. Reoptimising the seven remaining parameters allows faster mean reversion to offset the lower level in $2\kappa\theta/\nu^2$. The comparison alone cannot establish why the free fit favours a high level.

The first session, with GVZ at {frame.GVZ_pct.iloc[0]:.2f}%, contributes {frame.score_gain_free.iloc[0]:.2f} units to the free fit's score advantage. The remaining {len(frame) - 1:,} sessions contribute {frame.score_gain_free.iloc[1:].sum():.2f} units at the same fitted parameters. This splits the daily scores without changing the sample or rerunning the filter.

## Checks

- **K1 · {status(k1)}.** The maximum relative difference from the archived free estimates was {k1["max_relative_error"]:.3e} (tolerance 1e-6). The absolute mean-score difference was {k1["mean_score_error"]:.3e} (tolerance 1e-8).
- **K2 · {status(k2)}.** Both restricted starts converged. Their mean scores differ by {k2["restricted_score_gap"]:.3e} (tolerance 1e-6). The table lists active bounds separately for both starts. The imposed equality on $L$ is excluded from the bound counts.
- **K3 · {status(k3)}.** The seven-node weight at predicted $V\leq0$ before the index update averaged {k3["restricted_mean"]:.8g} under the restriction. The peak was {k3["restricted_max"]:.8g} on {g["diagnostics"]["first_peak_date"]}. {caution} These are quadrature weights in a Gaussian prediction, not probabilities of negative variance in the continuous-time model.

## Method and files

The [original filter](../historical_filter_all_models_20261220/filter_models.py) uses seven Gauss–Hermite nodes and a 252-session year. Both runs use its two starts, bounds, scaling and L-BFGS-B options. Only the initial value and both bounds of $L$ change to the exact sample median $M={g["median_index"]:.6f}$ in the restriction, so $\theta={g["parameters"]["theta"]:.8f}$. Total loss is $3834$ times the free minus restricted mean score. The filter score is a quasi-log-likelihood.

[Daily paths](paths.csv) contain GVZ in percent, both filtered means in annual variance units, their square roots in percent, the two predictions before the GVZ update, daily scores, the free score advantage and nonpositive quadrature weights. The original path stores the posterior and the nonpositive mass. We reconstructed the pre-GVZ means after the return and RV step and independently replayed the index update. The largest absolute discrepancy in posterior means or variances was {max(r["summary"]["posterior_replay_max_error"] for r in pair):.3e}.

[Full fits and diagnostics](fits.json) · [Run record and hashes](run_record.json) · [Producer](run.py) · [Archived free fit](../historical_filter_all_models_20261220/gld/2024-03-28/Heston/history.json)

From the repository root with the StochVolModels Python environment active, run the following commands. Append **--verify** to the second command to check existing results without optimisation.

~~~powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m {__package__}.run
~~~
"""
    return text


def run_local(local: Locals = Locals.FIT):
    start = perf_counter()
    utc = datetime.now(timezone.utc).isoformat()
    script = sha(Path(__file__))
    hashes = inputs()
    archived, data = sample(hashes)
    elapsed = dict(inputs=perf_counter() - start)
    artifacts = (FITS, PATHS, REPORT)
    if local == Locals.FIT:
        fits = refit(data, archived)
    elif local == Locals.VERIFY:
        record = hf.read(RECORD)
        require(
            record.pop("payload_sha256") == hf.payload_hash(record), "Manifest checksum mismatch"
        )
        require(
            record["inputs"] == hashes and record["script"] == script, "Producer or inputs changed"
        )
        require(record["outputs"] == {f.name: sha(f) for f in artifacts}, "Output changed")
        fits = hf.read(FITS)
    else:
        raise ValueError(local)
    tick = perf_counter()
    frame = compare(fits, data, archived)
    text = report(fits, frame)
    require(
        hashes == inputs() and sha(Path(__file__)) == script, "Input or producer changed during run"
    )
    if local == Locals.FIT:
        save(FITS, fits)
        frame.to_csv(PATHS, index=False, lineterminator="\n")
        REPORT.write_text(text, encoding="utf8", newline="\n")
        elapsed.update(
            free=fits["free"]["seconds"],
            restricted=fits["restricted"]["seconds"],
            paths_checks_and_report=perf_counter() - tick,
            total=perf_counter() - start,
        )
        record = dict(
            started_utc=utc,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            python=platform.python_version(),
            platform=platform.platform(),
            packages={
                name: version(name)
                for name in ("stochvolmodels", "numpy", "scipy", "pandas", "numba", "llvmlite")
            },
            command="python -B -m " + __package__ + ".run",
            script=script,
            hash_algorithm="SHA-256",
            inputs_relative_to="repository root",
            inputs=hashes,
            outputs={f.name: sha(f) for f in artifacts},
            outputs_relative_to="producer directory",
            timings_seconds=elapsed,
            optimizer=hf.OPTIONS,
            nodes=hf.Z.tolist(),
            weights=hf.W.tolist(),
            checks=fits["checks"],
            payload_definition="SHA-256 of sorted compact JSON without payload_sha256",
        )
        record["payload_sha256"] = hf.payload_hash(record)
        save(RECORD, record)
    else:
        saved = pd.read_csv(PATHS, float_precision="round_trip")
        pd.testing.assert_frame_equal(frame, saved, check_exact=True)
        require(text == REPORT.read_text(encoding="utf8"), "Report mismatch")
        require(fits == hf.read(FITS), "Replayed metrics changed")
        print("Verified input and output hashes, all four endpoint scores and both paths.")
    print(interpretation(fits))
    print(json.dumps(fits["checks"], indent=2))
    require(
        fits["checks"]["K1"]["passed"] and fits["checks"]["K2"]["passed"],
        "Review K1/K2 in REPORT.md",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--verify", action="store_true", help="Verify the completed run without fitting."
    )
    run_local(local=Locals.VERIFY if cli.parse_args().verify else Locals.FIT)
