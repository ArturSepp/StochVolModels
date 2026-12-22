"""Reproduce the stationary-law exhibits without fitting, option pricing or staging."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from enum import Enum
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import stochvolmodels as svm

from . import diagnostics as d, exhibits as ex
from .diagnostics import HERE, PROD, PNG, MODELS, INDEX, hf, check

RECORD = HERE / "run_record.json"
MODULE = "papers.robust_volatility_models_2026.replication.stationary_law_diagnostics_20261221.run"


class Locals(Enum):
    BUILD = "build"
    VERIFY = "verify"


def read(path):
    return json.loads(path.read_bytes())


def environment():
    check(Path(svm.__file__).resolve().is_relative_to(hf.REPO / "src"), "Use this checkout's src")
    return dict(
        python=platform.python_version(),
        executable=sys.executable,
        prefix=sys.prefix,
        source=Path(svm.__file__).relative_to(hf.REPO).as_posix(),
        packages={
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "pandas",
                "matplotlib",
                "pillow",
                "numba",
                "stochvolmodels",
            )
        },
    )


def fingerprints():
    """Bind the two production files, original PNG and each of the 24 selected histories."""
    run = read(PROD / "run_record.json")
    check(run.pop("payload_sha256") == hf.payload_hash(run), "Production record checksum")
    panel = read(PROD / "panel_record.json")
    baseline = hf.digests(
        [
            PROD / name
            for name in ("stationary_summary.csv", "historical.csv", PNG, "panel_record.json")
        ]
    )
    check(all(run["outputs"][k] == v for k, v in baseline.items()), "Changed production input")
    hist, _ = d.inputs()
    histories = hf.digests([hf.REPO / file for file in hist.history_file])
    known = panel["inputs"] | panel["outputs"]
    check(
        len(histories) == 24 and all(known[k] == v for k, v in histories.items()),
        "History checksum",
    )
    # Reuse the data loader's manifest, including source data, cutoff references and read-only panel.
    frozen = (
        d.panel.fingerprints(d.cases())
        | baseline
        | histories
        | hf.digests([PROD / "run_record.json"])
    )
    sources = [
        Path(m.__file__).resolve()
        for m in (
            d.wd,
            d.wd.h,
            d.density,
            d.density.source,
            d.panel,
            d.panel.examples,
            d.panel.core,
            d.panel.study,
            d.panel.design,
            hf,
            hf.original,
            hf.physical,
            hf.risklab,
        )
    ]
    scripts = hf.digests([Path(__file__).resolve(), Path(d.__file__), Path(ex.__file__), *sources])
    scripts.update({k: v for k, v in frozen.items() if k.endswith(".py")})
    return dict(scripts=scripts, inputs={k: v for k, v in frozen.items() if k not in scripts})


def checks(df, figure):
    laws = df[df.model != "Observed"]
    obs = df[df.model == "Observed"]
    closed = laws[laws.family.isin(("Gamma", "Inverse gamma"))]
    check(
        len(laws) == 24
        and len(obs) == 4
        and len(closed) == 16
        and laws.index_distance.between(0, 1).all()
        and df.normal_distance.between(0, 1).all()
        and obs.index_distance.isna().all(),
        "Diagnostic rows",
    )
    check(
        (
            laws.loc[
                laws.model == "ExpOU", ["log_sigma_skewness", "log_sigma_excess", "normal_distance"]
            ]
            == 0
        )
        .all()
        .all(),
        "Exponential OU is Gaussian in log volatility",
    )
    return dict(
        K1=dict(laws=len(laws), max_mass_error=float(laws.mass_error.max())),
        K2=dict(closed_forms=len(closed), max_abs_error=float(closed.moment_error.max())),
        K3=dict(
            median_maps=len(laws),
            max_abs_error=float(laws.map_error.max()),
            max_refinement=float(laws.refinement_error.max()),
            max_clamped_mass=float(laws.clamped_mass.max()),
        ),
        K4=obs.set_index("index_name")[
            ["sample_start", "score_start", "sample_end", "sample_n", "scored_n"]
        ].to_dict("index"),
        K5=figure,
    )


def write(path, body):
    path.parent.mkdir(exist_ok=True)
    path.write_text(body, encoding="utf-8", newline="\n")


def report(df, k):
    x = df.set_index(["asset", "model"])
    best = {asset: x.loc[asset].index_distance.idxmin() for asset in INDEX}
    check(
        list(best.values()) == ["Linear", "Quadratic", "Quadratic", "Heston"],
        "Review interpretation",
    )

    def number(asset, model, column="index_distance"):
        return f"{x.loc[(asset, model), column]:.3f}"

    def minimum(asset):
        return number(asset, best[asset])

    q = x.xs("Quadratic", level="model").normal_distance
    out = [
        "# Stationary log volatility and observed volatility indices",
        "",
        "Appendix D · Four historical estimates per specification · 21 December 2026",
        "",
        "## What the comparisons show",
        "",
        f"Exponential OU is Gaussian in log volatility by construction, and quadratic LogSV is the closest of the other five specifications on every asset (distance {q.min():.3f}–{q.max():.3f}). "
        f"The smallest index distances come from linear LogSV for VIX ({minimum('SPXW')}), quadratic LogSV for GVZ ({minimum('GLD')}) and VXTLT ({minimum('TLT')}), and Heston for BTC DVOL ({minimum('BTC')}). "
        f"Even the closest distribution can miss the direction of asymmetry, as quadratic LogSV gives log VXTLT skewness of {number('TLT', 'Quadratic', 'log_index_skewness')} against {number('TLT', 'Observed', 'log_index_skewness')} observed.",
        "",
        "## Samples and warm-up",
        "",
        "The figure uses the full estimation dates. The index comparison starts at observation 22 and ends on the last session before each option surface. The last two columns show the effect of removing the first 21 observations on log-index skewness. Only the scored column enters the comparison.",
        "",
        "| Example | Index | First observation | First scored | Last scored | Full n | Scored n | Full skew | Scored skew |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in df[df.model == "Observed"].itertuples():
        out.append(
            f"| {r.asset} | {r.index_name} | {r.sample_start} | {r.score_start} | {r.sample_end} | {r.sample_n:,} | {r.scored_n:,} | {r.full_sample_log_index_skewness:.4f} | {r.log_index_skewness:.4f} |"
        )
    out.extend(
        [
            "",
            "Bloomberg supplies VIX, GVZ and VXTLT. BTC uses Deribit DVOL at 08:00 UTC. The loader retains the historical filter’s alignment, including the Risk Lab SPY realised variance history for SPX. The estimates come from `direct_c/results` with the 3/2 shape floor of 2.01. All models retain their own historical index coefficient and measurement noise. No parameters were refitted and no options were repriced.",
            "",
            "## W1 and W2 by asset",
            "",
            "**Normal** is the Kolmogorov distance to a Gaussian with the same mean and variance as the physical log volatility. The observed row applies this comparison to the empirical log index. **Index** is the distance from the stationary model log index to that empirical distribution. Both distances are unitless. Bold entries mark the smallest index distance per asset. Excess is kurtosis less three. The observed moments use the empirical distribution with equal mass per session.",
            "",
            "These are descriptive comparisons of marginal distributions. They do not test time dependence or forecasting performance. The series are persistent, so no independent-sample significance tests are used.",
        ]
    )
    for asset, name in INDEX.items():
        out.extend(
            [
                "",
                f"### {asset} · {name}",
                "",
                "| Specification | Log σ skew | Log σ excess | Normal | Log index skew | Index |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for m in (*MODELS, "Observed"):
            r = x.loc[asset, m]
            stats = (
                "— | —"
                if m == "Observed"
                else f"{r.log_sigma_skewness:.4f} | {r.log_sigma_excess:.4f}"
            )
            distance = "—" if m == "Observed" else f"{r.index_distance:.4f}"
            if m == best[asset]:
                distance = "**" + distance + "**"
            out.append(
                f"| {r.specification} | {stats} | {r.normal_distance:.4f} | {r.log_index_skewness:.4f} | {distance} |"
            )
    out.extend(
        [
            "",
            "## Computation",
            "",
            r"Let $U=\log\sigma$ and $X=\sigma^p$ be the model’s native state, with $p=2$ for variance and $p=1$ for volatility. For a gamma variable of shape $a$ and rate $b$, $E[U]=(\psi(a)-\log b)/p$. For an inverse gamma of shape $a$ and scale $q$, $E[U]=(\log q-\psi(a))/p$. Both have variance $\psi_1(a)/p^2$, excess $\psi_3(a)/\psi_1(a)^2$ and skewness $\pm\psi_2(a)/\psi_1(a)^{3/2}$, with the plus sign for gamma. Quadratic LogSV uses quadrature of the log GIG density. The continuous Normal distance is evaluated at all density crossings.",
            "",
            r"For the filter’s 30-day map $F$ and its estimated independent Gaussian error with standard deviation $s_V$, the log-index CDF at $y$ is $\int \Phi((y-\log F(e^u))/s_V) f_U(u)\,du$. Measurement error adds $s_V^2$ to the variance and leaves the third central moment unchanged. Quadrature splits at the map knots and uses the same endpoint convention as the filter. For each sorted observation the calculation checks both limits of the empirical CDF, including ties. The index comparison retains the fitted location and scale.",
            "",
            "## Validation",
            "",
            f"- **K1 passed.** All 24 histories match the unrounded production estimates, law parameters and five quantiles. The largest absolute mass error was {k['K1']['max_mass_error']:.3g} (limit 1e-10).",
            f"- **K2 passed.** For the 16 gamma and inverse-gamma laws the maximum absolute difference between closed forms and independent quadrature over mean, standard deviation, skewness and excess was {k['K2']['max_abs_error']:.3g} (limit 1e-8).",
            f"- **K3 passed.** Across 24 stationary medians the largest difference from the filter map in levels or logs was {k['K3']['max_abs_error']:.3g} (limit 1e-8). Doubling the quadrature order from 12 to 24 changed the CDFs and index statistics by at most {k['K3']['max_refinement']:.3g}. The largest stationary probability outside a tabulated map was {k['K3']['max_clamped_mass']:.3g}.",
            "- **K4 passed.** Counts, first and last scored dates, source hashes and cutoffs match all 24 historical records. The sample table gives the four windows.",
            f"- **K5 passed.** The original PNG reproduced pixel for pixel. All {k['K5']['pairs']:,} coordinate pairs across the 24 curves and all axis limits were unchanged after updating the titles and line styles.",
            "",
            "## Files and reproduction",
            "",
            "[Table fragment](tables/stationary_diagnostics.tex) · [All statistics](stationary_diagnostics.csv) · [Figure](figures/stationary_log_vol_densities.png) · [Vector figure](figures/stationary_log_vol_densities.pdf) · [Run record](run_record.json)",
            "",
            "Run from the repository root with the frozen histories and local input files listed in the run record. Verification recomputes the diagnostics in a temporary directory and compares all output hashes.",
            "",
            "```powershell",
            r"$env:PYTHONPATH = (Resolve-Path src).Path",
            "$env:MPLBACKEND = 'Agg'",
            "$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:NUMEXPR_NUM_THREADS = '1'",
            r"$py = 'C:\Python\StochVolModels312\Scripts\python.exe'",
            f"& $py -B -m {MODULE} build",
            f"& $py -B -m {MODULE} verify",
            "```",
            "",
        ]
    )
    return "\n".join(out)


def render(dest):
    df, rows, laws = d.compute()
    k = checks(df, ex.figure(dest, rows, laws))
    df.to_csv(dest / ex.CSV, index=False, lineterminator="\n")
    write(dest / ex.TEX, ex.table(df))
    write(dest / ex.REPORT, report(df, k))
    csv = pd.read_csv(dest / ex.CSV, float_precision="round_trip")
    check(ex.table(csv) == (dest / ex.TEX).read_text(encoding="utf-8"), "Table and CSV disagree")
    hashes = {
        str((HERE / path).relative_to(hf.REPO).as_posix()): d.density.digest(dest / path)
        for path in ex.OUTPUTS
    }
    return dict(checks=k, outputs=hashes)


def run_local(local=Locals.BUILD):
    env = environment()
    refs = fingerprints()
    if local == Locals.BUILD:
        results = render(HERE)
        check(refs == fingerprints(), "Production inputs changed during build")
        record = dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            environment=env,
            horizon_days=30,
            warmup=21,
            quadrature_orders=[12, 24],
            shape_floor=2.01,
            hash_algorithm="SHA-256",
            **refs,
            **results,
        )
        record["payload_sha256"] = hf.payload_hash(record)
        write(RECORD, json.dumps(record, indent=2, allow_nan=False) + "\n")
    elif local == Locals.VERIFY:
        record = read(RECORD)
        check(record.pop("payload_sha256") == hf.payload_hash(record), "Run record checksum")
        check(all(record[k] == v for k, v in refs.items()), "Script or input checksum")
        check(record["environment"]["packages"] == env["packages"], "Package versions changed")
        check(record["outputs"] == hf.digests([HERE / p for p in ex.OUTPUTS]), "Output checksum")
        with TemporaryDirectory(dir=HERE) as tmp:
            fresh = render(Path(tmp))
            for key, value in fresh.items():
                check(value == record[key], f"Replay mismatch in {key}")
    else:
        raise ValueError(local)
    print(
        local.value,
        "K1-K5 passed",
        len(refs["scripts"]),
        "sources",
        len(refs["inputs"]),
        "inputs",
        len(record["outputs"]),
        "outputs",
    )
    print(json.dumps(record["checks"], indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("local", nargs="?", choices=[m.value for m in Locals], default="build")
    run_local(local=Locals(cli.parse_args().local))
