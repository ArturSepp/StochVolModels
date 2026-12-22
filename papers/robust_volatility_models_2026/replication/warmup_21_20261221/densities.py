"""Replay identical score windows and rebuild stationary volatility laws from the warm panel."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import foldnorm, ncx2, norm
from scipy.integrate import quad

from ..stationary_densities_20261221 import make_figure as density
from . import history as h

HERE = h.HERE
core, hf = h.core, h.hf
TAB = density.source
EXAMPLES = dict(zip(h.old.examples.EXAMPLES, density.EXAMPLES, strict=True))
ASSET = {"SPXW": "spx", "GLD": "gld", "TLT": "tlt", "BTC": "btc"}
NAMES = dict(zip(h.MODELS, hf.LABELS, strict=True))
RECORD = HERE / "comparisons.json"


def matched(r, model, arrays, burn):
    """Replay every start and return the selected path on the common scoring window."""
    gaps = []
    dt = 1 / r["year"]
    best = r["selected_start"] - 1
    for i, run in enumerate(r["runs"]):
        path, ok = hf.evaluate(model, arrays, np.asarray(run["x"]), dt)
        core.require(ok and run["success"] and np.isfinite(path).all(), "Endpoint failed")
        gaps.append(abs(path[burn:-1, 2].mean() + run["mean_nll"]))
        if i == best:
            np.testing.assert_allclose(
                path[-2:, :2], [r["prior_state"], r["closing_state"]], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(path[burn:-1, 2].mean(), r["mean_score"], rtol=0, atol=1e-12)
            tail = path[h.WARMUP : -1, 2]
    core.require(
        max(gaps) < 1e-12 and best == np.argmin([run["mean_nll"] for run in r["runs"]]),
        "Endpoint mismatch",
    )
    return tail, max(gaps)


def historical():
    cases = h.old.roster()
    data = h.old.samples(cases)
    rows = []
    errors = []
    for label, case in cases.items():
        meta, arrays, _, _, dates = data[label]
        for m, model in enumerate(h.MODELS):
            old = core.read(h.old.output(case, model))
            new = core.read(h.dest(case, model))
            core.require(all(old[k] == new[k] == v for k, v in meta.items()), label)
            core.require(
                new["score_start"] == str(dates[21].date()) and new["n_scored"] == len(dates) - 21,
                label,
            )
            a, e1 = matched(old, m, arrays, 0)
            b, e2 = matched(new, m, arrays, h.WARMUP)
            errors.extend([e1, e2])
            if model == "GARCH":
                for record, burn in ((old, 0), (new, h.WARMUP)):
                    _, err = matched(record["without_moment_cap"], m, arrays, burn)
                    errors.append(err)
            row = dict(
                market=label,
                asset=case["asset"],
                model=model,
                date=new["date"],
                example=label in EXAMPLES,
                start=meta["start"],
                scored_from=new["score_start"],
                end=meta["end"],
                n=meta["n"],
                scored=len(a),
                previous_published_score=old["mean_score"],
                old_score=a.mean(),
                new_score=b.mean(),
                delta_score=(b - a).mean(),
                log_gain=(b - a).sum(),
                new_start_gap=abs(new["runs"][0]["mean_nll"] - new["runs"][1]["mean_nll"]),
            )
            for name, r in (("old", old), ("new", new)):
                for k in ("speed", "half_life", "stationary_rms_vol", "moment_usage"):
                    row[name + "_" + k] = r.get(k)
                for k, v in r["parameters"].items():
                    row[name + "_param_" + k] = v
                row[name + "_initial_level"] = r["runs"][r["selected_start"] - 1]["x"][0]
            rows.append(row)
    frame = pd.DataFrame(rows)
    for name in ("previous_published", "old", "new"):
        frame[name + "_rank"] = (
            frame.groupby("market")[name + "_score"].rank(ascending=False, method="min").astype(int)
        )
    frame.to_csv(HERE / "historical.csv", index=False, lineterminator="\n")
    core.require(len(rows) == 266 and len(errors) == 608, "Replay count")
    return frame, dict(
        max_score_error=max(errors),
        endpoints=2 * len(errors),
        negative_gains=int((frame.log_gain < -1e-6).sum()),
    )


class Folded:
    """Density of log |Y| for a signed Gaussian stationary state Y."""

    def __init__(self, p):
        self.mu = p["theta"]
        self.sd = p["nu"] / np.sqrt(2 * p["kappa"])

    def density(self, u):
        x = np.exp(u)
        return x * (norm.pdf(x, self.mu, self.sd) + norm.pdf(-x, self.mu, self.sd))

    def check(self, p):
        q = foldnorm.ppf(density.LEVELS, abs(self.mu) / self.sd, scale=self.sd)
        reference = ncx2.cdf((q / self.sd) ** 2, 1, (self.mu / self.sd) ** 2)
        cdf = np.max(abs(reference - density.LEVELS))
        mass = abs(quad(self.density, -80, 10, points=np.log(q), epsabs=1e-12, epsrel=1e-12)[0] - 1)
        core.require(mass < 1e-8 and cdf < 1e-8, "Folded Gaussian verification")
        return dict(
            **p,
            native_state="Y",
            family="Folded normal",
            negative_prob=norm.cdf(-self.mu / self.sd),
            **dict(
                zip(
                    ("p001_pct", "p05_pct", "median_pct", "p95_pct", "p999_pct"),
                    100 * q,
                    strict=True,
                )
            ),
            k1_mass_error=mass,
            cdf_max_error=cdf,
            finite_E_V=True,
            finite_E_V2=True,
        )


def table():
    ex = [
        (asset, ASSET[asset] + "/" + path.split("/")[1]) for asset, path in density.EXAMPLES.items()
    ]
    with patch.multiple(
        TAB,
        HERE=HERE,
        SOURCE=HERE / "histories",
        OUTPUT=HERE / "tables/filter_estimates.tex",
        EXAMPLES=ex,
        RECORD=HERE / "table_record.json",
    ):
        TAB.run_local()
        cells = density.printed_cells()
        for asset, path in ex:
            for name, key, params in TAB.SPECIFICATIONS:
                fit = core.read(TAB.SOURCE / path / key / "history.json")
                for sym, field in params:
                    val = cells[asset, name, sym]
                    decimals = len(val.partition(".")[2])
                    core.require(
                        f"{fit['parameters'][field]:.{decimals}f}" == val, (name, asset, field)
                    )
        return len(cells)


def law_row(label, asset, r, check):
    model = r["model"]
    params = {k: v for k, v in r["parameters"].items() if k in density.FIELDS}
    p = dict(
        asset=asset,
        market=label,
        model=model,
        date=r["date"],
        specification=NAMES[model],
        sample_start=r["start"],
        sample_end=r["end"],
        score_start=r.get("score_start", r["start"]),
        **params,
    )
    if model == "Gaussian":
        law = Folded(p)
        metrics = law.check(p)
    else:
        law = density.stationary(p)
        if check:
            metrics = density.verify(p, law)
        else:
            metrics = dict(
                zip(
                    ("p001_pct", "p05_pct", "median_pct", "p95_pct", "p999_pct"),
                    100 * law.quantiles(),
                    strict=True,
                )
            )
    return law, metrics


def densities():
    rows = []
    example_rows = []
    laws = {}
    old_summary = pd.read_csv(density.SUMMARY).set_index(["asset", "model"])
    for label, case in h.old.roster().items():
        for model in h.MODELS:
            asset = EXAMPLES.get(label, case["asset"])
            r = core.read(h.dest(case, model))
            law, metrics = law_row(label, asset, r, True)
            _, control = law_row(label, asset, core.read(h.old.output(case, model)), False)
            if label in EXAMPLES:
                example_rows.append(metrics)
                laws[asset, model] = law
                if model != "Gaussian":
                    np.testing.assert_allclose(
                        control["median_pct"],
                        old_summary.loc[(asset, model), "median_pct"],
                        atol=1e-8,
                        rtol=0,
                    )
            for col in ("p001_pct", "p05_pct", "median_pct", "p95_pct", "p999_pct"):
                metrics["old_" + col] = control[col]
            metrics["delta_median_pp"] = metrics["median_pct"] - control["median_pct"]
            rows.append(metrics)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "stationary_summary.csv", index=False, lineterminator="\n")
    fig = HERE / "figures"
    fig.mkdir(exist_ok=True)
    strict = [r for r in example_rows if r["model"] != "Gaussian"]
    core.require(len(strict) == 24 and len(example_rows) == 28, "Examples")
    with patch.object(density, "FIGURE", fig / "stationary_log_vol_densities"):
        density.plot(strict, laws)
    models = dict(density.MODELS, Gaussian=("Gaussian (absolute)", []))
    styles = dict(density.STYLES, Gaussian=("#AC860C", (0, (6, 2)), 1.1))
    for row in example_rows:
        if row["model"] == "Gaussian":
            row["specification"] = r"Gaussian $|Y|$"
    with patch.multiple(density, FIGURE=fig / "stationary_all_seven", MODELS=models, STYLES=styles):
        density.plot(example_rows, laws)
    return df, dict(
        laws=len(df),
        max_mass_error=df.k1_mass_error.max(),
        max_native_error=df.k2_peak_relative.max(),
        max_cdf_error=df.cdf_max_error.max(),
    )


class Locals(Enum):
    BUILD = "build"
    VERIFY = "verify"


def run_local(local=Locals.BUILD):
    h.run_local(h.Locals.VERIFY)
    sources = hf.digests(
        [Path(__file__), Path(density.__file__), Path(TAB.__file__), density.SUMMARY, h.RECORD]
    )
    if local == Locals.VERIFY:
        record = core.read(RECORD)
        core.require(sources == record["inputs"], "Sources changed")
        for k, v in record["outputs"].items():
            core.require(core.digest(HERE / k) == v, k)
        print(record["checks"])
        return
    df, checks = historical()
    print("Historical comparison", checks, flush=True)
    checks["matched_table_cells"] = table()
    stats, diag = densities()
    checks.update(diag)
    files = [
        HERE / "historical.csv",
        HERE / "tables/filter_estimates.tex",
        HERE / "table_record.json",
        HERE / "stationary_summary.csv",
        *(HERE / "figures").glob("stationary*.*"),
    ]
    design = h.design
    design.write_json(
        RECORD,
        dict(
            checks=checks,
            inputs=sources,
            outputs={p.relative_to(HERE).as_posix(): core.digest(p) for p in files},
        ),
    )
    print(checks, flush=True)
    print(
        stats[stats.market.isin(EXAMPLES) & (stats.model == "Heston")][
            ["market", "old_median_pct", "median_pct"]
        ]
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    run_local(Locals.VERIFY if cli.parse_args().verify else Locals.BUILD)
