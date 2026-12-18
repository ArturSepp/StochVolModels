"""Compare the panel's fixed Chebyshev fits with SVM conditional Monte Carlo prices."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum, auto
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd

import stochvolmodels as svm
from stochvolmodels.pricers.one_factor_sv import OneFactorSVPricer, SVMethod

from .design import HERE, core, invert, score


@dataclass(frozen=True)
class Simulation:
    paths: int = 65536
    steps_per_year: int = 360
    refinement: int = 3
    seed: int = 20261218


def load_fits(inputs: Path) -> dict:
    """Only the 38 by 7 main fits are eligible, excluding the relaxed Heston reference."""
    data = core.read(inputs / "fits.json")
    core.require(data["delta_min"] == .05, "Expected the five-delta panel")
    core.require(core.digest(inputs / "quotes.csv") == data["fingerprint"]["quotes.csv"],
                 "quotes.csv differs from the calibration input")
    fits = data["fits"]
    markets = {r["market"] for r in fits.values()}
    expected = {f"{m}/{n}" for m in markets for n in core.MODELS}
    core.require(len(markets) == 38 and set(fits) == expected, "Incomplete calibration panel")
    for key, r in fits.items():
        core.require(r["status"] == "validated" and key == r["market"]+"/"+r["model"]
                     and (r["model"] != "Heston" or r["impose_feller"]), key)
    return fits


def compare(inputs: Path, r: dict, sim: Simulation, reprice: bool) -> tuple[dict, pd.DataFrame]:
    """Keep both discounted prices in units of each contract's own forward."""
    market, model = r["market"], r["model"]
    key = market+"/"+model
    s = core.surface(inputs, market)
    q = s.selected.copy()
    core.require(len(q) == r["quotes"] == len(r["prices"]) == len(r["iv"]), key)
    p = core.parameters(model, r["physical"], r["x"])
    pricer = OneFactorSVPricer()
    cheb = np.asarray(r["prices"])
    cheb_seconds = replay_gap = None
    if reprice:
        # The panel stores the second verification grid at order 56, not the search grid.
        cfg = core.settings(56, *r["grids"][-1])
        start = perf_counter()
        values = pricer.price_chain(s.chain, p, method=SVMethod.CHEBYSHEV, settings=cfg)
        cheb_seconds = perf_counter()-start
        cheb = np.concatenate(values)
        replay_gap = float(np.max(np.abs(cheb-r["prices"])))
        core.require(replay_gap <= 1e-10, f"{key} Chebyshev replay gap {replay_gap}")
    else:
        ends = np.cumsum([len(indices) for indices in s.indices])
        values = np.split(cheb, ends[:-1])
    cheb_iv = invert(s.chain, values, shape=True)
    core.require(np.max(np.abs(cheb_iv-r["iv"])) <= 1e-8, f"{key} Chebyshev IV replay")

    diag = {}
    start = perf_counter()
    values, errors = pricer.model_mc_price_chain(
        s.chain, p, nb_path=sim.paths, nb_steps_per_year=sim.steps_per_year,
        seed=sim.seed, refinement=sim.refinement, antithetic=True,
        estimator="conditional", capped=True, diagnostics=diag,
    )
    mc_seconds = perf_counter()-start
    mc, se = np.concatenate(values), np.concatenate(errors)
    core.require(mc.shape == se.shape == cheb.shape and np.all(np.isfinite(mc))
                 and np.all(np.isfinite(se) & (se >= 0)), f"{key} invalid estimates")
    core.require(diag["groups"]*diag["group_size"] == sim.paths and diag["group_size"] == 2,
                 f"{key} missing antithetic paths")
    # No clipping or substitution. Never compute a fit score on a truncated chain.
    core.require(not diag["noninvertible"], f"{key} outside Black bounds {diag['noninvertible']}")
    mc_iv = invert(s.chain, values, shape=False)
    error = mc-cheb
    q = q.assign(
        model=model, date=r["date"], asset=r["asset"], cheb_price=cheb, mc_price=mc,
        mc_se=se, error=error, error_bp=1e4*error, se_bp=1e4*se,
        outside_3se=np.abs(error) > 3*se, cheb_iv=cheb_iv, mc_iv=mc_iv,
        iv_error_pp=100*(mc_iv-cheb_iv),
    )
    w = q.weight.to_numpy()
    row = dict(
        market=market, date=r["date"], asset=r["asset"], model=model, quotes=len(q),
        scheme=diag["scheme"], groups=diag["groups"], steps=sum(diag["interval_steps"]),
        cheb_seconds=cheb_seconds, mc_seconds=mc_seconds, replay_gap=replay_gap,
        bias_bp=w @ q.error_bp, price_rmse_bp=np.sqrt(w @ q.error_bp**2),
        rms_se_bp=np.sqrt(w @ q.se_bp**2), outside_3se=int(q.outside_3se.sum()),
        iv_rmse_pp=np.sqrt(w @ q.iv_error_pp**2), max_abs_iv_pp=q.iv_error_pp.abs().max(),
        cheb_fit_pp=score(s, cheb_iv)["rmse_pp"], mc_fit_pp=score(s, mc_iv)["rmse_pp"],
    )
    core.require(abs(row["cheb_fit_pp"]-r["rmse_pp"]) < 1e-6, f"{key} fit score mismatch")
    return row, q


def summarise(cases: pd.DataFrame) -> pd.DataFrame:
    """Pool squared differences equally across surfaces. Average market fits as in the paper."""
    def rms(x):
        return np.sqrt(np.mean(x**2))

    return cases.groupby("model", sort=False).agg(
        surfaces=("market", "size"), quotes=("quotes", "sum"), bias_bp=("bias_bp", "mean"),
        price_rmse_bp=("price_rmse_bp", rms), rms_se_bp=("rms_se_bp", rms),
        outside_3se=("outside_3se", "sum"), iv_rmse_pp=("iv_rmse_pp", rms),
        max_abs_iv_pp=("max_abs_iv_pp", "max"), cheb_fit_pp=("cheb_fit_pp", "mean"),
        mc_fit_pp=("mc_fit_pp", "mean"),
    ).reset_index()


class Locals(Enum):
    COMPARE = auto()


def run_local(local: Locals = Locals.COMPARE, *, inputs: Path = HERE,
              output: Path = HERE / "mc_comparison", workers: int = 4,
              sim: Simulation = Simulation(), reprice: bool = True,
              markets: list[str] | None = None, models: list[str] | None = None) -> Path:
    """Write one independent run with the input fingerprints, settings and paired results."""
    if local != Locals.COMPARE:
        raise ValueError(local)
    start = perf_counter()
    fits = load_fits(inputs)
    core.surface.cache_clear()
    names = sorted({r["market"] for r in fits.values()})
    keys = [m+"/"+n for m in (markets or names) for n in (models or core.MODELS)]
    core.require(len(keys) == len(set(keys)) and set(keys) <= set(fits), "Unknown or repeated case")
    core.require(workers > 0 and sim.paths >= 4 and sim.paths % 2 == 0,
                 "Invalid workers or path count")
    out = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    core.save(out / "run.json", dict(
        inputs={f: core.digest(inputs / f) for f in ("fits.json", "quotes.csv")},
        python=platform.python_version(), svm=svm.__version__, numpy=np.__version__,
        simulation=asdict(sim), antithetic=True, estimator="conditional", capped=True,
        reprice=reprice, workers=workers, keys=keys,
    ))
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(compare, inputs, fits[k], sim, reprice): k for k in keys}
        for task in as_completed(pending):
            k = pending[task]
            try:
                results[k] = task.result()
            except Exception as exc:
                for other in pending:
                    other.cancel()
                raise RuntimeError(f"Failed on {k}") from exc
            if len(results) % 10 == 0 or len(results) == len(keys):
                print(f"{len(results)}/{len(keys)} in {perf_counter()-start:.1f} s", flush=True)
    cases = pd.DataFrame([results[k][0] for k in keys])
    quotes = pd.concat([results[k][1] for k in keys], ignore_index=True)
    summary = summarise(cases)
    quotes.to_csv(out / "quotes.csv", index=False)
    cases.to_csv(out / "surfaces.csv", index=False)
    summary.to_csv(out / "models.csv", index=False)
    core.save(out / "complete.json", dict(cases=len(cases), quotes=len(quotes),
                                         seconds=perf_counter()-start))
    print(summary.to_string(index=False))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=HERE)
    cli.add_argument("--output", type=Path, default=HERE / "mc_comparison")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--paths", type=int, default=Simulation.paths)
    cli.add_argument("--steps-per-year", type=int, default=Simulation.steps_per_year)
    cli.add_argument("--refinement", type=int, default=Simulation.refinement)
    cli.add_argument("--seed", type=int, default=Simulation.seed)
    cli.add_argument("--markets", nargs="+")
    cli.add_argument("--models", nargs="+", choices=core.MODELS)
    cli.add_argument("--archived-cheb", action="store_true", help="Skip fresh Chebyshev replay")
    args = cli.parse_args()
    run_local(inputs=args.inputs, output=args.output, workers=args.workers,
              sim=Simulation(args.paths, args.steps_per_year, args.refinement, args.seed),
              markets=args.markets, models=args.models, reprice=not args.archived_cheb)
