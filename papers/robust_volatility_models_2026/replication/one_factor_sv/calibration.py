"""Public one-factor pricing and constrained calibration for each paper design."""

from dataclasses import asdict
from functools import lru_cache, partial
from time import perf_counter

import numpy as np
from numba.typed import List

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.fitters.diagnostics import diagnose_fit
from stochvolmodels.models.one_factor import stationary_moments
from stochvolmodels.pricers.model_pricer import CalibrationError
from stochvolmodels.pricers.one_factor_sv import (
    OneFactorSVPricer, SVFitSpec, SVLoss, SVMethod, SVMomentPolicy,
)

from .study import SOLVER, fields, parameters, require, settings, surface, width


PRICER = OneFactorSVPricer()
METHOD = SVMethod.CHEBYSHEV


def start_from_quotes(case, design):
    """Use nearest-forward IVs and historical loadings, projected into the study box."""
    atm = [m[np.argmin(abs(k-1))] for k, m in zip(
        case.chain.strikes_ttms, case.chain.get_mid_vols(), strict=True,
    )]
    h = design["physical"]
    model = design["model"]
    a, b = atm[0], np.median(atm)
    eta = np.hypot(h["beta"], h["epsilon"])
    rho = h["beta"]/eta if eta else 0.
    if model == "Heston":
        x = [a*a, b*b, rho, 2*b*eta]
    elif model in ("Quadratic", "Linear"):
        x = [a, b, h["beta"], h["epsilon"]]
    else:
        nu = {"ExpOU": eta, "Gaussian": b*eta, "GARCH": 2*eta, "ThreeHalves": 2*eta/b}
        x = [a, b, rho, nu[model]]
    lo, hi = np.array(design["bounds"])
    x = np.clip(x, lo, hi)
    if model == "Linear":
        cap = np.sqrt(2*h["kappa"]*.9999/3)
        x[3] = min(x[3], cap)
        x[2] = np.clip(x[2], -np.sqrt(max(0., cap**2-x[3]**2)), 0.)
    elif model == "GARCH":
        x[3] = min(x[3], np.sqrt(2*h["kappa"]*.9999))
    elif model == "Quadratic":
        x[2] = min(x[2], h["kappa2"])
    return x.tolist()


def score(case, prices, ivols, weights):
    """Use the same market weights and quote IDs as the objective."""
    report = diagnose_fit(
        case.chain, model_prices=prices, model_ivols=ivols, price_unit="contract forward",
        spread_floor=[np.full_like(row, np.nan) for row in prices],
        weights=weights, weight_label="vega", quote_ids=case.ids,
    )
    s = report.table("summary").iloc[0]
    require(s.n_iv == s.n_iv_coverage == len(case.selected), "Incomplete quotes")
    return dict(rmse_pp=100*s.iv_weighted_rmse, relative_pct=100*s.iv_weighted_relative_rmse,
                coverage_pct=100*s.iv_weighted_inside_bid_ask_fraction,
                inside=int(s.n_iv_inside_bid_ask))


def _limits(d, x, p):
    limits = {}
    for name, value, lo, hi in zip(fields(d["model"]), x, *d["bounds"], strict=True):
        if abs(value-lo) <= 1e-7*max(1, abs(lo)):
            limits[name] = "lower"
        if abs(value-hi) <= 1e-7*max(1, abs(hi)):
            limits[name] = "upper"
    if d["model"] == "Linear":
        usage = 1.5*(p.volvol**2+p.beta**2)/p.kappa1
        if usage >= .9999-1e-7:
            limits["moment"] = "upper"
    if d["model"] == "GARCH" and p.volvol**2/(2*p.kappa) >= .9999-1e-7:
        limits.update(moment="upper", volvol="upper")
    return limits


def _record(d, x, p, prices, ivols, settings_used, **facts):
    return dict(**d, x=x, parameters={k: v for k, v in asdict(p).items() if v is not None},
                moments=stationary_moments(p), prices=np.concatenate(prices),
                iv=np.concatenate(ivols), active=_limits(d, x, p),
                search_grid=asdict(settings_used.grid), **facts)


def replay(case, d, archived):
    """Value the three recorded resolutions without invoking an optimiser."""
    x = archived["x"]
    model = d["model"]
    p = parameters(model, d["physical"], x)
    domain = d["width"] or width(p, model, d["degree"])
    search = settings(d["order"], d["degree"], domain)
    validation = [settings(o, *g) for o, g in zip((48, 56), d["grids"], strict=True)]
    levels = []
    for cfg in [search, *validation]:
        prices, ivols = PRICER.compute_chain_prices_with_vols(
            case.chain, p, method=METHOD, settings=cfg,
        )
        levels.append(np.concatenate(ivols))
    gaps = [float(100*np.max(abs(v-levels[-1]))) for v in levels[:-1]]
    require(max(gaps) < .005, f"{model} replay refinement {gaps}")
    gap = 100*np.max(abs(levels[-1]-archived["iv"]))
    require(gap <= 1e-5, f"{model} archived IV discrepancy {gap}")
    return _record(d, x, p, prices, ivols, search, grid_gaps_pp=gaps, archive_gap_pp=gap,
                   **score(case, prices, ivols, case.weights))


def _solve(case, d, start, loss, fixed):
    model = d["model"]
    p0 = parameters(model, d["physical"], start)
    bounds = {k: tuple(box) for k, box in zip(fields(model), zip(*d["bounds"]), strict=True)
              if k not in fixed}
    policy = None if d["width"] else partial(width, model=model, degree=d["degree"])
    spec = SVFitSpec(
        bounds=bounds, loss=loss, min_abs_delta=.05, is_vega_weighted=True,
        moment_policy=SVMomentPolicy.FINITE_VARIANCE_SECOND_MOMENT, moment_margin=1e-4,
        search_width=policy, validation_settings=tuple(
            settings(o, *g) for o, g in zip((48, 56), d["grids"], strict=True)
        ), **SOLVER,
    )
    fit = PRICER.fit_chain(case.pool, p0, spec=spec, method=METHOD,
                           settings=settings(d["order"], d["degree"], d["width"]))
    for ix, actual, w, realized in zip(case.indices, fit.selected_indices, case.weights,
                                       fit.weights, strict=True):
        np.testing.assert_array_equal(ix, actual)
        np.testing.assert_allclose(w, realized, atol=1e-13, rtol=0)
    x = [fixed[k] if k in fixed else fit.coordinates[k] for k in fields(model)]
    stats = score(case, fit.prices, fit.ivols, fit.weights)
    objective = stats["rmse_pp" if loss is SVLoss.ABSOLUTE_IV else "relative_pct"]
    np.testing.assert_allclose(np.sqrt(fit.objective), objective, atol=1e-10, rtol=0)
    gaps = [fit.numerical_checks[f"grid_{i}_gap_pp"] for i in range(2)]
    require(max(gaps) < .005, f"{model} refinement {gaps}")
    return _record(
        d, x, fit.params, fit.prices, fit.ivols, fit.search_settings, **stats,
        start=start, fixed=fixed, loss=loss.value, grid_gaps_pp=gaps,
        solver=SOLVER, search_objective=fit.search_objective, objective=fit.objective,
        nfev=fit.nfev, invalid_trials=fit.invalid_trials, invalid_reasons=fit.invalid_reasons,
        status=fit.status, message=fit.message, timings=fit.timings,
        solver_active=fit.active_bounds, numerical_checks=fit.numerical_checks,
    )


@lru_cache(maxsize=1)
def _warmup():
    """Compile the selected-chain Black kernels once per worker, outside least squares."""
    chain = OptionChain(
        ttms=np.array([1.]), forwards=np.ones(1), discfactors=np.ones(1),
        strikes_ttms=List([np.ones(1)]), optiontypes_ttms=List([np.array(["C"])]),
        mid_ivs=List([np.array([.2])]), ids=np.array(["1y"]),
    )
    chain.get_chain_deltas()
    chain.get_chain_vegas(is_unit_ttm_vega=False)
    chain.compute_model_ivols_from_chain_data(List([np.array([.08])]))


def evaluate(folder, job):
    """Run one fit or replay. A refinement retry always uses the same starting vector."""
    begin = perf_counter()
    case = surface(folder, job["design"]["market"])
    d = job["design"]
    if "archive" in job:
        return replay(case, d, job["archive"])
    loaded = perf_counter()
    _warmup()
    warmed = perf_counter()
    start = job.get("start") or start_from_quotes(case, d)
    loss = SVLoss(job.get("loss", "absolute_iv"))
    fixed = job.get("fixed", {})
    attempts = []
    for attempt in range(2):
        before = perf_counter()
        try:
            record = _solve(case, d, start, loss, fixed)
        except CalibrationError as exc:
            if attempt:
                raise
            attempts.append(dict(degree=d["degree"], width=d["width"], order=d["order"],
                                 grids=d["grids"], reason=str(exc), seconds=perf_counter()-before))
            first, last = d["grids"]
            d = dict(d, degree=first[0], width=first[1], order=52,
                     grids=[last, [last[0]+24, last[1]*1.05]])
        else:
            record["timings"].update(inputs=loaded-begin, warmup=warmed-loaded)
            return dict(record, retries=attempts)
