"""Matched SVM issue quotes under alternative wing and post-180-day extrapolation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import vanilla_option_pricers as vop

from stochvolmodels.data.option_chain import OptionChain
from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.barrier_reverse_convertible import (
    BrcRequest,
    BrcConfig,
    quote_brc_coupon,
    value_brc_batch,
)
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
from stochvolmodels.products.barrier_reverse_convertible import (
    BrcState,
    BrcTerms,
    Monitoring,
    TouchState,
)

from svm_brc_fits import T, calibration_key, database, fit_one, surfaces
from svm_brc_inputs import NAMES, STRIKES, TIERS, forward_curve, load_market
from svm_brc_ledger import issue_coupon
from svm_brc_risk import cached_risk


def vanilla_chain(ttm, ratios):
    ratios = np.asarray(ratios)
    return OptionChain(
        ttms=np.array([ttm]),
        forwards=np.ones(1),
        discfactors=np.ones(1),
        ids=np.array([str(ttm)]),
        strikes_ttms=[ratios],
        optiontypes_ttms=[np.where(ratios < 1, "P", "C")],
    )


def weekly_mesh(ttm, days=7):
    return np.unique(
        np.r_[0.0, T if T < ttm else ttm, np.arange(0, ttm, days / 365), ttm]
    )


def fit_steeper_wing(base, spot, forward, iv, grid_size):
    """Five unknowns. At 60% spot the additional node equals 115% of the 80% local vol."""
    k = spot / forward * np.asarray(STRIKES) / 100
    chain = vanilla_chain(T, k)
    targets = vop.compute_bsm_vanilla_slice_prices(
        T, 1.0, k, iv, chain.optiontypes_ttms[0]
    )
    vega = vop.compute_bsm_slice_vegas(T, 1.0, k, iv)
    axis = Grid1D(np.log(np.r_[0.60 * spot / forward, k]))

    def law(v):
        return LocalVolSurface(np.array([T]), axis, np.array([np.r_[1.15 * v[0], v]]))

    coarse = LocalVolPdePricer(grid=Grid1D.uniform(-2.0, 2.0, grid_size))
    mesh = weekly_mesh(T)

    def residual(v):
        return (coarse.price_chain(chain, law(v), time_grid=mesh)[0] - targets) / vega

    fit = least_squares(
        residual, base.values[0], bounds=(0.01, 2.0), gtol=1e-11, ftol=1e-11, xtol=1e-11
    )
    result = law(fit.x)
    fine = LocalVolPdePricer(grid=Grid1D.uniform(-2.0, 2.0, 2 * grid_size - 1))
    err = 1e4 * (
        fine.price_chain_detailed(
            chain, result, time_grid=weekly_mesh(T, 1.75)
        ).implied_vols[0]
        - iv
    )
    base_err = 1e4 * (
        coarse.price_chain_detailed(chain, result, time_grid=mesh).implied_vols[0] - iv
    )
    ok = (
        fit.success
        and not np.any(fit.active_mask)
        and np.linalg.cond(fit.jac) <= 1e8
        and np.max(np.abs(base_err)) <= 1
        and np.max(np.abs(err)) <= 5
    )
    return result, float(np.max(np.abs(err))), bool(ok)


def diagnostics(day, market, risk, db, fit_key, cfg):
    row = market.panel.loc[day]
    native = market.raw.loc[day]
    daystr = day.date().isoformat()
    saved = db.execute(
        "SELECT data FROM fits WHERE key=? AND day=?", (fit_key, daystr)
    ).fetchone()
    fitted = (
        json.loads(saved[0])
        if saved
        else {
            n: fit_one(
                row[n],
                row[f"{n}_180_F"],
                np.array([row[f"{n}_180_{k}"] / 100 for k in STRIKES]),
            )
            for n in NAMES
        }
    )
    if any(fitted[n]["status"] != "ok" for n in NAMES):
        return [dict(day=daystr, status="base_fit_unavailable")], []
    base = surfaces(fitted)
    wings = []
    checks = []
    wing_valid = True
    for n, law in zip(NAMES, base):
        w, err, ok = fit_steeper_wing(
            law,
            row[n],
            row[f"{n}_180_F"],
            np.array([row[f"{n}_180_{k}"] / 100 for k in STRIKES]),
            fitted[n]["grid"],
        )
        wings.append(w)
        checks.append(
            dict(
                day=daystr,
                scenario="steeper_wing",
                name=n,
                measure="max_refined_fit_error_iv_bp",
                value=err,
                status="ok" if ok else "refit_failed",
            )
        )
        wing_valid &= ok
    tails = [
        LocalVolSurface(
            np.array([T, 1.1]), law.grid, np.vstack([law.values, 1.10 * law.values])
        )
        for law in base
    ]
    scenarios = {"base": base, "post_180d_plus_10pct": tails}
    if wing_valid:
        scenarios["steeper_wing"] = wings
    pay = market.rolls[day.to_period("M") + 12]
    time = (pay - day).days / 365
    df = np.exp(-row.rate * time)
    times, fwds = forward_curve(row, (pay - day).days)
    corr, fx, q = risk[max(d for d in risk if d <= day)]
    quotes = []
    primary = {}
    for scenario, laws in scenarios.items():
        model = CorrelatedLocalVolModel(
            asof=daystr,
            asset_ids=NAMES,
            currencies=("USD", "EUR", "JPY"),
            settlement_currency="USD",
            surfaces=tuple(laws),
            curve_times=times,
            forward_levels=fwds,
            correlation=corr,
            fx_vols=fx,
            equity_fx_correlations=q,
        )
        requests = []
        for label, (barrier, continuous) in TIERS.items():
            terms = BrcTerms(
                asset_ids=NAMES,
                fixings=model.spots,
                barriers=model.spots * barrier,
                fixing_time=time,
                payment_time=time,
                face=1.0,
                currency="USD",
                monitoring=Monitoring.SYNCHRONIZED
                if continuous
                else Monitoring.MATURITY,
            )
            requests.append(
                BrcRequest(
                    terms=terms,
                    state=BrcState(asof=daystr, touch=TouchState.CLEAR),
                    coupon=0.0,
                    discount_factor=df,
                    discount_currency="USD",
                )
            )
        batch = value_brc_batch(requests, model, config=cfg)
        for label, req, b in zip(TIERS, requests, batch):
            c = issue_coupon(b.redemption_pv, df)
            if scenario == "base":
                primary[label] = b
                if label in ("medium_70", "maturity_70"):
                    single = quote_brc_coupon(
                        req.terms,
                        model,
                        discount_factor=df,
                        discount_currency="USD",
                        config=cfg,
                    )
                    if (
                        single.valuation.status != b.status
                        or abs(single.coupon - c) > 1e-10
                    ):
                        raise ArithmeticError(
                            f"Standalone and batch issue coupon disagree on {daystr} {label}"
                        )
            base_pv = primary[label]
            delta = (base_pv.pv_groups.group_values - b.pv_groups.group_values) / df
            quotes.append(
                dict(
                    day=daystr,
                    scenario=scenario,
                    label=label,
                    status=b.status,
                    coupon=c,
                    coupon_change_bp=1e4
                    * (c - issue_coupon(base_pv.redemption_pv, df)),
                    paired_se_bp=1e4 * delta.std(ddof=1) / np.sqrt(len(delta)),
                    coupon_se=b.standard_error / df,
                    bridge_upper_width_bp=b.width_upper_bp,
                )
            )
        for n, law in zip(NAMES, laws):
            pricer = LocalVolPdePricer(
                grid=Grid1D.uniform(-2.0, 2.0, 2 * fitted[n]["grid"] - 1)
            )
            for tenor, ks in [(180, [60, 70]), (360, [80, 90, 100, 110, 120])]:
                k = row[n] * np.asarray(ks) / (100 * row[f"{n}_{tenor}_F"])
                chain = vanilla_chain(tenor / 365, k)
                implied = pricer.price_chain_detailed(
                    chain, law, time_grid=weekly_mesh(tenor / 365, 1.75)
                ).implied_vols[0]
                for strike, iv in zip(ks, implied):
                    observed = native[f"{n}_{tenor}_{strike}"] / 100
                    err = 1e4 * (iv - observed)
                    checks.append(
                        dict(
                            day=daystr,
                            scenario=scenario,
                            name=n,
                            measure="held_out_iv_error_bp",
                            tenor_days=tenor,
                            strike_pct=strike,
                            value=err,
                            status="ok" if np.isfinite(err) else "unavailable",
                        )
                    )
    return quotes, checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--work", default=Path(".svm_work"), type=Path)
    p.add_argument("--output", default=Path("svm_results"), type=Path)
    p.add_argument("--months", nargs="+", default=["2010-10", "2020-03", "2026-10"])
    p.add_argument("--paths", type=int, default=4096)
    p.add_argument("--seed", type=int, default=481)
    args = p.parse_args()
    market = load_market(args.cache)
    risk = cached_risk(market, args.work)
    fit_key = calibration_key(market, 5)
    cfg = BrcConfig(
        mc=LSVMonteCarloConfig(paths=args.paths, seed=args.seed, steps_per_year=252),
        groups_per_block=min(args.paths // 2, 4096),
        keep_groups=True,
    )
    quotes, checks = [], []
    with database(args.work) as db:
        for period in args.months:
            a, b = diagnostics(
                market.rolls[pd.Period(period, "M")], market, risk, db, fit_key, cfg
            )
            quotes.extend(a)
            checks.extend(b)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(quotes).to_csv(args.output / "extrapolation_coupons.csv", index=False)
    pd.DataFrame(checks).to_csv(args.output / "held_out_smiles.csv", index=False)
    if (args.output / "run_manifest.json").exists():
        from svm_brc_summary import build_summary

        build_summary(args.output)
    print(f"Checked {len(args.months)} issue dates", flush=True)


if __name__ == "__main__":
    main()
