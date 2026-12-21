"""Annual fixed-family MATF regression for the 2% issuance-margin simulations.

Use the external Rosaa research interpreter with the Rosaa src directory on
PYTHONPATH. Positional arguments: paper root, Rosaa checkout, output folder.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import qis
from factorlasso import LassoModelType
from qis.fx.fx_rates_data import FxRatesData
from ramen.quant_model_mvp.cma.config.covar_estimator_spec import get_covar_estimator
from ramen.quant_model_mvp.cma.config.model_specs import PRODUCTION_CMA_MODEL
from ramen.quant_model_mvp.cma.config.returns_spec import get_cma_returns_spec
from ramen.quant_model_mvp.matf.definitions.beta_signs import (
    compute_beta_loading_signs_for_matf,
)

FACTORS = PRODUCTION_CMA_MODEL.factor_model.factor_names()
SPEC = dataclasses.replace(PRODUCTION_CMA_MODEL.covar_spec, rebalancing_freq="YE")
FAMILIES = {
    "BRC": ["low_60", "medium_70", "high_80", "maturity_70"],
    "Accumulator": ["accumulator_low", "accumulator_medium", "accumulator_high"],
    "Decumulator": ["decumulator_low", "decumulator_medium", "decumulator_high"],
}
CASES = ("estimated_6m", "baseline", "substitution_90d")
KEYS = ["scenario", "basis", "composition", "family", "series"]
MIN_MONTHS = 60
WINDOW = 120


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_inputs(paper, rosaa):
    archive = paper / "replication/validation_candidates/20261203/embedded_fee_2pct"
    manifest = json.loads((archive / "manifest.json").read_text())
    assert manifest["embedded_issue_margin"] == 0.02
    hashes = {}
    histories = {}
    for case in CASES:
        path = archive / case / "daily.parquet"
        hashes[path.relative_to(paper).as_posix()] = digest(path)
        assert (
            hashes[path.relative_to(paper).as_posix()]
            == manifest["output_sha256"][case + "/daily.parquet"]
        )
        histories[case] = pd.read_parquet(path)
    files = [
        "resources/futures_risk_factors_custom.csv",
        "resources/fx_hedging_data_domestic_rates.csv",
    ]
    for rel in files + [
        "src/ramen/quant_model_mvp/" + v
        for v in [
            "cma/config/model_specs.py",
            "cma/config/covar_estimator_spec.py",
            "cma/config/returns_spec.py",
            "matf/definitions/models.py",
            "matf/definitions/beta_signs.py",
        ]
    ]:
        hashes["Rosaa/" + rel] = digest(rosaa / rel)
    prices = pd.read_csv(
        rosaa / files[0], index_col=0, parse_dates=True, float_precision="round_trip"
    )
    rates = pd.read_csv(
        rosaa / files[1], index_col=0, parse_dates=True, usecols=["date", "USD"]
    )
    assert len(FACTORS) == 11 and list(prices) == FACTORS
    assert SPEC.span_freq_dict["ME"] == 120 and SPEC.reg_lambda == 1e-5
    spdates = pd.DatetimeIndex(sorted(histories[CASES[0]].date.unique()))
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    assert rates.index.is_unique and rates.index.is_monotonic_increasing
    # Omit the partial November 2026 stub. Price both legs on the same close.
    daily = spdates.intersection(prices.index)
    daily = daily[daily < "2026-11-01"]
    dates = pd.DatetimeIndex(
        pd.Series(daily, index=daily).resample("ME").last(), name="date"
    )
    assert len(dates) == 193 and dates.is_unique and not dates.hasnans
    assert prices.loc[dates].gt(0).all().all()
    returns_spec = get_cma_returns_spec()
    fx = FxRatesData(
        fx_spots=pd.DataFrame(1.0, index=rates.index, columns=["USD"]),
        domestic_rates=rates,
    )
    cash = fx.get_period_cash_returns(
        dates, "USD", quote_lag=returns_spec.cash_rate_lag, is_log_returns=True
    )
    dt = dates.to_series().diff().dt.days
    rate = rates.USD.reindex(dates, method="ffill").shift(1)
    np.testing.assert_allclose(
        cash.iloc[1:], np.log1p(rate * dt / 365).iloc[1:], atol=1e-14
    )
    x = qis.to_factor_returns(
        prices.loc[dates], freq=None, drop_first=False, is_first_zero=False
    )
    np.testing.assert_allclose(
        x.iloc[1:], np.log(prices.loc[dates]).diff().iloc[1:], atol=1e-14
    )
    inputs = x.assign(usd_log_cash=cash, opening_usd_rate=rate, days=dt)
    return histories, prices, inputs, hashes


def weights(n):
    w = (1 - 2 / (1 + SPEC.span_freq_dict["ME"])) ** np.arange(n - 1, -1, -1)
    return w / w.sum()


def fit(y, prices, x, mode):
    flag = pd.Series(False, index=y.columns)
    signs = compute_beta_loading_signs_for_matf(
        flag, flag, PRODUCTION_CMA_MODEL.factor_model
    )
    family_ids = pd.Series(1, index=y.columns)
    spec = (
        dataclasses.replace(SPEC, apply_ols_prior=False) if mode == "no_prior" else SPEC
    )
    estimator = get_covar_estimator(spec, factors_beta_loading_signs=signs)
    args = {}
    if mode == "row_group":
        estimator = dataclasses.replace(
            estimator,
            lasso_model=dataclasses.replace(
                estimator.lasso_model,
                model_type=LassoModelType.GROUP_LASSO,
                group_data=family_ids,
            ),
        )
    else:
        args = dict(
            precomputed_clusters={"ME": family_ids},
            precomputed_asof=y.index[0],
            precomputed_linkages={"ME": None},
            precomputed_cutoffs={"ME": None},
        )
    # The opening row supplies the price anchor; its response is NaN.
    result = estimator.fit_current(
        risk_factor_prices=prices.loc[y.index[0] : y.index[-1]],
        asset_returns_dict={"ME": y},
        cutoff=y.index[-1],
        **args,
    )
    model = estimator.lasso_model
    model.fit(x=x, y=y, external_clusters=family_ids if args else None)
    assert model.clusters.nunique() == 1 and model.linkage_ is None
    beta = result.loadings.loc[y.columns, FACTORS].copy()
    np.testing.assert_allclose(model.estimated_betas, beta, rtol=0, atol=1e-8)
    assert beta["Private Equity"].abs().max() < 1e-6
    beta["Private Equity"] = 0.0
    alpha = model.alpha_const_.reindex(y.columns)
    np.testing.assert_allclose(
        model.predict(x.iloc[1:]), x.iloc[1:] @ beta.T + alpha, atol=1e-8
    )
    return alpha, beta, model


def wls(y, x, subset):
    design = np.column_stack([np.ones(len(y)), x[subset]])
    scale = np.sqrt(weights(len(y)))[:, None]
    coef, _, rank, _ = np.linalg.lstsq(design * scale, y.to_numpy() * scale, rcond=None)
    assert rank == len(subset) + 1
    beta = pd.DataFrame(coef[1:].T, index=y.columns, columns=subset).reindex(
        columns=FACTORS, fill_value=0.0
    )
    return pd.Series(coef[0], index=y.columns), beta, None


def estimates(y, x, prices, control):
    yield "family_block", fit(y, prices, x, "family_block")
    if control:
        yield "row_group", fit(y, prices, x, "row_group")
        yield "no_prior", fit(y, prices, x, "no_prior")
        for method, cols in [
            ("equity_only", ["Equity"]),
            ("wls_10", [f for f in FACTORS if f != "Private Equity"]),
            ("wls_11", FACTORS),
        ]:
            yield method, wls(y.iloc[1:], x.iloc[1:], cols)


def flags_at_month_end(book, dates):
    def panel(k):
        return book.pivot(index="date", columns="series", values=k).loc[dates]

    out = {}
    for key, field in [
        ("reconstruction", "nav_reconstructed"),
        ("quote_estimate", "nky_estimated"),
        ("estimated_issue", "funded_contracts_issued_on_estimate"),
    ]:
        f = panel(field).gt(0)
        out[key] = f | f.shift(fill_value=False)
    out["opening_cash_weight"] = (panel("cash") / panel("nav")).shift()
    return out


def score_oos(p):
    rows = []
    for keys, g in p.groupby(KEYS + ["method"], sort=False):
        for label, z in [
            ("all", g),
            ("full_120", g[g.months_fit.eq(WINDOW)]),
            ("2026", g[g.date.dt.year.eq(2026)]),
            ("no_reconstruction", g[~g.reconstruction]),
        ]:
            if len(z) < 2:
                continue
            r = z.excess_log_return - z.fitted
            baseline = z.excess_log_return - z.mean_only
            worst = r.abs().idxmax()
            rows.append(
                dict(
                    **dict(zip(KEYS + ["method"], keys)),
                    period=label,
                    first=z.date.iloc[0],
                    last=z.date.iloc[-1],
                    months=len(z),
                    oos_r2=1 - r.pow(2).sum() / baseline.pow(2).sum(),
                    annualized_rmse=np.sqrt(12 * r.pow(2).mean()),
                    annualized_bias=12 * r.mean(),
                    actual_vol=z.excess_log_return.std() * np.sqrt(12),
                    correlation=z.excess_log_return.corr(z.fitted),
                    worst_date=p.at[worst, "date"],
                    worst_residual=r.at[worst],
                    worst_actual=z.at[worst, "excess_log_return"],
                    worst_fitted=z.at[worst, "fitted"],
                    recovered_pairs=int(z.reconstruction.sum()),
                    estimated_quote_pairs=int(z.quote_estimate.sum()),
                    estimated_issue_pairs=int(z.estimated_issue.sum()),
                    mean_cash_weight=z.opening_cash_weight.mean(),
                )
            )
    return pd.DataFrame(rows)


def main(paper, rosaa, out, pilot):
    histories, prices, inputs, sources = load_inputs(paper, rosaa)
    dates = inputs.index
    print(dates[[0, -1]], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    rows, tests, restrictions = [], [], []
    annual = [i for i, d in enumerate(dates) if d.month == 12 and i >= MIN_MONTHS]
    solved = 0
    for case, hist in histories.items():
        for (basis, comp), book in hist.groupby(["basis", "composition"], sort=False):
            nav = book.pivot(index="date", columns="series", values="nav").loc[dates]
            excess = np.log(nav).diff().sub(inputs.usd_log_cash, axis=0)
            flags = flags_at_month_end(book, dates)
            for family, members in FAMILIES.items():
                if comp == "all_three" and family == "BRC":
                    continue
                assert excess.loc[dates[1:], members].notna().all().all()
                for i in annual:
                    day = dates[i]
                    first = max(0, i - WINDOW)
                    y = excess[members].iloc[first : i + 1].copy()
                    y.iloc[0] = np.nan
                    x = inputs.loc[y.index, FACTORS].copy()
                    x.iloc[0] = np.nan
                    evaluation = dates[i + 1 : i + 13]
                    assert (evaluation.year == day.year + 1).all()
                    w = weights(i - first)
                    train = y.iloc[1:]
                    mean = w @ train
                    equity = x.Equity.iloc[1:].to_numpy()
                    centered = equity - w @ equity
                    project = (w * centered) / (w @ (centered**2))
                    marginal = project @ train
                    controls = comp == "individual" and case == "estimated_6m"
                    for mode, (alpha, beta, model) in estimates(y, x, prices, controls):
                        solved += int(model is not None)
                        residual = train - (x.iloc[1:] @ beta.T + alpha)
                        implied = project @ (train - residual)
                        prior = None if model is None else model.effective_beta_prior_
                        train_score = 1 - (w @ residual.pow(2)) / (
                            w @ (train - mean).pow(2)
                        )
                        test = inputs.loc[evaluation, FACTORS] @ beta.T + alpha
                        for name in members:
                            key = dict(
                                scenario=case,
                                basis=basis,
                                composition=comp,
                                family=family,
                                series=name,
                                method=mode,
                                fit_date=day,
                                months_fit=i - first,
                            )
                            rows.append(
                                dict(
                                    **key,
                                    anchor_date=dates[first],
                                    first_test=evaluation[0],
                                    last_test=evaluation[-1],
                                    weight_ess=1 / (w @ w),
                                    monthly_alpha=alpha[name],
                                    alpha_log_pa=12 * alpha[name],
                                    train_r2=train_score[name],
                                    next_r2=1
                                    - (
                                        (excess.loc[evaluation, name] - test[name]) ** 2
                                    ).sum()
                                    / (
                                        (excess.loc[evaluation, name] - mean[name]) ** 2
                                    ).sum(),
                                    marginal_equity=marginal[name],
                                    implied_equity=implied[name],
                                    prior_factor=prior.loc[name].abs().idxmax()
                                    if prior is not None
                                    and prior.loc[name].abs().max() > 0
                                    else "",
                                    recovery_months=int(
                                        flags["reconstruction"]
                                        .loc[train.index, name]
                                        .sum()
                                    ),
                                    estimated_quote_months=int(
                                        flags["quote_estimate"]
                                        .loc[train.index, name]
                                        .sum()
                                    ),
                                    estimated_issue_months=int(
                                        flags["estimated_issue"]
                                        .loc[train.index, name]
                                        .sum()
                                    ),
                                    **beta.loc[name].to_dict(),
                                )
                            )
                            if model is not None:
                                restrictions.extend(
                                    dict(
                                        **key,
                                        factor=f,
                                        sign=model.derived_signs_.at[name, f],
                                        prior=prior.at[name, f]
                                        if prior is not None
                                        else 0.0,
                                    )
                                    for f in FACTORS
                                )
                            pred = pd.DataFrame(
                                dict(
                                    excess_log_return=excess.loc[evaluation, name],
                                    fitted=test[name],
                                    mean_only=mean[name],
                                    **{
                                        k: v.loc[evaluation, name]
                                        for k, v in flags.items()
                                    },
                                )
                            )
                            tests.append(pred.assign(**key).reset_index())
                    if pilot:
                        print(
                            pd.DataFrame(rows).loc[
                                :, ["series", "method", "train_r2", "Equity"]
                            ]
                        )
                        return
            print(case, basis, comp, "verified fits", solved, flush=True)
    coeff = pd.DataFrame(rows)
    oos = pd.concat(tests, ignore_index=True)
    assert len(annual) == 11 and len(coeff[coeff.method.eq("family_block")]) == 96 * 11
    assert not coeff.duplicated(KEYS + ["method", "fit_date"]).any()
    assert not oos.duplicated(KEYS + ["method", "date"]).any()
    assert oos.groupby(KEYS + ["method"]).size().eq(130).all()
    assert np.isfinite(coeff[FACTORS]).all().all() and np.isfinite(oos.fitted).all()
    inputs.to_parquet(out / "monthly_factors.parquet")
    coeff.to_csv(out / "annual_betas.csv", index=False)
    oos.to_parquet(out / "held_out_months.parquet", index=False)
    pd.DataFrame(restrictions).to_parquet(out / "priors_and_signs.parquet", index=False)
    score_oos(oos).to_csv(out / "validation.csv", index=False)
    manifest = dict(
        sources=sources,
        settings=dataclasses.asdict(SPEC),
        groups=FAMILIES,
        window=WINDOW,
        minimum=MIN_MONTHS,
        verified_fm_solves=solved,
        solver=SPEC.solver,
        packages={
            k: metadata.version(k)
            for k in (
                "factormodels",
                "factorlasso",
                "qis",
                "mosek",
                "pandas",
                "numpy",
                "cvxpy",
            )
        },
        code_sha256=digest(Path(__file__)),
        output_sha256={
            p.name: digest(p) for p in out.iterdir() if p.suffix in (".parquet", ".csv")
        },
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, default=str, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paper", "rosaa", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.paper, args.rosaa, args.out, args.pilot)
