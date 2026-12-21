"""Matched annual Global Equity prior run. Use the Rosaa research runtime.

Arguments: paper directory, Rosaa checkout, separate output directory.
The sibling matf_annual archive supplies the immutable control and helpers.
"""

import argparse
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from factorlasso import LassoModelType
from ramen.quant_model_mvp.matf.beta_priors import build_factor_for_prior

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "matf_annual"))
import rolling_matf as old
import report_matf as display


def marginal_hac(equity, y, w):
    """Independent slope and Bartlett SE on the complete monthly observation grid."""
    n = len(w)
    x = equity - w @ equity
    project = w * x / (w @ x**2)
    slope = project @ y
    residual = y - (w @ y) - np.outer(x, slope)
    influence = project[:, None] * residual
    variance = (influence**2).sum(axis=0)
    for lag in range(1, 4):
        variance += 2 * (1 - lag / 4) * (influence[lag:] * influence[:-lag]).sum(axis=0)
    return slope, np.sqrt(variance * n / (n - 2)), project


def fit(y, x, prices, method):
    instrument = pd.DataFrame(
        {"FactorPrior1": "Equity", "FactorPrior2": None}, index=y.columns
    )
    factors = old.PRODUCTION_CMA_MODEL.factor_model
    mapped = build_factor_for_prior(instrument, factors)
    assert mapped.eq("Equity").all()
    flags = pd.Series(False, index=y.columns)
    signs = old.compute_beta_loading_signs_for_matf(flags, flags, factors)
    estimator = old.get_covar_estimator(
        old.SPEC, factors_beta_loading_signs=signs, factor_for_prior=mapped
    )
    group = pd.Series(1, index=y.columns)
    kwargs = {}
    if method == "row_group":
        estimator = dataclasses.replace(
            estimator,
            lasso_model=dataclasses.replace(
                estimator.lasso_model,
                model_type=LassoModelType.GROUP_LASSO,
                group_data=group,
            ),
        )
    else:
        kwargs = dict(
            precomputed_clusters={"ME": group},
            precomputed_asof=y.index[0],
            precomputed_linkages={"ME": None},
            precomputed_cutoffs={"ME": None},
        )
    result = estimator.fit_current(
        risk_factor_prices=prices.loc[y.index[0] : y.index[-1]],
        asset_returns_dict={"ME": y},
        cutoff=y.index[-1],
        **kwargs,
    )
    model = estimator.lasso_model
    model.fit(x=x, y=y, external_clusters=group if kwargs else None)
    assert model.clusters.nunique() == 1 and model.linkage_ is None
    beta = result.loadings.loc[y.columns, old.FACTORS].copy()
    np.testing.assert_allclose(model.estimated_betas, beta, atol=1e-8, rtol=0)
    assert beta["Private Equity"].abs().max() < 1e-6
    beta["Private Equity"] = 0.0
    alpha = model.alpha_const_.reindex(y.columns)
    diag = model.prior_bound_diagnostics_.set_index("asset").loc[y.columns]
    assert (
        diag.factor.eq("Equity").all()
        and diag.hac_lags.eq(3).all()
        and diag.n_std.eq(1).all()
    )
    assert diag.index.is_unique and diag.status.isin(["imposed", "zero_floor"]).all()
    assert model.effective_beta_prior_.drop(columns="Equity").eq(0).all().all()
    slope, se, project = marginal_hac(
        x.Equity.iloc[1:].to_numpy(), y.iloc[1:].to_numpy(), old.weights(len(y) - 1)
    )
    floor = np.maximum(0, abs(slope) - se)
    np.testing.assert_allclose(
        diag[["reference_beta", "se_hac", "floor"]],
        np.column_stack([slope, se, floor]),
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        model.effective_beta_prior_.Equity, slope, atol=1e-11, rtol=0
    )
    assert np.min(np.sign(slope) * beta.Equity - floor) > -1e-6
    lower = model.prior_lower_bounds_.Equity
    upper = model.prior_upper_bounds_.Equity
    np.testing.assert_allclose(
        lower, np.where((floor > 0) & (slope > 0), floor, np.nan), atol=1e-11
    )
    np.testing.assert_allclose(
        upper, np.where((floor > 0) & (slope < 0), -floor, np.nan), atol=1e-11
    )
    return (
        beta,
        alpha,
        diag.assign(lower=lower, upper=upper),
        model.derived_signs_,
        project,
    )


def run(paper, rosaa, out, pilot=False):
    ref = paper / "replication/validation_candidates/20261205/matf_annual"
    assert out.resolve() != ref.resolve()
    receipt = json.loads((ref / "manifest.json").read_text())
    assert old.digest(Path(old.__file__)) == receipt["code_sha256"]
    assert old.digest(Path(display.__file__)) == receipt["report_code_sha256"]
    for file in [
        "annual_betas.csv",
        "held_out_months.parquet",
        "monthly_factors.parquet",
        "validation.csv",
    ]:
        assert old.digest(ref / file) == receipt["output_sha256"][file]
    hist, prices, inputs, sources = old.load_inputs(paper, rosaa)
    pd.testing.assert_frame_equal(
        inputs, pd.read_parquet(ref / "monthly_factors.parquet"), check_exact=True
    )
    control = pd.read_csv(
        ref / "annual_betas.csv",
        float_precision="round_trip",
        parse_dates=["anchor_date", "fit_date", "first_test", "last_test"],
    )
    methods = ["family_block", "row_group"]
    control = control[control.method.isin(methods)]
    keys = old.KEYS + ["method", "fit_date"]
    archive = pd.read_parquet(ref / "held_out_months.parquet")
    test = archive[archive.method.isin(methods)].copy()
    test.rename(columns={"fitted": "automatic_fitted"}, inplace=True)
    result, all_signs = [], []
    solves = 0
    for (case, basis, comp), block in control.groupby(old.KEYS[:3], sort=False):
        book = hist[case].loc[
            hist[case].basis.eq(basis) & hist[case].composition.eq(comp)
        ]
        nav = book.pivot(index="date", columns="series", values="nav").loc[inputs.index]
        excess = np.log(nav).diff().sub(inputs.usd_log_cash, axis=0)
        for (family, day, mode), rows in block.groupby(
            ["family", "fit_date", "method"], sort=False
        ):
            members = old.FAMILIES[family]
            b = rows.set_index("series").loc[members].copy()
            anchor = b.anchor_date.iloc[0]
            y = excess.loc[anchor:day, members].copy()
            x = inputs.loc[y.index, old.FACTORS].copy()
            y.iloc[0] = np.nan
            x.iloc[0] = np.nan
            assert b.months_fit.eq(len(y) - 1).all() and day.month == 12
            beta, alpha, diag, signs, project = fit(y, x, prices, mode)
            if pilot:
                print(
                    diag[
                        [
                            "factor",
                            "selection",
                            "reference_beta",
                            "se_hac",
                            "floor",
                            "status",
                        ]
                    ]
                )
                return
            w = old.weights(len(y) - 1)
            valid = y.iloc[1:]
            mean = w @ valid
            fitted = x.iloc[1:] @ beta.T + alpha
            np.testing.assert_allclose(
                diag.reference_beta, b.marginal_equity, atol=1e-12
            )
            b["automatic_prior"] = b.prior_factor
            b["automatic_equity"] = b.Equity
            b["automatic_implied_equity"] = b.implied_equity
            b["prior_factor"] = "Equity"
            b["prior_selection"] = diag.selection
            b["equity_prior"] = diag.reference_beta
            b["equity_prior_se"] = diag.se_hac
            b["equity_lower"] = diag.lower
            b["equity_upper"] = diag.upper
            b["equity_floor_binding"] = diag.imposed & (
                beta.Equity.abs() - diag.floor
            ).abs().le(1e-5)
            b[old.FACTORS] = beta
            b["monthly_alpha"] = alpha
            b["alpha_log_pa"] = 12 * alpha
            b["train_r2"] = 1 - (w @ (valid - fitted).pow(2)) / (
                w @ (valid - mean).pow(2)
            )
            b["implied_equity"] = project @ fitted
            b["holding_year"] = day.year + 1
            b = b.drop(columns="next_r2").reset_index()
            result.append(b)
            all_signs.append(b[keys].join(signs, on="series"))
            solves += 1
        print(case, basis, comp, solves, "fits", flush=True)
    beta = pd.concat(result, ignore_index=True)
    z = test.merge(
        beta[keys + old.FACTORS + ["monthly_alpha"]],
        on=keys,
        validate="m:1",
        sort=False,
    )
    test = test.reset_index(drop=True)
    assert z[keys + ["date"]].equals(test[keys + ["date"]])
    test["fitted"] = z.monthly_alpha + (
        inputs.loc[z.date, old.FACTORS].to_numpy() * z[old.FACTORS].to_numpy()
    ).sum(axis=1)
    sse = (
        test.assign(
            error=(test.excess_log_return - test.fitted) ** 2,
            baseline=(test.excess_log_return - test.mean_only) ** 2,
        )
        .groupby(keys)[["error", "baseline"]]
        .sum()
    )
    beta = beta.join((1 - sse.error / sse.baseline).rename("next_r2"), on=keys)
    scores = old.score_oos(test)
    auto = pd.read_csv(ref / "validation.csv", float_precision="round_trip")
    ix = old.KEYS + ["method", "period"]
    scores = scores.join(
        auto.set_index(ix)[["oos_r2", "annualized_rmse"]].add_prefix("automatic_"),
        on=ix,
    )
    scores["r2_change_pp"] = 100 * (scores.oos_r2 - scores.automatic_oos_r2)
    assert (
        len(beta) == 1276
        and solves == 396
        and test.groupby(keys[:-1]).size().eq(130).all()
    )
    assert not beta.duplicated(keys).any() and not scores.automatic_oos_r2.isna().any()
    assert beta.prior_selection.nunique() == 1
    delta = display.verify(beta, test, inputs)
    out.mkdir(exist_ok=True, parents=True)
    beta.to_csv(out / "annual_betas.csv", index=False)
    scores.to_csv(out / "validation.csv", index=False)
    test.to_parquet(out / "held_out_months.parquet", index=False)
    pd.concat(all_signs, ignore_index=True).to_parquet(
        out / "resolved_signs.parquet", index=False
    )
    sources["automatic_manifest"] = old.digest(ref / "manifest.json")
    sources["Rosaa/src/ramen/quant_model_mvp/matf/beta_priors.py"] = old.digest(
        rosaa / "src/ramen/quant_model_mvp/matf/beta_priors.py"
    )
    files = [
        "annual_betas.csv",
        "held_out_months.parquet",
        "validation.csv",
        "resolved_signs.parquet",
    ]
    manifest = dict(
        sources=sources,
        selector=dict(FactorPrior1="Equity", FactorPrior2=None),
        settings=dataclasses.asdict(old.SPEC),
        verified_fm_solves=solves,
        verified_hac_targets=len(beta),
        max_held_out_projection_error=delta,
        packages={k: old.metadata.version(k) for k in receipt["packages"]},
        code_sha256=old.digest(Path(__file__)),
        output_sha256={s: old.digest(out / s) for s in files},
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paper", "rosaa", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pilot", action="store_true")
    run(**vars(parser.parse_args()))
