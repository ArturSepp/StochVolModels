"""Annual fixed-family MATF estimates with explicit nonpositive Rates Vol exposure."""
import argparse
import dataclasses
import json
import sys
from pathlib import Path


def fit_block(prior, alpha_estimator, window, prices, span, reference_signs):
    import numpy as np
    import pandas as pd

    old = prior.old
    x, y = window
    members = y.columns
    factor_model = old.PRODUCTION_CMA_MODEL.factor_model
    flags = pd.Series(False, index=members)
    limits = old.compute_beta_loading_signs_for_matf(flags, flags, factor_model)
    limits["Rates Vol"] = -1.0
    assert limits["Private Equity"].eq(0).all()
    instruments = pd.DataFrame({"FactorPrior1": "Equity", "FactorPrior2": None}, index=members)
    equity_prior = prior.build_factor_for_prior(instruments, factor_model)
    assert equity_prior.eq("Equity").all()
    spec = dataclasses.replace(old.SPEC, span_freq_dict={**old.SPEC.span_freq_dict, "ME": span})
    estimator = old.get_covar_estimator(spec, factors_beta_loading_signs=limits, factor_for_prior=equity_prior)
    group = pd.Series(1, index=members)
    result = estimator.fit_current(
        risk_factor_prices=prices.loc[y.index[0]:y.index[-1]],
        asset_returns_dict={"ME": y}, cutoff=y.index[-1],
        precomputed_clusters={"ME": group}, precomputed_asof=y.index[0],
        precomputed_linkages={"ME": None}, precomputed_cutoffs={"ME": None},
    )
    signs = result.derived_signs.loc[members, old.FACTORS]
    pd.testing.assert_frame_equal(
        signs.drop(columns="Rates Vol").rename_axis(None),
        reference_signs.loc[members, old.FACTORS].drop(columns="Rates Vol").rename_axis(None),
        check_names=False, check_dtype=False,
    )
    assert signs["Rates Vol"].eq(-1.0).all() and signs["Private Equity"].eq(0.0).all()
    betas = result.loadings.loc[members, old.FACTORS].copy()
    assert np.isfinite(betas.to_numpy()).all()
    positive_slack = max(0.0, betas["Rates Vol"].max())
    assert positive_slack < 1e-7 and betas["Private Equity"].abs().max() < 1e-7
    betas["Rates Vol"] = betas["Rates Vol"].clip(upper=0.)
    betas["Private Equity"] = 0.
    xv, yv = x.iloc[1:], y.iloc[1:]
    weights = (1 - 2 / (span + 1)) ** np.arange(len(yv) - 1, -1, -1)
    weights /= weights.sum()
    slope, se, _ = prior.marginal_hac(xv.Equity.to_numpy(), yv.to_numpy(), weights)
    assert np.all(np.sign(slope) * betas.Equity >= np.maximum(0, abs(slope) - se) - 1e-6)
    residual = yv - xv @ betas.T
    intercept = weights @ residual
    model_residual = result.residuals.loc[:, members].dropna(how="all")
    pd.testing.assert_index_equal(model_residual.index, yv.index, check_names=False)
    np.testing.assert_allclose(model_residual, 12 * residual, rtol=0, atol=1e-7)
    summary = betas.copy()
    summary["train_r2"] = 1 - (weights @ (residual - intercept).pow(2)) / (weights @ (yv - weights @ yv).pow(2))
    summary["alpha_intercept_pa"] = 12 * intercept
    for alpha_span in (60, 120):
        summary[f"stat_alpha_{alpha_span}"] = alpha_estimator(result, alpha_span={"ME": alpha_span}, asset_frequencies="ME")
    summary["stat_alpha_cma"] = summary[f"stat_alpha_{spec.alpha_span['ME']}"]
    return summary, positive_slack


def run(paper, rosaa, out):
    candidates = paper / "replication/validation_candidates/20261205"
    prior_folder = candidates / "matf_equity_prior"
    control_folder = candidates / "matf_rates_vol_free"
    sys.path[:0] = [str(rosaa / "src"), str(prior_folder), str(control_folder)]
    import run_regressions as control  # initializes the archived parquet reader
    import equity_prior as prior
    import pandas as pd
    import numpy as np
    from factormodels.estimation._results import estimate_historical_alpha

    old = prior.old
    manifest = json.loads((control_folder / "manifest.json").read_text())
    assert old.digest(Path(control.__file__)) == manifest["code"]
    for name in ("annual_estimates.csv", "annual_signs.csv"):
        assert old.digest(control_folder / name) == manifest["files"][name]
    assert {k: old.metadata.version(k) for k in manifest["versions"]} == manifest["versions"]
    assert old.SPEC.alpha_span == {"ME": 120, "QE": 40}
    history, prices, inputs, hashes = old.load_inputs(paper, rosaa)
    assert hashes == manifest["source_hashes"]
    options = dict(float_precision="round_trip", parse_dates=["fit_date", "anchor_date"])
    control_estimates = pd.read_csv(control_folder / "annual_estimates.csv", **options)
    controls = pd.read_csv(control_folder / "annual_signs.csv", **options).query("rates_vol_rule == 'screened'")
    book = history["estimated_6m"].query("basis=='cash_backed' and composition=='individual'")
    nav = book.pivot(index="date", columns="series", values="nav").loc[inputs.index]
    monthly = np.log(nav).diff().sub(inputs.usd_log_cash, axis=0)
    frames, slacks = [], []
    for (day, family, span), rows in controls.groupby(["fit_date", "family", "beta_span"]):
        members = old.FAMILIES[family]
        first = rows.anchor_date.iat[0]
        x = inputs.loc[first:day, old.FACTORS].copy()
        y = monthly.loc[first:day, members].copy()
        x.iloc[0] = y.iloc[0] = float("nan")
        assert rows.months_fit.eq(len(y) - 1).all() and y.iloc[1:].notna().all().all()
        estimates, slack = fit_block(prior, estimate_historical_alpha, (x, y), prices, span, rows.set_index("series"))
        slacks.append(slack)
        frames.append(estimates.rename_axis("series").reset_index().assign(
            family=family, holding_year=day.year + 1, fit_date=day, anchor_date=first,
            months_fit=len(y) - 1, beta_span=span, rates_vol_rule="nonpositive",
        ))
    result = pd.concat(frames, ignore_index=True)
    key = ["family", "series", "holding_year", "beta_span"]
    assert len(frames) == 66 and len(result) == 220 and not result.duplicated(key).any()
    assert result["Rates Vol"].le(0).all() and result["Private Equity"].eq(0).all()
    assert result.filter(regex="^stat_alpha").notna().all().all()
    free = control_estimates.query("rates_vol_rule=='free'").set_index(key)
    result = result.join(free[["Rates Vol", "train_r2"]].add_suffix("_free"), on=key, validate="1:1")
    assert result["train_r2_free"].notna().all()
    out.mkdir(exist_ok=True, parents=True)
    path = out / "annual_estimates.csv"
    result.to_csv(path, index=False)
    receipt = dict(scope=manifest["scope"], rates_vol_bound="beta <= 0", private_equity_beta=0,
                   expert_prior="Equity", primary_beta_span_months=120,
                   cma_alpha_span=dict(old.SPEC.alpha_span), sensitivity_span_months=60,
                   number_family_fits=len(frames), number_index_estimates=len(result),
                   max_solver_positive_slack=max(slacks), control_manifest_sha256=old.digest(control_folder / "manifest.json"),
                   results_sha256=old.digest(path), code_sha256=old.digest(Path(__file__)))
    (out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    print(result.query("holding_year==2026 and beta_span==120").groupby("family")[["Rates Vol", "stat_alpha_cma"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paper", "rosaa", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
