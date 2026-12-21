"""Read the Q3 book and the original PME constraints and assemble the candidate covariance."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SP = ["medium_70", "accumulator_medium", "decumulator_medium"]
LABELS = ["BRC 70% continuous", "Accumulator 1x", "Decumulator 1x"]
CUT = pd.Timestamp("2026-09-30")
ALPHA = [0.0, 0.5, 1.0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(rosaa, paper, out, parquet_site):
    if parquet_site:
        sys.path.append(str(parquet_site))
        try:
            import pyarrow.parquet
        finally:
            sys.path.pop()
    sys.path.insert(0, str(rosaa / "src"))
    import pyarrow.parquet as pq
    # The extracted PME helper also serves callers supplying an alternate Rosaa source tree.
    sys.path.append(str(Path(__file__).resolve().parents[4] / "rosaa_snapshot/src"))
    from ramen.quant_model_mvp.rosaa.universe.pme_mandates import (
        create_pme_optimisation_data, filter_pme_mandate, load_pme_mandates)
    from pme_weight_floor import compute_feasible_min_weights
    from openpyxl import load_workbook

    res = rosaa / "resources"
    candidates = paper / "replication/validation_candidates"
    q3 = res / "global_saa_universe_data_cmas_usd_2026q3.xlsx"
    mandate = res / "SAA_Input_5_PME_Classic_20260327.xlsx"
    betas_csv = candidates / "20261205/matf_rates_vol_nonpositive/annual_estimates.csv"
    factors_file = candidates / "20261205/matf_annual/monthly_factors.parquet"
    nav_file = candidates / "20261203/embedded_fee_2pct/estimated_6m/daily.parquet"
    hashes = {p.name: digest(p) for p in [q3, mandate, betas_csv, factors_file, nav_file]}
    expected = ["5b33a20a9ee1922743b2dee27698439e9d0831db51e9bf34a1118c486653a1f2",
                "3a54714df92f8593d386e37d9f3b375b160dea49c7dc7b007254ca2db57333f5",
                "42c77713fd13462bbf581155784a808987780266c32fa206697306f6a56b912a",
                "e86003a1b5c53503a38d6b2ca67ae8b6bf9205598395c596ee339d6a610a1c56"]
    assert [hashes[p.name] for p in [q3, betas_csv, factors_file, nav_file]] == expected
    data, ranges, configs, _ = load_pme_mandates(local_path=str(res) + "/", pme_file_name=mandate.name,
                                                   sheet_names=["S1", "S2", "S3"])
    policies = {}
    for sheet in ["S1", "S2", "S3"]:
        rows = filter_pme_mandate(data, ranges, sheet_name=sheet, reference_ccy="USD", risk_profile="Mod", alt_inv="EX")
        w, meta, groups = create_pme_optimisation_data(*rows)
        if sheet == "S1":
            bench, metadata = w.copy(), meta.copy()
        else:
            pd.testing.assert_series_equal(bench, w)
        floor = compute_feasible_min_weights(bench.index, groups, pd.Series({"JPCAUS3M Index": .05}))
        policies[sheet] = (groups.group_loadings.astype(float), groups.group_min_allocation.astype(float),
                           groups.group_max_allocation.astype(float), floor,
                           float(configs.loc[sheet,"tracking_error_vol"]))
    assert len(bench) == 16 and abs(bench.sum()-1)<1e-10
    book = load_workbook(q3, read_only=True, data_only=True)
    def sheet(name):
        rows = iter(book[name].values)
        head = next(rows)
        return pd.DataFrame(rows, columns=["id", *head[1:]]).set_index("id")
    facts, fmean, F = sheet("cma_metadata"), sheet("factor_cmas").base, sheet("x_covar")
    b0 = sheet("y_betas").loc[bench.index]
    var0 = sheet("y_variances").loc[bench.index,"residual_var"]
    assert list(fmean.index) == list(F.columns) == list(F.index) == list(b0.columns)
    assert sheet("config_snapshot").loc["cma_run.as_of","value"].startswith("2026-09-30")
    raw = pd.read_csv(betas_csv)
    sp = raw.query("holding_year==2026 and beta_span==120").set_index("series",verify_integrity=True).loc[SP]
    assert sp.fit_date.eq("2025-12-30").all() and sp.months_fit.eq(120).all()
    assert sp["Private Equity"].eq(0).all() and sp["Rates Vol"].le(0).all()
    b = sp.loc[:,F.index]
    monthly = pd.DataFrame(pq.ParquetFile(factors_file).read().to_pydict()).set_index("date").loc[:CUT]
    fields = ["date","series","basis","composition","nav","nky_estimated","nav_reconstructed",
              "funded_contracts_issued_on_estimate"]
    records = pd.DataFrame(pq.ParquetFile(nav_file).read(columns=fields).to_pydict())
    records = records.query("series in @SP and basis=='cash_backed' and composition=='individual'")
    nav = records.pivot(index="date",columns="series",values="nav").loc[monthly.index, SP]
    y = np.log(nav).diff().sub(monthly.usd_log_cash,axis=0).iloc[-120:]
    eps = y - monthly.loc[y.index,F.index] @ b.T
    assert eps.notna().all().all() and len(eps)==120 and eps.index[-1]==CUT
    weights = (1-2/121)**np.arange(119,-1,-1)
    weights /= weights.sum()
    centered = eps.to_numpy() - weights @ eps.to_numpy()
    resid = pd.Series(12*(weights @ (centered**2)), index=SP)
    all_beta = pd.concat([b0,b])
    d = pd.concat([var0,resid])
    assert np.isfinite(d).all() and d.ge(0).all()
    covariance = all_beta @ F @ all_beta.T + np.diag(d)
    legacy = b0 @ F @ b0.T + np.diag(var0)
    np.testing.assert_allclose(covariance.loc[bench.index,bench.index],legacy,rtol=0,atol=1e-15)
    asset = pd.DataFrame(index=all_beta.index)
    asset["name"] = pd.concat([metadata.CleanName30,pd.Series(LABELS,index=SP)])
    asset["group"] = pd.concat([metadata.ACLvl1,pd.Series("Structured products",index=SP)])
    asset["benchmark"] = bench.reindex(asset.index,fill_value=0)
    dcash = float(facts.loc["JPCAUS3M Index","rf_rate"])
    asset["mu0"] = pd.concat([facts.loc[bench.index,"base_total_cma"],dcash+b@fmean])
    asset["sp_alpha"] = sp.stat_alpha_120.reindex(asset.index,fill_value=0)
    asset["residual_variance"] = d
    asset["vol"] = np.sqrt(np.diag(covariance))
    asset["equity_beta"] = all_beta.Equity
    assert np.isfinite(asset.drop(columns=["name","group"])).all().all()
    for s,(g,lo,hi,fl,te) in policies.items():
        group = g.reindex(asset.index,fill_value=0)
        group["SP sleeve"] = group.index.isin(SP).astype(int)
        group.index.name = "asset"
        group.to_csv(out/f"group_loadings_{s}.csv")
        pd.DataFrame({"min":pd.concat([lo,pd.Series({"SP sleeve":0.})]),
                      "max":pd.concat([hi,pd.Series({"SP sleeve":.1})])}).loc[group.columns].to_csv(out/f"group_limits_{s}.csv")
        fs=fl.reindex(asset.index,fill_value=0)
        if s!="S1": np.testing.assert_allclose(asset["floor"],fs)
        asset["floor"]=fs
    asset.index.name="asset"
    asset.to_csv(out/"asset_inputs.csv")
    covariance.to_csv(out/"covariance_annual.csv")
    # Store original data-quality indicators for the risk estimation endpoints.
    flags=records[records.date.isin(eps.index)].set_index(["date","series"])[fields[-3:]].sort_index()
    flags.to_csv(out/"sp_endpoint_flags.csv")
    manifest={"input_sha256":hashes,"cma_cut":str(CUT.date()),"sp_fit":sp.fit_date.iloc[0],
              "residual_window":[str(eps.index[0].date()),str(eps.index[-1].date())],
              "usd_cash":dcash,"te":{s:q[-1] for s,q in policies.items()}}
    (out/"inputs.json").write_text(json.dumps(manifest,indent=2))
    print(asset[["name","group","benchmark","mu0","vol","floor"]].round(5).to_string(),flush=True)

    # Research sensitivity. Build a positive-semidefinite empirical residual extension
    # with the original incumbent residual block still exactly diagonal.
    archive_resid = sheet("residuals").loc[:,bench.index]
    archive_resid.index = pd.to_datetime(archive_resid.index).to_period("M")
    book.close()
    eps_m=eps.set_axis(eps.index.to_period("M"))
    ar=archive_resid.reindex(eps_m.index)
    # Some fixed-cash rows have zero marginal residual risk and need no observations.
    active=var0[var0>1e-14].index
    ar=ar[active]
    pooled=ar.join(eps_m).dropna()
    if len(pooled)<60: raise ValueError(f"Only {len(pooled)} common residual observations")
    hist=np.corrcoef(pooled.to_numpy(),rowvar=False)
    # Shrink the empirical joint correlation halfway towards independence, then
    # whiten the incumbent block. SP marginal correlations/variances stay intact.
    corr=.5*np.eye(len(hist))+.5*hist
    n=len(active)
    val,vec=np.linalg.eigh(corr[:n,:n])
    cross=(vec@np.diag(1/np.sqrt(val))@vec.T)@corr[:n,n:]
    cr=pd.DataFrame(np.eye(len(d)),index=d.index,columns=d.index)
    cr.loc[active,SP]=cross
    cr.loc[SP,active]=cross.T
    cr.loc[SP,SP]=corr[n:,n:]
    assert np.linalg.eigvalsh(cr).min()>-1e-10
    alt=all_beta@F@all_beta.T + cr.mul(np.sqrt(d),axis=0).mul(np.sqrt(d),axis=1)
    np.testing.assert_allclose(alt.loc[bench.index,bench.index],legacy,rtol=0,atol=1e-14)
    alt.to_csv(out/"covariance_residual_sensitivity.csv")
    manifest["residual_dependence_months"]=len(pooled)
    (out/"inputs.json").write_text(json.dumps(manifest,indent=2))

