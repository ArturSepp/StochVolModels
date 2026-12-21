"""Dated native market and fit provenance for the single-name USD accrual contracts.

The paper adapter selects each equity's five-strike fit, forward curve and completed-week
quanto inputs. Public SVM owns curve interpolation, pricing and the contract state.
"""

from __future__ import annotations

from hashlib import sha256
from importlib import metadata
from inspect import getsource
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np
import pandas as pd

from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.local_vol import LocalVolSurface
from stochvolmodels.pde_solvers import Grid1D
from stochvolmodels.pricers.local_vol_pde_pricer import LocalVolPdePricer
from stochvolmodels.data.option_chain import OptionChain
from svm_brc_fits import T, fingerprint, fit_day, fit_one
from svm_brc_inputs import NAMES, STRIKES, TENORS, MarketHistory, file_hash, load_market

CURRENCIES = dict(zip(NAMES, ("USD", "EUR", "JPY")))
FX = {"SX5E": "EURUSD", "NKY": "USDJPY"}
PILOTS = ("2010-10-29", "2020-01-31")
VOL_TOL = 1e-6
IV_BP_TOL = 0.1


def verify_wheel(path: Path, *, installed: bool) -> dict:
    """Identify wheel bytes and, for the running SVM, verify package files against them."""
    with ZipFile(path) as archive:
        meta = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
        from email.parser import BytesParser

        headers = BytesParser().parsebytes(archive.read(meta))
        if headers["Name"].lower() != "stochvolmodels":
            raise ValueError(f"Unexpected wheel {path}")
        if installed:
            import stochvolmodels

            dist = metadata.distribution("stochvolmodels")
            if (
                dist.version != headers["Version"]
                or Path(stochvolmodels.__file__).resolve()
                != Path(dist.locate_file("stochvolmodels/__init__.py")).resolve()
            ):
                raise ValueError(f"Running interpreter does not load {path.name}")
            for member in archive.namelist():
                if member.startswith("stochvolmodels/") and member.endswith(".py"):
                    if Path(dist.locate_file(member)).read_bytes() != archive.read(member):
                        raise ValueError(f"Installed SVM file differs from wheel: {member}")
    return {"version": headers["Version"], "wheel_sha256": file_hash(path)}


def load_archive(
    manifest_path: Path, market: MarketHistory, cache: Path, feature_wheel: Path
) -> tuple[dict, dict, dict]:
    """Verify the source specification and read dated marginal fits from the read-only archive."""
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    paper = manifest_path.resolve().parent.parent
    package = source["packages"]
    original = paper / "wheels" / f"stochvolmodels-{package['svm']}-py3-none-any.whl"
    if verify_wheel(original, installed=False)["wheel_sha256"] != package["wheel_sha256"]:
        raise ValueError("Originating BRC wheel hash mismatch")
    feature = verify_wheel(feature_wheel, installed=True)
    if (
        market.cache_hash != source["market_sha256"]
        or file_hash(cache / "local_closes_lows.csv") != source["lows_sha256"]
    ):
        raise ValueError("Historical input hash mismatch")
    key = fingerprint(
        [
            market.cache_hash,
            package,
            5,
            getsource(fit_one),
            getsource(load_market),
            getsource(fit_day),
        ]
    )
    if key != source["fit_key"]:
        raise ValueError("Source fit key disagrees with the manifest and calibration specification")
    db_path = paper / ".svm_work" / "replay.sqlite3"
    digest = sha256()
    rows = {}
    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as db:
        for date, payload in db.execute(
            "SELECT day,data FROM fits WHERE key=? ORDER BY day", (key,)
        ):
            digest.update((date + "\n" + payload + "\n").encode())
            rows[pd.Timestamp(date)] = json.loads(payload)
    if not rows:
        raise ValueError(f"No saved fits for {key}")
    evidence = dict(
        source_manifest_sha256=file_hash(manifest_path),
        fit_key=key,
        fit_rows_sha256=digest.hexdigest(),
        source_packages=package,
        feature_wheel=feature,
        market_sha256=market.cache_hash,
        closes_sha256=source["lows_sha256"],
        feature_packages={
            n: metadata.version(n) for n in package if n not in ("svm", "wheel_sha256")
        },
    )
    frozen = pd.read_csv(manifest_path.parent / "coverage.csv", parse_dates=["day"]).set_index(
        "day"
    )
    sample = market.panel.loc[source["first_eligible_issue"] : source["asof_end"]].index
    if (
        not np.array_equal(
            sample.to_numpy(dtype="datetime64[ns]"), frozen.index.to_numpy(dtype="datetime64[ns]")
        )
        or len(sample) != source["joint_sessions"]
    ):
        raise ValueError("Calendar differs from the frozen coverage ledger")
    for name in NAMES:
        statuses = pd.Series(
            [rows.get(d, {}).get(name, {}).get("status") for d in sample], index=sample
        )
        if (
            not statuses.eq(frozen[name + "_fit"]).all()
            or statuses.value_counts().to_dict() != source["fit_status_counts"][name]
        ):
            raise ValueError(f"Archived date/name statuses disagree with coverage for {name}")
    return source, rows, evidence


def surface(entry: dict) -> LocalVolSurface:
    return LocalVolSurface(np.array([T]), Grid1D(np.array(entry["x"])), np.array([entry["vol"]]))


def calibration_inputs(row: pd.Series, name: str) -> tuple:
    return (
        row[name],
        row[f"{name}_180_F"],
        np.array([row[f"{name}_180_{k}"] for k in STRIKES], dtype=float) / 100,
    )


def fresh_fit(row: pd.Series, name: str) -> dict:
    values = calibration_inputs(row, name)
    if not np.all(
        np.isfinite(np.r_[values[0], values[1], values[2]])
        & (np.r_[values[0], values[1], values[2]] > 0)
    ):
        return {"status": "missing_marginal"}
    try:
        return fit_one(*values)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "fit_error", "detail": str(exc)}


def repriced_ivs(row: pd.Series, name: str, fit: dict) -> np.ndarray:
    """Rebuild the archived refined-mesh Black IVs in original strike order."""
    spot, forward, _ = calibration_inputs(row, name)
    k = spot * np.array(STRIKES) / (100 * forward)
    chain = OptionChain(
        ttms=np.array([T]),
        forwards=np.ones(1),
        discfactors=np.ones(1),
        strikes_ttms=[k],
        optiontypes_ttms=[np.where(k < 1, "P", "C")],
        ids=np.array(["6M"]),
    )
    grid = Grid1D.uniform(-2.0, 2.0, 2 * fit["grid"] - 1)
    detail = LocalVolPdePricer(grid=grid).price_chain_detailed(
        chain, surface(fit), time_grid=np.r_[np.arange(0.0, T, 7 / 1460), T]
    )
    return detail.implied_vols[0]


def audit_fits(market: MarketHistory, fits: dict) -> pd.DataFrame:
    """Cross-check both pilots, a sell-off, a bad wing and the distinct rejection families."""
    samples = {(pd.Timestamp(d), n) for d in (*PILOTS, "2020-03-16") for n in NAMES}
    samples.add((pd.Timestamp("2024-01-31"), "NKY"))
    first_rejected = {}
    for day, entries in fits.items():
        for name, saved in entries.items():
            if saved["status"] != "ok":
                first_rejected.setdefault((name, saved["status"]), (day, name))
    samples.update(first_rejected.values())
    checks = []
    for day, name in sorted(samples):
        saved, row = fits[day][name], market.panel.loc[day]
        fresh = fresh_fit(row, name)
        ok = fresh["status"] == saved["status"]
        rec = dict(
            date=day, name=name, archive_status=saved["status"], fresh_status=fresh["status"]
        )
        if "vol" in saved and "vol" in fresh:
            old_iv, new_iv = (repriced_ivs(row, name, fit) for fit in (saved, fresh))
            _, _, target = calibration_inputs(row, name)
            rec.update(
                node_diff=max(abs(np.array(saved["x"]) - fresh["x"])),
                vol_diff=max(abs(np.array(saved["vol"]) - fresh["vol"])),
                repriced_iv_diff_bp=max(abs(old_iv - new_iv)) * 1e4,
                archive_refined_error_diff_bp=abs(
                    max(abs(old_iv - target)) * 1e4 - saved["fine_iv_bp"]
                ),
            )
            ok = bool(
                ok
                and saved["grid"] == fresh["grid"]
                and rec["node_diff"] <= 1e-12
                and rec["vol_diff"] <= VOL_TOL
                and rec["repriced_iv_diff_bp"] <= IV_BP_TOL
                and rec["archive_refined_error_diff_bp"] <= IV_BP_TOL
            )
        elif saved["status"] == "fit_error":
            ok = ok and fresh.get("detail") == saved.get("detail")
        checks.append({**rec, "matches": ok})
    return pd.DataFrame(checks)


def weekly_quanto(raw: pd.DataFrame, joint: pd.DatetimeIndex, name: str) -> pd.DataFrame:
    """52 completed W-FRI returns, restricted to this foreign equity and its own FX series."""
    from qis.models.linear.ewm import compute_ewm_covar_tensor

    fx = FX[name]
    levels = raw.reindex(joint)[[name, fx]].where(lambda x: np.isfinite(x) & (x > 0)).dropna()
    if name == "NKY":
        levels[fx] = 1.0 / levels[fx]
    weekly = levels.resample("W-FRI").last()
    returns = np.log(weekly).diff().dropna()
    if len(returns) < 52:
        return pd.DataFrame(
            {
                "fx_vol": pd.Series(dtype=float),
                "equity_fx": pd.Series(dtype=float),
                "observed": pd.Series(dtype="datetime64[ns]"),
            },
            index=pd.DatetimeIndex([]),
        )
    cov = compute_ewm_covar_tensor(returns.to_numpy(), span=52)[51:]
    sigma = np.sqrt(cov[:, (0, 1), (0, 1)])
    valid = np.isfinite(sigma).all(axis=1) & (sigma > 0).all(axis=1)
    dates = returns.index[51:][valid]
    rho = cov[valid, 0, 1] / np.prod(sigma[valid], axis=1)
    observed = levels.index.to_series().resample("W-FRI").last().reindex(dates)
    return pd.DataFrame(
        dict(
            fx_vol=np.sqrt(52) * sigma[valid, 1], equity_fx=np.clip(rho, -1, 1), observed=observed
        ),
        index=dates,
    )


def input_coverage(market: MarketHistory, fits: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-name availability on every historical reporting session, before strike solving."""
    frames = []
    for name in NAMES:
        fwd = [f"{name}_{d}_F" for d in TENORS]
        iv = [f"{name}_180_{k}" for k in STRIKES]
        data = market.panel.loc[dates]
        record = pd.DataFrame(index=dates)
        record["name"] = name
        record["roll"] = dates.isin(market.rolls.array)
        record["fit_status"] = [
            fits.get(d, {}).get(name, {}).get("status", "missing_fit") for d in dates
        ]
        record["spot_ok"] = np.isfinite(data[name]) & (data[name] > 0)
        record["spot_source"] = dates.where(record.spot_ok)
        record["forwards_ok"] = (np.isfinite(data[fwd]) & (data[fwd] > 0)).all(axis=1)
        record["smile_ok"] = (np.isfinite(data[iv]) & (data[iv] > 0)).all(axis=1)
        record["discount_ok"] = np.isfinite(data.rate)
        sources = market.sources.loc[dates]
        record["rate_source"] = sources.rate
        for col in fwd + iv:
            record[col.removeprefix(name + "_") + "_source"] = sources[col]
        record["fx_vol"], record["equity_fx"] = 0.0, 0.0
        record["risk_week"], record["risk_observed"] = pd.NaT, pd.NaT
        if name in FX:
            risks = weekly_quanto(market.raw, market.panel.index, name)
            risks["risk_week"] = risks.index
            rf = risks.reindex(dates, method="ffill")
            record["fx_vol"], record["equity_fx"] = rf.fx_vol, rf.equity_fx
            record["risk_week"], record["risk_observed"] = rf.risk_week, rf.observed
        record["quanto_ok"] = np.isfinite(record.fx_vol) & np.isfinite(record.equity_fx)
        record["inputs_ok"] = record.fit_status.eq("ok") & record[
            ["spot_ok", "forwards_ok", "smile_ok", "discount_ok", "quanto_ok"]
        ].all(axis=1)
        frames.append(record.rename_axis("date").reset_index())
    return pd.concat(frames, ignore_index=True).set_index(["date", "name"]).sort_index()


def marginal_model(
    market: MarketHistory,
    fits: dict,
    coverage: pd.DataFrame,
    date: pd.Timestamp,
    name: str,
    maturity: pd.Timestamp,
) -> CorrelatedLocalVolModel:
    check = coverage.loc[(date, name)]
    if not check.inputs_ok:
        raise ValueError(f"Unavailable marginal for {name} on {date}")
    row = market.panel.loc[date]
    levels = np.array([row[name], *(row[f"{name}_{n}_F"] for n in TENORS)])
    days = np.array([0, *TENORS], dtype=float)
    horizon = (maturity - date).days
    if horizon > days[-1]:
        slope = np.log(levels[-1] / levels[-2]) / (days[-1] - days[-2])
        levels = np.r_[levels, levels[-1] * np.exp(slope * (horizon - days[-1]))]
        days = np.r_[days, horizon]
    return CorrelatedLocalVolModel(
        asof=date.date().isoformat(),
        asset_ids=(name,),
        currencies=(CURRENCIES[name],),
        settlement_currency="USD",
        surfaces=(surface(fits[date][name]),),
        curve_times=days / 365,
        forward_levels=levels[:, None],
        correlation=[[1.0]],
        fx_vols=[check.fx_vol],
        equity_fx_correlations=[check.equity_fx],
    )
