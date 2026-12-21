"""Compare the unfilled Stage 1 sample, archived controls and the independent JPX source.

Run with the StochVolModels interpreter from the paper folder, passing the raw
Bloomberg run, JPX exchange files, JPX parity diagnostics and archived SPX panel.
Writes only into a new derived directory. No source substitution or pricing.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


STRIKES = (80, 90, 100, 110, 120)
NAMES = ("NKY", "SPX", "SX5E")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Source digest differs for {path}")
    return path


def sources(raw, log):
    fields = {f["fieldInfo"]["mnemonic"]: (f["id"], f["fieldInfo"])
              for msg in read_json(raw / "field_metadata.json")["responses"]
              for f in msg.get("fieldData", []) if "fieldInfo" in f}
    records = []
    for field, (identifier, info) in fields.items():
        target = log["fixed_fields"].get(field, {})
        if target:
            mapping = dict(source_family="Listed Implied Volatility Engine (LIVE), end of day",
                           quantity="annualized volatility in percentage points",
                           model_use="spot-strike volatility; divide by 100 once",
                           tenor_evidence="vendor fixed-month label; dated expiry and cutoff unverified")
        elif field in ("IVOL_MONEYNESS", "IVOL_IMPLIED_FORWARD"):
            mapping = dict(source_family="generic maturity override",
                           quantity="IV percent" if field == "IVOL_MONEYNESS" else "native index points",
                           model_use="five 180D smile nodes" if field == "IVOL_MONEYNESS" else "native 180D forward",
                           tenor_evidence="frozen request specified MATURITY_180D; realized tenor unverified")
        else:
            mapping = dict(source_family="reference, override or diagnostic", quantity="see vendor definition",
                           model_use="reference and convention evidence", tenor_evidence="see vendor definition")
        records.append(dict(field=field, vendor_id=identifier, description=info["description"],
                            documentation=info.get("documentation"), **target, **mapping))
    return fields, pd.DataFrame(records)


def request_evidence(raw, log):
    quotes, status = {}, {}
    for item in log["requests"]:
        family = item["family"]
        for day in pd.date_range(item["start"], item["end"]):
            status[day.strftime("%Y-%m-%d"), family] = item["status"]
        if item["status"] == "returned":
            path = verified(raw / item["file"], item["sha256"])
            data = pd.read_csv(path, header=[0, 1], index_col=0)
            for (ticker, field), column in data.items():
                for date, value in column.dropna().items():
                    quotes[str(date), ticker, field] = float(value)
    return quotes, status


def exception_register(market, calendar, log, fields, quotes, status):
    mapping = {(d["archive_days"], d["strike"]): field for field, d in log["fixed_fields"].items()}
    rows = []
    for date in calendar:
        snapshot = market.loc[date]
        request = status.get((date, "fixed"), "outside_bounded_sample")
        for name in NAMES:
            for strike in STRIKES:
                row = dict(date=date, name=name, strike_pct=strike, history_request=request,
                           source="Bloomberg Desktop BDH", fixed_6m_field=mapping[180, strike],
                           fixed_6m_id=fields[mapping[180, strike]][0])
                for days, months in ((90, 3), (180, 6), (360, 12)):
                    row[f"archive_{days}d_pct"] = snapshot[f"{name}_{days}_{strike}"]
                    row[f"fixed_{months}m_pct"] = quotes.get((date, name + " Index", mapping[days, strike]))
                row["archive_180d_forward"] = snapshot[f"{name}_180_F"]
                row["queried_180d_forward"] = quotes.get((date, name + " Index", "IVOL_IMPLIED_FORWARD"))
                row["calendar_6m_unadjusted_days"] = (
                    (pd.Timestamp(date) + pd.DateOffset(months=6)) - pd.Timestamp(date)).days
                fixed = row["fixed_6m_pct"]
                row["fixed_minus_180d_vol_points"] = (
                    fixed - row["archive_180d_pct"] if fixed is not None else None)
                row["classification"] = "unavailable"
                row["reason"] = ("dated expiry and independent forward unverified" if fixed is not None
                                 else "no field observation returned" if request == "returned" else request)
                rows.append(row)
    return pd.DataFrame(rows)


def regional_controls(regional, market):
    manifest = read_json(regional / "conventions_manifest.json")
    pieces = []
    for file, expected in manifest["files"].items():
        if not file.startswith(("nky_tenor_", "sx5e_tenor_")):
            continue
        name, _, _, strike = Path(file).stem.split("_")
        data = pd.read_csv(verified(regional / file, expected), index_col="date")
        explicit = next(c for c in data if c.startswith("12MTH_"))
        data = data.rename(columns={"IVOL_MONEYNESS": "sibling_360d_pct", explicit: "fixed_12m_pct"})
        data["name"], data["strike_pct"], data["source_file"] = name.upper(), int(strike), file
        for days in (90, 180, 360):
            data[f"paper_{days}d_pct"] = market[f"{name.upper()}_{days}_{strike}"].reindex(data.index)
        data["fixed_minus_paper_180d_vol_points"] = data.fixed_12m_pct - data.paper_180d_pct
        data["fixed_minus_paper_360d_vol_points"] = data.fixed_12m_pct - data.paper_360d_pct
        data["fixed_field"] = explicit
        pieces.append(data.reset_index())
    return pd.concat(pieces, ignore_index=True)


def interpolate_variance(strikes, iv, target):
    good = np.isfinite(iv) & (iv > 0)
    x, v = strikes[good], iv[good]
    order = np.argsort(x)
    if len(x) == 0 or target < x.min() or target > x.max():
        return np.nan
    return np.interp(np.log(target), np.log(x[order]), v[order] ** 2)


def jpx_evidence(jpx_raw, jpx_panel, dates, market):
    """Use the two observed SQ expiries bracketing each horizon, without extrapolation."""
    vendor = read_json(jpx_raw.parent / "availability.json")
    hashes = {item["date"]: item["product_sha256"] for item in vendor["downloads"] if item["status"] == 200}
    fits = pd.read_parquet(jpx_panel / "forward_diagnostics.parquet")
    fields = ["month", "strike", "put_close", "put_theory", "put_iv",
              "call_close", "call_theory", "call_iv", "spot"]
    rows = []
    for date in sorted(set(dates) & hashes.keys()):
        basename = date.replace("-", "") + ".csv"
        file = verified(jpx_raw / basename, hashes[date])
        data = pd.read_csv(file, header=None, usecols=[2, 3, 6, 8, 9, 11, 13, 14, 15],
                           names=fields, encoding="cp932")
        fit = fits.loc[fits.session.eq(date)].sort_values("sq_date").copy()
        # The sources timestamp publication at 16:45 JST and SQ at 09:00 JST.
        fit["days"] = fit.calendar_dte - 7.75 / 24
        spot = market.at[date, "NKY"]
        if data.spot.nunique() != 1 or abs(float(data.spot.iloc[0]) - spot) > 0.005:
            raise ValueError(f"Cash close mismatch on {date}")
        six_month_days = ((pd.Timestamp(date) + pd.DateOffset(months=6)) - pd.Timestamp(date)).days
        for horizon, days in (("180d", 180), ("6m_unadjusted", six_month_days)):
            before = fit[fit.days <= days].tail(1)
            after = fit[fit.days >= days].head(1)
            if before.empty or after.empty:
                continue
            lo, hi = before.iloc[0], after.iloc[0]
            w = 0.0 if lo.days == hi.days else (days - lo.days) / (hi.days - lo.days)
            expiries = [pd.Timestamp(s.sq_date) for s in (lo, hi)]
            slices = [data[data.month == int(e.strftime("%Y%m"))] for e in expiries]
            if any(frame.empty for frame in slices):
                raise ValueError(f"Missing native expiry on {date}")
            fair_fwd = np.nan
            if lo.forward_passed_checks and hi.forward_passed_checks:
                fair_fwd = np.exp((1-w)*np.log(lo.theory_forward) + w*np.log(hi.theory_forward))
            # Independently derive a diagnostic forward from simultaneous theoretical premiums.
            ols = []
            for frame in slices:
                pairs = frame[(abs(np.log(frame.strike / spot)) <= .08)
                              & (frame.call_theory > 0) & (frame.put_theory > 0)]
                slope, intercept = np.polyfit(pairs.strike, pairs.call_theory - pairs.put_theory, 1)
                ols.append(-intercept/slope)
            for strike in STRIKES:
                wing = "put_iv" if strike < 100 else "call_iv"
                var = [interpolate_variance(frame.strike.to_numpy(), frame[wing].to_numpy(),
                                            strike / 100 * spot) for frame in slices]
                iv_pct = 100 * np.sqrt(((1-w)*lo.days*var[0] + w*hi.days*var[1]) / days)
                rows.append(dict(date=date, strike_pct=strike, horizon=horizon, target_days=days,
                                 expiry_low=expiries[0].date(), expiry_high=expiries[1].date(),
                                 dte_low=lo.days, dte_high=hi.days, weight_high=w, spot=spot,
                                 jpx_settlement_iv_pct=iv_pct, archive_180d_pct=market.at[date,f"NKY_180_{strike}"],
                                 jpx_theoretical_forward=fair_fwd, jpx_ols_forward=np.exp(
                                     (1-w)*np.log(ols[0]) + w*np.log(ols[1])),
                                 archive_180d_forward=market.at[date,"NKY_180_F"],
                                 close_pairs_low=int(lo.near_pairs_close), close_pairs_high=int(hi.near_pairs_close),
                                 close_forward_low=lo.close_forward, close_forward_high=hi.close_forward,
                                 source_file=basename, product_sha256=hashes[date]))
    return pd.DataFrame(rows)


def run(args):
    rep, raw, out = args.paper / "replication", args.raw, args.output
    log = read_json(raw / "request_log.json")
    if "finished_utc" not in log:
        raise ValueError("The field collector has not finished")
    market_path = verified(rep / ".market_cache/market.csv",
                           read_json(rep / "svm_results/run_manifest.json")["market_sha256"])
    market = pd.read_csv(market_path, index_col="date")
    calendar = pd.read_csv(rep / "svm_results/coverage.csv", usecols=["day"]).day.tolist()
    fields, definitions = sources(raw, log)
    quotes, status = request_evidence(raw, log)
    register = exception_register(market, calendar, log, fields, quotes, status)
    sample = register[register.history_request.ne("outside_bounded_sample")]
    regional = rep.resolve().parent.parent / "risk_premia_gmm/agents/regional_equities_20261119/conventions"
    controls = regional_controls(regional, market)
    spx = pd.read_csv(args.spx, index_col="date")
    spx_check = sample.loc[sample.name.eq("SPX"), ["date", "strike_pct", "archive_180d_pct"]].copy()
    spx_check["cached_spx_6m_pct"] = [
        100 * spx.at[date, f"6m{strike:.1f}"] if date in spx.index else None
        for date, strike in zip(spx_check.date, spx_check.strike_pct)]
    spx_check["cached_minus_archive_vol_points"] = spx_check.cached_spx_6m_pct - spx_check.archive_180d_pct
    jpx = jpx_evidence(args.jpx_raw, args.jpx_panel, sample.date.unique(), market)
    decisions = register.groupby(["name", "history_request", "classification"]).size().unstack(fill_value=0)
    decisions = decisions.reindex(columns=["confirmed", "conflicting", "unavailable"], fill_value=0)
    out.mkdir(parents=True, exist_ok=False)
    for filename, frame in (("field_dictionary", definitions), ("exceptions", register),
                            ("bounded_sample", sample), ("archived_12m_controls", controls),
                            ("archived_spx_6m_control", spx_check), ("jpx_expiry_checks", jpx),
                            ("coverage", decisions.reset_index())):
        frame.to_csv(out / (filename + ".csv"), index=False)
    input_files = [market_path, rep / "svm_results/coverage.csv", raw / "request_log.json",
                   raw / "field_metadata.json", regional / "conventions_manifest.json", args.spx,
                   args.jpx_raw.parent / "availability.json", args.jpx_panel / "forward_diagnostics.parquet",
                   args.jpx_panel / "manifest.json", args.jpx_panel / "coverage_audit.json"]
    summary = dict(input_sha256={str(f.resolve()): sha(f) for f in input_files},
                   outputs={p.name: sha(p) for p in sorted(out.glob("*.csv"))}, code_sha256=sha(Path(__file__)),
                   raw_stage1_six_month_quotes=int(sample.fixed_6m_pct.count()),
                   nky_sample_dates=int(sample.date.nunique()), nky_history_dates=len(calendar),
                   jpx_sample_dates=int(jpx.date.nunique()),
                   qualified_nky_dates=int(register[register.name.eq("NKY")].groupby("date")
                                           .classification.apply(lambda c: c.eq("confirmed").all()).sum()),
                   qualification_status="no dated fixed-field/forward equivalence established")
    (out / "comparison_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("input_sha256","outputs")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=Path.cwd())
    for argument in ("raw", "output", "jpx-raw", "jpx-panel", "spx"):
        parser.add_argument("--" + argument, type=Path, required=True)
    run(parser.parse_args())
