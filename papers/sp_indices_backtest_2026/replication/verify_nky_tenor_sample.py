"""Independently verify the 27 November limited-access Stage 1 evidence from raw records."""
import argparse
import csv
import hashlib
import json
from bisect import bisect_left
from collections import Counter
from datetime import date
from math import isclose, log, sqrt
from pathlib import Path

import pandas as pd


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_history(rep, raw, out):
    logbook = json.loads((raw / "request_log.json").read_text())
    manifest = json.loads((out / "comparison_manifest.json").read_text())
    for field in ("input_sha256", "outputs"):
        for name, expected in manifest[field].items():
            path = Path(name) if field == "input_sha256" else out / name
            check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, str(path))
    fixed = [r for r in logbook["requests"] if r["family"] == "fixed"]
    attempted = [r for r in fixed if "sent_utc" in r]
    # This verifier describes the archived, denied run. A later successful
    # collection requires a review of dated expiries and native-close evidence.
    check(len(attempted) == 1 and 'WORKFLOW_REVIEW_NEEDED' in attempted[0]["reason"], "Denied request")
    check(all(r["status"] == "not_requested_after_denial" for r in fixed if r not in attempted),
          "Unattempted windows")
    check(not list(raw.glob("*.csv")), "Unexpected raw prices; review the new evidence")
    days = [r["day"] for r in records(rep / "svm_results/coverage.csv")]
    archive = {r["date"]: r for r in records(rep / ".market_cache/market.csv")}
    exceptions = records(out / "exceptions.csv")
    keys, sample_count = set(), Counter()
    for row in exceptions:
        day, name, strike = row["date"], row["name"], row["strike_pct"]
        key = (day, name, strike)
        check(key not in keys, f"Duplicate {key}")
        keys.add(key)
        expected_request = next((r["status"] for r in fixed if r["start"] <= day <= r["end"]),
                                "outside_bounded_sample")
        check(row["history_request"] == expected_request and row["reason"] == expected_request, str(key))
        check(row["classification"] == "unavailable" and not row["fixed_6m_pct"], str(key))
        for tenor in (90, 180, 360):
            original = archive[day][f"{name}_{tenor}_{strike}"]
            saved = row[f"archive_{tenor}d_pct"]
            check((not original and not saved) or (original and saved and float(original) == float(saved)),
                  f"Raw archive comparison {key} {tenor}")
        if expected_request != "outside_bounded_sample":
            sample_count[name] += 1
    universe = {(d,n,str(s)) for d in days for n in ("NKY","SPX","SX5E") for s in (80,90,100,110,120)}
    check(keys == universe and sum(sample_count.values()) == len(records(out / "bounded_sample.csv")),
          "Coverage universe")
    for row in records(out / "archived_12m_controls.csv"):
        directory = rep.resolve().parent.parent / "risk_premia_gmm/agents/regional_equities_20261119/conventions"
        source = next(v for v in records(directory / row["source_file"]) if v["date"] == row["date"])
        calc = float(source[row["fixed_field"]]) - float(archive[row["date"]][
            f"{row['name']}_360_{row['strike_pct']}"])
        check(isclose(calc, float(row["fixed_minus_paper_360d_vol_points"]), abs_tol=1e-12),
              "Fixed 12M control")
    return {"full_strike_dates":len(keys), "bounded_strike_dates":dict(sample_count),
            "six_month_field_observations":0, "confirmed":0, "conflicting":0, "unavailable":len(keys)}


def check_exchange(raw, out):
    """Recompute variance by scalar bracketing on raw JPX rows and official SQ dates."""
    data = records(out / "jpx_expiry_checks.csv")
    expiries = {}
    for year in (2026, 2027):
        frame = pd.read_excel(raw / f"expiry_{year}.xlsx", header=None)
        for _, r in frame[frame.iloc[:,1].eq("日経225オプション")].iterrows():
            expiries[pd.Timestamp(r.iloc[2]).strftime("%Y%m")] = pd.Timestamp(r.iloc[6]).date()
    maximum = 0
    for day in sorted({r["date"] for r in data}):
        with (raw / (day.replace("-","") + ".csv")).open(newline="", encoding="cp932") as f:
            lines = list(csv.reader(f))
        chain = {}
        for line in lines:
            expiry = expiries.get(line[2].strip())
            if expiry:
                chain.setdefault(expiry, []).append(line)
        asof = date.fromisoformat(day)
        native = sorted(e for e in chain if e > asof)
        for observation in (r for r in data if r["date"] == day):
            days = int(observation["target_days"])
            horizon = (pd.Timestamp(day) + pd.DateOffset(months=6) - pd.Timestamp(day)).days
            check(days == (180 if observation["horizon"] == "180d" else horizon), "Horizon")
            dte = [(e - asof).days - 7.75/24 for e in native]
            high = bisect_left(dte, days)
            low = high - 1
            check(native[low].isoformat() == observation["expiry_low"]
                  and native[high].isoformat() == observation["expiry_high"], "Native expiries")
            strike_pct = int(observation["strike_pct"])
            k = float(lines[0][15]) * strike_pct/100
            variance = []
            for index in (low, high):
                col = 9 if strike_pct < 100 else 14
                points = sorted((float(v[3]), float(v[col])) for v in chain[native[index]] if float(v[col])>0)
                x = [s for s, _ in points]
                upper = bisect_left(x, k)
                if x[upper] == k:
                    vol2 = points[upper][1]**2
                else:
                    lower = upper-1
                    weight = log(k/x[lower])/log(x[upper]/x[lower])
                    vol2 = points[lower][1]**2 + weight*(points[upper][1]**2-points[lower][1]**2)
                variance.append(vol2*dte[index])
            t = (days-dte[low])/(dte[high]-dte[low])
            calculated = 100*sqrt((variance[0]+(variance[1]-variance[0])*t)/days)
            maximum = max(maximum, abs(calculated-float(observation["jpx_settlement_iv_pct"])))
    check(len(data)>0 and maximum<1e-9, "JPX independent variance calculation")
    return {"jpx_horizon_strikes":len(data),"jpx_max_abs_vol_point_difference":maximum}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("paper","raw","derived","jpx-raw"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    evidence = check_history(args.paper/"replication", args.raw, args.derived)
    evidence.update(check_exchange(args.jpx_raw, args.derived))
    print(json.dumps(evidence,indent=2))
