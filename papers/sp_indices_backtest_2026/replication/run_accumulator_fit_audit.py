"""Measure issue-date eligibility and one-quote IV distances to static call-price bounds.

Distances are conditional on holding the neighboring quoted call prices fixed. Results are
diagnostics for accepted/rejected market snapshots and do not change the frozen fits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from svm_brc_inputs import NAMES, STRIKES, load_market

HERE = Path(__file__).resolve().parent
TENOR = 180 / 365
TOL = 1e-10


def black_call(k: float | np.ndarray, vol: float | np.ndarray) -> float | np.ndarray:
    total = vol * np.sqrt(TENOR)
    d1 = -np.log(k) / total + 0.5 * total
    return ndtr(d1) - k * ndtr(d1 - total)


def boundary_move(k: float, vol: float, target: float) -> float:
    if target <= max(1.0 - k, 0.0):
        return -10000 * vol if np.isclose(target, max(1.0 - k, 0.0), atol=1e-14, rtol=0) else np.nan
    if not target < 1:
        return np.nan
    root = brentq(lambda v: black_call(k, v) - target, 1e-10, 20, xtol=1e-13)
    return 10000 * (root - vol)


def audit(cache: Path, output: Path | None) -> None:
    results = HERE / "svm_results"
    dates = pd.read_csv(results / "coverage.csv", parse_dates=["day"]).set_index("day")
    issues = pd.read_csv(results / "issuance_coupons.csv", parse_dates=["day"])
    issued = issues.loc[issues.label.eq("medium_70")].set_index("day").issued
    fits = dates[[f"{name}_fit" for name in NAMES]].eq("ok")
    print("Accepted marginal fits and joint eligibility, on scheduled BRC issue dates")
    by_issue = fits.loc[issued.index].copy()
    by_issue["all_fit"] = by_issue.all(axis=1)
    by_issue["BRC_funded"] = issued
    print(by_issue.sum().to_string(), "of", len(issued))
    by_day = pd.DataFrame({"sessions": 1, "NKY_ok": fits.NKY_fit.astype(int)}, index=fits.index)
    years = by_day.groupby(by_day.index.year).sum()
    years["scheduled"] = issued.groupby(issued.index.year).size()
    years["funded"] = issued.groupby(issued.index.year).sum()
    print(years.to_string())
    print("Full sample", by_day.sum().to_dict(), fits.sum().to_dict())

    failed = pd.read_csv(results / "failed_fits.csv", parse_dates=["day"])
    rejected = failed[failed.name.eq("NKY") & failed.diagnostic.str.startswith("input call arbitrage", na=False)]
    market = load_market(cache)
    manifest = json.loads((results / "run_manifest.json").read_text())
    if market.cache_hash != manifest["market_sha256"]:
        raise ValueError("Market history differs from frozen input")
    rows = []
    for item in rejected.itertuples():
        row = market.panel.loc[item.day]
        k = np.asarray(STRIKES) * row.NKY / (100 * row.NKY_180_F)
        vol = row[[f"NKY_180_{i}" for i in STRIKES]].to_numpy(dtype=float) / 100
        prices = black_call(k, vol)
        slopes = np.diff(prices) / np.diff(k)
        failed_rules = set()

        def record(rule: str, anchor: int, price: float, strikes: tuple) -> None:
            failed_rules.add(rule)
            source = market.sources.at[item.day, f"NKY_180_{STRIKES[anchor]}"]
            rows.append(dict(day=item.day.date(), rule=rule, strikes="/".join(map(str, strikes)),
                             adjusted_strike=STRIKES[anchor], quote_source_day=source.date(),
                             quote_age_days=(item.day - source).days, normalized_price_move=price-prices[anchor],
                             signed_iv_move_bp=boundary_move(k[anchor], vol[anchor], price)))

        for j, slope in enumerate(slopes):
            if slope > TOL or slope < -1-TOL:
                target = prices[j] if slope > 0 else prices[j] - (k[j+1] - k[j])
                record("vertical_spread", j+1, target, STRIKES[j:j+2])
        for j in np.flatnonzero(np.diff(slopes) < -TOL) + 1:
            target = np.interp(k[j], k[[j-1, j+1]], prices[[j-1, j+1]])
            record("convexity", j, target, STRIKES[j-1:j+2])
        logged = {rule for rule in ("vertical_spread", "convexity") if rule in item.diagnostic}
        if logged != failed_rules:
            raise ValueError(f"Reconstructed flags differ on {item.day.date()}")
    detail = pd.DataFrame(rows)
    print("Reconstructed rejection days by rule", detail.groupby("rule").day.nunique().to_dict())
    print("Static rejects", len(rejected), "days. Absolute single-quote moves in IV bp:")
    for key, group in detail.groupby(["rule", "strikes"]):
        move = group.signed_iv_move_bp.abs()
        print(key, "conditions", len(group), "days", group.day.nunique(), "finite", move.count(),
              "min/median/q90/max", move.quantile([0, .5, .9, 1]).round(2).to_list())
    maxima = detail.signed_iv_move_bp.abs().groupby(detail.day).max()
    print("Daily maximum absolute move: median/q90/max", maxima.quantile([.5,.9,1]).round(2).to_list(),
          "days over 1/10/50 bp", [int((maxima > threshold).sum()) for threshold in (1,10,50)])
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        detail.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional per-violation diagnostic CSV")
    args = parser.parse_args()
    audit(args.cache, args.output)
