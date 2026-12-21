"""Quote and settle one USD vintage of daily-close equity accumulators and decumulators.

For normalized spot X and strike k, each surviving fixing earns y + min(y, 0),
where y is X-k for a buyer and k-X for a seller. The sum divided by the
original fixing count is P&L per dollar of scheduled base spot notional.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.basket.simulation import monitoring_grid, simulate_block
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig

from svm_brc_fits import calibration_key, database, surfaces
from svm_brc_inputs import NAMES, forward_curve, joint_days, load_market, read_panel
from svm_brc_risk import cached_risk


HERE = Path(__file__).resolve().parent
DIRECTIONS = {"accumulator": (1, 1.05), "decumulator": (-1, 0.95)}


def surviving_fixings(levels: np.ndarray, direction: int, barrier: float) -> np.ndarray:
    """An inclusive KO cancels that fixing and all later ones."""
    return np.logical_and.accumulate(direction * (levels - barrier) < 0, axis=-1)


def fixing_pnl(levels: np.ndarray, strike: float, direction: int) -> np.ndarray:
    intrinsic = direction * (levels - strike)
    return intrinsic + np.minimum(intrinsic, 0.0)


def quote(levels: np.ndarray, discount: np.ndarray, direction: int, barrier: float,
          group_ids: np.ndarray) -> tuple[float, float]:
    """Par strike and delta-method sampling error in units of original spot."""
    weights = surviving_fixings(levels, direction, barrier) * discount
    if not np.any(weights):
        raise ValueError("No simulated path has a surviving fixing")

    def path_values(strike: float) -> np.ndarray:
        return (weights * fixing_pnl(levels, strike, direction)).mean(axis=1)

    strike = brentq(lambda k: path_values(k).mean(), levels.min(), levels.max())
    groups = np.bincount(group_ids, weights=path_values(strike)) / np.bincount(group_ids)
    gear = 1 + (direction * (levels - strike) < 0).astype(float)
    strike_se = groups.std(ddof=1) / np.sqrt(len(groups)) / (weights * gear).mean()
    return strike, strike_se


def realized(closes: pd.Series, spot: float, strike: float, direction: int,
             barrier: float) -> dict:
    """Settle native observed closes up to and excluding the first KO."""
    x = closes / spot
    ko_dates = x.index[direction * (x - barrier) >= 0]
    ko = ko_dates[0] if len(ko_dates) else None
    active = x if ko is None else x.loc[x.index < ko]
    if active.isna().any() or (active <= 0).any():
        return {"ko_date": "unresolved", "accrued_fixings": None, "cash_pnl_pct": np.nan}
    return {"ko_date": ko.date().isoformat() if ko is not None else "matured",
            "accrued_fixings": len(active),
            "cash_pnl_pct": 100 * fixing_pnl(active.to_numpy(), strike, direction).sum() / len(x)}


def run_local(cache: Path, issue: str = "2010-10-29", paths: int = 4096,
              seed: int = 481) -> pd.DataFrame:
    """Reuse the dated BRC marginal fits, market curves and equity/FX adjustments."""
    if paths < 4 or paths % 2:
        raise ValueError(f"Need complete antithetic pairs and at least four paths, got {paths}")
    day = pd.Timestamp(issue)
    market = load_market(cache)
    if day not in market.panel.index or day not in market.rolls.array:
        raise ValueError(f"{issue} is not a historical joint month-end issue")
    maturity = market.rolls[day.to_period("M") + 12]
    row = market.panel.loc[day]
    work = HERE / ".svm_work"
    with database(work) as db:
        saved = db.execute("SELECT data FROM fits WHERE key=? AND day=?",
                           (calibration_key(market, 5), issue)).fetchone()
    fits = json.loads(saved[0]) if saved else {}
    if any(fits.get(name, {}).get("status") != "ok" for name in NAMES):
        raise ValueError(f"Missing accepted BRC marginal fits on {issue}")
    risk = cached_risk(market, work)
    corr, fx, eq_fx = risk[max(d for d in risk if d <= day)]
    times, fwds = forward_curve(row, (maturity - day).days)
    model = CorrelatedLocalVolModel(asof=issue, asset_ids=NAMES, currencies=("USD", "EUR", "JPY"),
                                    settlement_currency="USD", surfaces=surfaces(fits),
                                    curve_times=times, forward_levels=fwds, correlation=corr,
                                    fx_vols=fx, equity_fx_correlations=eq_fx)
    if not np.isfinite(row.rate):
        raise ValueError(f"Missing USD rate on {issue}")
    fixings = [dates[(dates > day) & (dates <= maturity)] for dates in
               (market.local[name] for name in NAMES)]
    fixing_times = [(dates - day).days.to_numpy() / 365 for dates in fixings]
    grid = monitoring_grid(model, np.unique(np.concatenate(fixing_times)), steps_per_year=252)
    config = LSVMonteCarloConfig(paths=paths, seed=seed, steps_per_year=252, antithetic=True)
    draws = simulate_block(model, grid, config, block_id=0, size=paths)
    group_ids = draws.provenance["independent_group_ids"]
    joint = joint_days(market.local)
    history = read_panel(cache / "local_closes_lows.csv")
    rows = []
    for i, name in enumerate(NAMES):
        dates = fixings[i]
        # Pay each month's accrued amount on the first joint day on or after its last fixing.
        last = pd.Series(dates, index=dates).groupby(dates.to_period("M")).transform("max")
        payments = joint[joint.searchsorted(last)]
        discount = np.exp(-row.rate * (payments - day).days.to_numpy() / 365)
        levels = draws.assets[:, np.searchsorted(draws.observation_times, fixing_times[i]), i] / model.spots[i]
        closes = history[f"{name}_PX_LAST"].reindex(dates)
        for side, (direction, barrier) in DIRECTIONS.items():
            strike, se = quote(levels, discount, direction, barrier, group_ids)
            rows.append({"issue": issue, "index": name, "side": side, "strike_pct": 100 * strike,
                         "strike_se_bp": 1e4 * se, "scheduled_fixings": len(dates),
                         **realized(closes, model.spots[i], strike, direction, barrier)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=os.environ.get("BRC_BLOOMBERG_CACHE"),
                        required=not os.environ.get("BRC_BLOOMBERG_CACHE"))
    parser.add_argument("--issue", default="2010-10-29")
    parser.add_argument("--paths", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=481)
    args = parser.parse_args()
    print(run_local(args.cache, issue=args.issue, paths=args.paths, seed=args.seed).to_string(index=False))
