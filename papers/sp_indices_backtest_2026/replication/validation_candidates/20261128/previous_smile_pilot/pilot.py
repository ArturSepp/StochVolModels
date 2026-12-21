"""Walk-forward NKY six-month volatility estimates from the frozen joint-day archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STRIKES = (80, 90, 100, 110, 120)
FIRST_DUPLICATE = pd.Timestamp("2014-04-11")
MODEL_MIN = 126


def load_inputs(paper):
    rep = paper / "replication"
    coverage = pd.read_csv(rep / "svm_results/coverage.csv", index_col="day", parse_dates=True)
    audit = pd.read_parquet(
        rep / "validation_candidates/20261127/stage2/20261127_provenance_v1/raw_classifications.parquet"
    )
    archived = audit.loc[audit.source.eq("archive_180d")].copy()
    archived["day"] = pd.to_datetime(archived.observation_date)
    y = archived.pivot(index="day", columns="strike", values="raw_iv_pct").loc[coverage.index, list(STRIKES)]
    flags = archived.loc[archived.strike.eq(100)].set_index("day").loc[coverage.index]
    duplicate = flags.equal_90.eq(True) | flags.equal_360.eq(True)
    good = (flags.equal_90.eq(False) & flags.equal_360.eq(False)
            & flags.shape_violation.eq(False) & flags.positive_atm_below_5.eq(False)
            & coverage.NKY_fit.eq("ok") & y.gt(0).all(axis=1))
    foreign = ["SPX_180_100", "SX5E_180_100"]
    market = pd.read_csv(rep / ".market_cache/market.csv", usecols=["date", "NKY", *foreign],
                         parse_dates=["date"], index_col="date").sort_index()
    spot_returns = np.log(market.NKY.dropna()).diff()
    x = pd.DataFrame(index=coverage.index)
    for window in (21, 63):
        x[f"nky_rv{window}"] = spot_returns.rolling(window).std() * np.sqrt(252) * 100
    # Only earlier joint-session foreign closes are observable at the Tokyo close.
    x[foreign] = market[foreign].reindex(coverage.index).ffill(limit=1).shift()
    return y, np.log(x.where(x.gt(0))), good, duplicate


def estimate(x, y, anchors, targets):
    """Fit all five log IVs to prior observed anchors only, with fixed ridge shrinkage."""
    train = anchors.intersection(x.dropna().index)
    if len(train) < MODEL_MIN:
        raise ValueError("Too few prior complete anchors")
    if train.max() >= targets.min() or anchors.max() >= targets.min():
        raise ValueError("Forecast origin must precede every target")
    hist = x.loc[train]
    scale = hist.std(ddof=0)
    standardized = (hist - hist.mean()) / scale
    log_iv = np.log(y.loc[train])
    gram = standardized.T @ standardized + np.eye(x.shape[1]) * (0.05 * len(hist))
    beta = np.linalg.solve(gram, standardized.T @ (log_iv - log_iv.mean()))
    fitted = ((x.loc[targets] - hist.mean()) / scale).to_numpy() @ beta + log_iv.mean().to_numpy()
    return pd.DataFrame(np.exp(fitted), index=targets, columns=y.columns)


def run(paper, output):
    y, x, good, duplicate = load_inputs(paper)
    dates = y.index
    anchors = dates[good]
    latest = pd.Series(anchors, index=anchors).reindex(dates).ffill().shift()
    ages = (dates.to_series() - latest).dt.days

    # Each candidate estimate uses archive inputs that passed screening through its anchor.
    # A synthetic observation can never reset either the age or the training history.
    candidates = pd.DataFrame({"anchor_date": latest[duplicate], "anchor_age_days": ages[duplicate]})
    candidates["quote_status"] = "estimated_unverified"
    candidates["method"] = "market_model"
    candidates.loc[candidates.anchor_age_days.le(5), "method"] = "carry"
    for anchor, rows in candidates.groupby("anchor_date"):
        targets = rows.index
        model = estimate(x, y, anchors[anchors <= anchor], targets)
        for strike in STRIKES:
            candidates.loc[targets, f"iv_{strike}_pct"] = np.where(
                rows.method.eq("carry"), y.at[anchor, strike], model[strike]
            )
    if candidates.isna().any().any() or not candidates.filter(like="iv_").gt(0).all().all():
        raise ValueError("Unpopulated candidate quote")

    validations = []

    def hold_out(group, targets):
        prior = anchors[anchors < targets[0]]
        fitted = estimate(x, y, prior, targets)
        for day in targets:
            for k in STRIKES:
                validations.append((group, targets[0], day, prior[-1], (day - prior[-1]).days,
                                    k, y.at[day, k], y.at[prior[-1], k], fitted.at[day, k]))

    # Mask 20 successive joint sessions per fold. Skip missing/flagged targets for scoring.
    # No quote inside the block feeds back into either forecast, even across skipped dates.
    early = dates[dates < FIRST_DUPLICATE]
    for start in range(130, len(early) - 19, 20):
        block = early[start:start + 20]
        targets = block[good.loc[block]]
        if len(targets):
            hold_out("pre_2014_masked_blocks", targets)
    # Score isolated resumption days and the whole final recovery without refitting inside it.
    recoveries = anchors[(anchors.to_series().diff().dt.days > 365).to_numpy()]
    for day in recoveries:
        targets = anchors[(anchors >= day) & (anchors <= day + pd.Timedelta(days=90))]
        hold_out("resumption_" + str(day.date()), targets)
    scores = pd.DataFrame(validations, columns=("sample", "fold_start", "day", "anchor_date", "age_days",
                                                "strike", "observed", "carry", "market_model"))
    if scores.duplicated(["sample", "day", "strike"]).any() or scores.isna().any().any():
        raise ValueError("Duplicate or missing evaluation observation")
    metrics = []
    for sample, all_rows in scores.groupby("sample", sort=False):
        for horizon, rows in [("all", all_rows), ("up_to_5_calendar_days", all_rows[all_rows.age_days <= 5])]:
            if rows.empty:
                continue
            for nodes, subset in [("ATM", rows[rows.strike.eq(100)]), ("five_strikes", rows)]:
                for method in ("carry", "market_model"):
                    errors = (subset[method] - subset.observed).abs()
                    metrics.append((sample, horizon, nodes, method, subset.fold_start.nunique(),
                                    subset.day.nunique(), errors.mean(), errors.median(), errors.quantile(0.9)))
    summary = pd.DataFrame(metrics, columns=["sample", "horizon", "nodes", "method", "folds", "days",
                                             "mae_vol_points", "median_abs_error", "p90_abs_error"])
    output.mkdir(exist_ok=False, parents=True)
    candidates.to_csv(output / "duplicate_day_estimates.csv", index_label="day", float_format="%.6f")
    scores.to_csv(output / "held_out_predictions.csv", index=False, float_format="%.6f")
    summary.to_csv(output / "held_out_errors.csv", index=False, float_format="%.6f")
    print(f"{len(dates)} joint sessions, {len(anchors)} screened anchors, {len(candidates)} duplicated smiles")
    print(candidates.method.value_counts().to_string())
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new candidate directory")
    args = parser.parse_args()
    run(args.paper, args.output)
