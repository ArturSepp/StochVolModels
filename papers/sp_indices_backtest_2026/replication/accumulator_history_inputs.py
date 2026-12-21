"""Read the frozen market, verified fits and issue calendar for the accumulator history."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from accumulator_events import make_schedule
from accumulator_inputs import load_archive
from run_accumulator_events import HERE
from svm_brc_inputs import NAMES, file_hash, joint_days, load_market, read_panel
from stochvolmodels.products.accumulator import AccumulatorDirection


@dataclass
class HistoryInputs:
    market: object
    fits: dict
    coverage: pd.DataFrame
    closes: pd.DataFrame
    joint: pd.DatetimeIndex
    dates: pd.DatetimeIndex
    rolls: pd.DatetimeIndex
    identity: dict

    def schedule(self, day, name):
        maturity = self.market.rolls[day.to_period("M") + 12]
        return make_schedule(day, maturity, self.market.local[name], self.joint)


def load_inputs(cache: Path, source: Path, wheel: Path, end=None):
    market = load_market(cache, carry_days=5)
    frozen, fits, identity = load_archive(source, market, cache, wheel)
    pilot = HERE / "accumulator_stage4"
    prior = json.loads((pilot / "run_manifest.json").read_text())
    for k in (
        "source_manifest_sha256",
        "fit_rows_sha256",
        "market_sha256",
        "closes_sha256",
        "fit_key",
    ):
        if prior[k] != identity[k]:
            raise ValueError(f"Stage 4 provenance differs at {k}")
    if prior["fresh_fit_names"]:
        raise ValueError("This history requires the archived marginal specification")
    for name in ("fit_validation.csv", "input_coverage.csv", "issues.csv"):
        if file_hash(pilot / name) != prior["outputs"][name]:
            raise ValueError(f"Changed Stage 4 evidence: {name}")
    if not pd.read_csv(pilot / "fit_validation.csv").matches.all():
        raise ValueError("Stage 4 marginal validation failed")
    cutoff = pd.Timestamp(end or frozen["asof_end"])
    if (
        not pd.Timestamp(frozen["first_eligible_issue"])
        <= cutoff
        <= pd.Timestamp(frozen["asof_end"])
    ):
        raise ValueError("Cutoff outside the frozen sample")
    dates = market.panel.loc[frozen["first_eligible_issue"] : cutoff].index
    cov = pd.read_csv(pilot / "input_coverage.csv", parse_dates=["date", "risk_week"]).set_index(
        ["date", "name"]
    )
    return HistoryInputs(
        market,
        fits,
        cov,
        read_panel(cache / "local_closes_lows.csv"),
        joint_days(market.local),
        dates,
        dates[dates.isin(market.rolls)],
        dict(**identity, stage4_manifest_sha256=file_hash(pilot / "run_manifest.json")),
    )


def workload(inputs: HistoryInputs):
    """Count stochastic marks before strike solving. Native stopping is independent of strike."""
    rows = []
    for issue in inputs.rolls:
        for name in NAMES:
            if not inputs.coverage.at[(issue, name), "inputs_ok"]:
                continue
            schedule = inputs.schedule(issue, name)
            spot = inputs.market.panel.at[issue, name]
            close = inputs.closes[name + "_PX_LAST"].reindex(schedule.fixings).to_numpy()
            for side in AccumulatorDirection:
                early = (
                    (close >= 1.05 * spot)
                    if side == AccumulatorDirection.ACCUMULATOR
                    else (close <= 0.95 * spot)
                )
                missing = ~np.isfinite(close) | (close <= 0)
                stop = np.flatnonzero(early | missing)
                last = schedule.fixings[stop[0]] if len(stop) else schedule.fixings[-1]
                dates = inputs.dates[(inputs.dates > issue) & (inputs.dates < last)]
                ok = inputs.coverage.xs(name, level="name").inputs_ok.reindex(dates).to_numpy()
                remaining = len(schedule.fixings) - schedule.fixings.searchsorted(
                    dates[ok], side="right"
                )
                rows.append(
                    dict(
                        issue=issue,
                        name=name,
                        side=side.value,
                        scheduled=len(schedule.fixings),
                        marks=len(remaining),
                        fixings=int(remaining.sum()),
                        missing_market=int((~ok).sum()),
                    )
                )
    return pd.DataFrame(rows)
