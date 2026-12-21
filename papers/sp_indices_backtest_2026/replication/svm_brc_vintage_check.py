"""Reprice the first vintage on a single-contract grid matched to the initial book."""

import json

import numpy as np
import pandas as pd
from stochvolmodels.models.basket import CorrelatedLocalVolModel
from stochvolmodels.models.lsv.simulation import LSVMonteCarloConfig
from stochvolmodels.pricers.barrier_reverse_convertible import BrcConfig, value_brc
from stochvolmodels.products.barrier_reverse_convertible import (
    BrcState,
    BrcTerms,
    Monitoring,
    TouchState,
)

from svm_brc_fits import database, surfaces
from svm_brc_inputs import NAMES, TIERS, forward_curve
from svm_brc_risk import cached_risk


def compare_single_marks(market, work, fit_key, positions, paths, seed):
    if positions.empty:
        return pd.DataFrame()
    issue = positions.issue.min()
    g = positions.loc[
        positions.issue.eq(issue) & positions.label.isin(["medium_70", "maturity_70"])
    ]
    next_roll = market.rolls[market.rolls > pd.Timestamp(issue)].iloc[0]
    eligible = g[g.day.lt(str(next_roll.date())) & g.status.eq("ok")]
    paired = eligible.groupby("day").label.nunique()
    days = paired[paired.eq(2)].index
    if not len(days):
        return pd.DataFrame()
    selected = {days[0], days[len(days) // 2]}
    cfg = BrcConfig(
        mc=LSVMonteCarloConfig(paths=paths, seed=seed, steps_per_year=252),
        groups_per_block=min(paths // 2, 4096),
        keep_groups=True,
    )
    weekly = cached_risk(market, work)
    initial = market.raw.loc[issue, list(NAMES)].to_numpy(float)
    checked = []
    with database(work) as db:
        for day, rows in eligible[eligible.day.isin(selected)].groupby("day"):
            asof = pd.Timestamp(day)
            fixing = pd.Timestamp(rows.fixing.iloc[0])
            payment = pd.Timestamp(rows.payment.iloc[0])
            curves, levels = forward_curve(market.panel.loc[asof], (fixing - asof).days)
            fits = json.loads(
                db.execute(
                    "SELECT data FROM fits WHERE key=? AND day=?", (fit_key, day)
                ).fetchone()[0]
            )
            corr, fx, q = weekly[max(d for d in weekly if d <= asof)]
            model = CorrelatedLocalVolModel(
                asof=day,
                asset_ids=NAMES,
                currencies=("USD", "EUR", "JPY"),
                settlement_currency="USD",
                surfaces=surfaces(fits),
                curve_times=curves,
                forward_levels=levels,
                correlation=corr,
                fx_vols=fx,
                equity_fx_correlations=q,
            )
            for r in rows.itertuples():
                barrier, continuous = TIERS[r.label]
                terms = BrcTerms(
                    asset_ids=NAMES,
                    fixings=initial,
                    barriers=barrier * initial,
                    fixing_time=(fixing - asof).days / 365,
                    payment_time=(payment - asof).days / 365,
                    face=1.0,
                    currency="USD",
                    monitoring=Monitoring.SYNCHRONIZED
                    if continuous
                    else Monitoring.MATURITY,
                )
                value = value_brc(
                    terms,
                    BrcState(asof=day, touch=TouchState(r.touch)),
                    model,
                    coupon=r.coupon,
                    discount_factor=r.discount,
                    discount_currency="USD",
                    config=cfg,
                )
                error = value.value - r.contractual_pv
                if value.status != r.status or not np.isclose(
                    error, 0.0, rtol=0.0, atol=2e-12
                ):
                    raise ArithmeticError(
                        f"Standalone fixed coupon mark differs from the book on {day} {r.label}"
                    )
                checked.append(
                    dict(
                        issue=issue,
                        day=day,
                        label=r.label,
                        locked_coupon=r.coupon,
                        single_contractual=value.value,
                        batch_contractual=r.contractual_pv,
                        difference_bp=1e4 * error,
                        status=value.status,
                    )
                )
    return pd.DataFrame(checked)
