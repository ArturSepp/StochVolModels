"""Self-financing monthly BRC sleeves with original-coupon reporting attribution."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from svm_brc_inputs import TIERS
from funded_accounts import annual_slot, consecutive_returns, initial_accounts


@dataclass(frozen=True)
class Holding:
    issue: str
    fixing: str
    payment: str
    units: float
    coupon: float
    initial_redemption: float


def issue_coupon(redemption, discount):
    return (1.0 - redemption) / discount


def reporting_mark(holding, day, redemption, discount):
    start, pay = pd.Timestamp(holding.issue), pd.Timestamp(holding.payment)
    accrual = np.clip((pd.Timestamp(day) - start).days / (pay - start).days, 0.0, 1.0)
    coupon = holding.coupon * accrual
    reference = (1.0 - accrual) * holding.initial_redemption + accrual
    redemption_pnl = redemption - reference
    return {
        "value": 1.0 + coupon + redemption_pnl,
        "coupon": coupon,
        "redemption_pnl": redemption_pnl,
        "contractual": redemption + discount * holding.coupon,
    }


def portfolio_se(cov, exposure):
    if not cov:
        return 0.0
    weights = np.array([exposure.get(issue, 0.0) for issue in cov["issues"]])
    variance = float(weights @ np.asarray(cov["matrix"]) @ weights)
    return np.sqrt(max(0.0, variance))


class Sleeve:
    """One independent USD 100 portfolio with twelve month-of-year cash accounts."""

    def __init__(self, label):
        self.label = label
        self.cash = initial_accounts()
        self.holdings = {}
        self.paid_coupon = 0.0
        self.paid_redemption = 0.0

    def mark(self, day, rows, cov, roll):
        indexed = {r["issue"]: r for r in rows if r["label"] == self.label}
        coupon = self.paid_coupon
        redemption_pnl = self.paid_redemption
        contractual_live = 0.0
        reporting_live = 0.0
        flags = []
        exposures = {}
        positions = []
        issuances = []
        settled = 0
        for slot, h in list(self.holdings.items()):
            r = indexed[h.issue]
            certified = r["status"] in ("ok", "fixed")
            red = r["redemption"] if certified else np.nan
            leg = reporting_mark(h, day, red, r["df"])
            if not certified:
                flags.append(r["status"])
            coupon += h.units * leg["coupon"]
            redemption_pnl += h.units * leg["redemption_pnl"]
            positions.append(
                dict(
                    day=day,
                    label=self.label,
                    **vars(h),
                    touch=r["touch"],
                    status=r["status"],
                    discount=r["df"],
                    redemption_pv=red,
                    report_value=leg["value"],
                    contractual_pv=leg["contractual"],
                    coupon_accrued=leg["coupon"],
                    redemption_pnl=leg["redemption_pnl"],
                    se=r["se"],
                    width_bp=r["width_bp"],
                    refinement=r["refinement"],
                )
            )
            if day == h.payment:
                self.cash[slot] += h.units * leg["value"]
                self.paid_coupon += h.units * leg["coupon"]
                self.paid_redemption += h.units * leg["redemption_pnl"]
                del self.holdings[slot]
                settled += 1
            else:
                reporting_live += h.units * leg["value"]
                contractual_live += h.units * leg["contractual"]
                exposures[h.issue] = h.units
        if roll:
            slot = annual_slot(day)
            r = indexed.get(day)
            status = r["status"] if r else "missing_issue_fixing"
            if slot in self.holdings:
                status = "awaiting_settlement"
            if not np.isfinite(self.cash[slot]):
                status = "unknown_settlement_cash"
            issued = status == "ok"
            record = dict(
                day=day,
                label=self.label,
                status=status,
                issued=issued,
                coupon=np.nan,
                units=0.0,
            )
            if r:
                record.update(
                    fixing=r["fixing"],
                    payment=r["payment"],
                    initial_redemption=r["redemption"],
                    discount=r["df"],
                    coupon_se=r["se"] / r["df"],
                    width_bp=r["width_bp"],
                )
            if issued:
                c = issue_coupon(r["redemption"], r["df"])
                h = Holding(
                    day, r["fixing"], r["payment"], self.cash[slot], c, r["redemption"]
                )
                self.holdings[slot] = h
                self.cash[slot] = 0.0
                reporting_live += h.units
                contractual_live += h.units
                record.update(coupon=c, units=h.units)
                positions.append(
                    dict(
                        day=day,
                        label=self.label,
                        **vars(h),
                        touch=r["touch"],
                        status=status,
                        discount=r["df"],
                        redemption_pv=h.initial_redemption,
                        report_value=1.0,
                        contractual_pv=1.0,
                        coupon_accrued=0.0,
                        redemption_pnl=0.0,
                        se=r["se"],
                        width_bp=r["width_bp"],
                        refinement=r["refinement"],
                    )
                )
            else:
                flags.append("unissued/" + status)
            issuances.append(record)
        cash = self.cash.sum()
        value = cash + reporting_live
        if not np.isfinite(cash):
            flags.append("unknown_settlement_cash")
        if np.isfinite(value) and not np.isclose(
            value, 100.0 + coupon + redemption_pnl, rtol=1e-11
        ):
            raise ArithmeticError(
                f"Attribution does not reconcile on {day} {self.label}"
            )
        return (
            dict(
                day=day,
                label=self.label,
                nav=value,
                contractual_nav=cash + contractual_live,
                cash=cash,
                lines=len(self.holdings),
                settled=settled,
                cumulative_coupon=coupon,
                cumulative_redemption_pnl=redemption_pnl,
                nav_se=portfolio_se(cov, exposures) if np.isfinite(value) else np.nan,
                status="|".join(sorted(set(flags))) or "ok",
            ),
            positions,
            issuances,
        )


def run_ledger(db, key, dates, roll_dates):
    sleeves = {label: Sleeve(label) for label in TIERS}
    daily, positions, issues = [], [], []
    for date in dates:
        day = date.date().isoformat()
        record = db.execute(
            "SELECT data FROM marks WHERE key=? AND day=?", (key, day)
        ).fetchone()
        if record is None:
            raise ValueError(f"No valuation checkpoint for {day}")
        result = json.loads(record[0])
        for label, sleeve in sleeves.items():
            obs, pos, iss = sleeve.mark(
                day, result["rows"], result["cov"].get(label), date in roll_dates
            )
            obs["market_status"] = result["market_status"]
            daily.append(obs)
            positions.extend(pos)
            issues.extend(iss)
    daily = pd.DataFrame(daily)
    for field, target in [
        ("cumulative_coupon", "coupon_pnl"),
        ("cumulative_redemption_pnl", "redemption_pnl"),
    ]:
        daily[target] = daily.groupby("label")[field].diff()
    daily["daily_return"] = daily.groupby("label").nav.transform(consecutive_returns)
    daily["contractual_return"] = daily.groupby("label").contractual_nav.transform(
        consecutive_returns
    )
    return daily, pd.DataFrame(positions), pd.DataFrame(issues)
