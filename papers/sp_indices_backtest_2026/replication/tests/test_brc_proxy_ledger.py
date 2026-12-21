from types import SimpleNamespace

import numpy as np
import pytest

from svm_brc_ledger import Holding, Sleeve, issue_coupon, portfolio_se, reporting_mark
from svm_brc_pricing import aligned_covariance, fixed_mark
from stochvolmodels.products.barrier_reverse_convertible import TouchState


def test_worked_example():
    p0 = 0.9232
    coupon = issue_coupon(p0, 0.96)
    assert coupon == pytest.approx(0.08)
    h = Holding("2019-12-31", "2020-12-31", "2020-12-31", 1.0, coupon, p0)
    half = reporting_mark(h, "2020-07-01", 0.915, 0.98)
    final = reporting_mark(h, h.payment, 0.82, 1.0)
    assert half["value"] * 100 == pytest.approx(99.34)
    assert final["value"] * 100 == pytest.approx(90)
    assert reporting_mark(h, h.payment, 1.0, 1.0)["value"] == pytest.approx(1.08)
    assert final["coupon"] + final["redemption_pnl"] == pytest.approx(-0.10)


def test_fixed_hit_recovery_and_unknown():
    n = dict(
        final=np.array([80.0, 97.0, 104.0]),
        original=(100.0, 100.0, 100.0),
        barrier=0.70,
        touch=TouchState.HIT.value,
        continuous=True,
    )
    assert fixed_mark(n, 0.98) == pytest.approx((0.784, "fixed"))
    n["touch"] = TouchState.UNRESOLVED.value
    assert fixed_mark(n, 1.0)[1] == "unresolved_history"
    n["continuous"] = False
    assert fixed_mark(n, 0.98)[0] == 0.98
    n["continuous"] = True
    n["final"][0] = 65.0
    assert fixed_mark(n, 1.0)[0] == pytest.approx(0.65)


def mark(issue, fix, pay, red, df, status):
    return dict(
        issue=issue,
        fixing=fix,
        payment=pay,
        label="medium_70",
        df=df,
        redemption=red,
        status=status,
        touch="clear",
        se=0.0,
        width_bp=0.0,
        refinement=0,
    )


def test_fix_and_pay_once_roll_reinvestment_and_attribution():
    sleeve = Sleeve("medium_70")
    d, f, p = "2020-01-31", "2021-01-28", "2021-01-29"
    old = mark(d, f, p, 0.9232, 0.96, "ok")
    start, _, _ = sleeve.mark(d, [old], None, True)
    fixed, _, _ = sleeve.mark(
        f, [mark(d, f, p, 0.82 * 0.999, 0.999, "fixed")], None, False
    )
    assert start["nav"] == pytest.approx(100.0)
    assert fixed["cash"] == pytest.approx(100 * 11 / 12)
    new = mark(p, "2022-01-28", "2022-01-31", 0.90, 0.97, "ok")
    end, _, issued = sleeve.mark(
        p, [mark(d, f, p, 0.82, 1.0, "fixed"), new], None, True
    )
    assert end["settled"] == 1 and end["lines"] == 1 and len(issued) == 1
    assert issued[0]["units"] == pytest.approx((100 / 12) * 0.9)
    assert end["nav"] == pytest.approx(100.0 - (100 / 12) * 0.1)
    assert end["cumulative_coupon"] + end["cumulative_redemption_pnl"] == pytest.approx(
        end["nav"] - 100
    )
    empty = Sleeve("medium_70").mark(d, [], None, True)[0]
    assert empty["cash"] == pytest.approx(100.0) and empty["lines"] == 0
    assert "unissued" in empty["status"]


def test_covariance_signed_positions():
    g = np.array([-0.2, 0.1, 0.3, 0.1])
    a = SimpleNamespace(
        stream_id="a", group_size=2, group_ids=np.arange(4), group_values=g
    )
    b = SimpleNamespace(**{**vars(a), "group_values": 2 * g})
    cov = {"issues": ["old", "new"], "matrix": aligned_covariance([a, b])}
    assert portfolio_se(cov, {"old": 2.0, "new": -1.0}) == pytest.approx(0.0, abs=1e-10)
    assert portfolio_se(cov, {"old": 1.0, "new": 1.0}) == pytest.approx(
        3 * g.std(ddof=1) / 2
    )
    b.stream_id = "different"
    with pytest.raises(ValueError, match="Incompatible"):
        aligned_covariance([a, b])


def test_unknown_settlement_cannot_reinitialize_slot():
    sleeve = Sleeve("medium_70")
    d, p = "2020-01-31", "2021-01-29"
    sleeve.mark(d, [mark(d, p, p, 0.92, 0.98, "ok")], None, True)
    attempted = mark(p, "2022-01-31", "2022-01-31", 0.90, 0.97, "ok")
    end, _, issued = sleeve.mark(
        p, [mark(d, p, p, np.nan, 1.0, "missing_fixing"), attempted], None, True
    )
    assert np.isnan(end["cash"]) and np.isnan(end["nav"])
    assert not issued[0]["issued"] and issued[0]["status"] == "unknown_settlement_cash"
