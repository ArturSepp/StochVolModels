"""Nikkei issue/mark provenance policy and candidate pricing regressions."""

from dataclasses import replace
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nky_provenance import (
    Approved,
    POLICY,
    STRIKES,
    Slice,
    Review,
    approved_nodes,
    digest,
    equals_at_precision,
    fit_inputs,
    mark_decision,
    read_reviews,
    select_inputs,
    shape_warning,
)
from nky_candidate_market import CandidateMarket
from run_nky_provenance import make_panel
from svm_brc_inputs import MarketHistory
from svm_brc_fits import calibration_key
from svm_brc_pricing import pricing_key

D = date(2020, 3, 13)
V = (20.0,) * 5


def source(values=V, source="archive_180d", **kw):
    return replace(
        Slice(
            D,
            source,
            tuple(map(str, STRIKES)),
            values,
            100.0,
            False,
            False,
            False,
            False,
            ("unavailable",) * 5,
        ),
        **kw,
    )


def review(obs, keys=STRIKES, confirmed=STRIKES, **kw):
    values = {k: dict(iv_pct=obs.values[STRIKES.index(k)], field=str(k)) for k in keys}
    return replace(
        Review(obs.day, obs.day, obs.source, 100.0, values, frozenset(confirmed), "fixture"), **kw
    )


def candidate(obs, r):
    return Approved(obs, r, approved_nodes(obs, r))


def test_360_only_and_missing_controls_at_display_precision():
    assert equals_at_precision((20.001,) * 5, (20.004,) * 5, 2) is True
    assert equals_at_precision(V, (19.0,) * 5, 2) is False
    assert equals_at_precision(V, (19.0, 19.0, None, 19.0, 19.0), 2) is None
    obs = source(equal_90=False, equal_360=True)
    assert approved_nodes(obs, None) == ()
    assert approved_nodes(obs, review(obs, confirmed=())) == ()
    missing = source(equal_90=None, equal_360=None)
    assert approved_nodes(missing, None) == ()
    assert approved_nodes(missing, review(missing)) == STRIKES


def test_genuine_flat_term_structure_requires_independent_corroboration():
    obs = source(equal_90=True, equal_360=True)
    assert approved_nodes(obs, review(obs)) == STRIKES
    assert approved_nodes(obs, review(obs, confirmed=(100,))) == (100,)
    assert approved_nodes(replace(obs, stage1=("conflicting",) * 5), review(obs)) == ()


def test_positive_anomalous_atm_and_shape():
    obs = source((25, 22, 0.0464, 20, 18), low_atm=True)
    assert shape_warning(100, 100, obs.values)
    assert not shape_warning(100, 100, V)
    assert approved_nodes(obs, review(obs, confirmed=())) == ()
    assert approved_nodes(obs, review(obs)) == STRIKES


def test_carry_expiry_quarantine_and_delayed_information():
    good = source()
    bad = source(day=D + timedelta(days=1))
    future = source(day=D + timedelta(days=4), source="explicit_6m")
    accepted = {
        (good.day, good.source): candidate(good, review(good)),
        (future.day, future.source): candidate(future, review(future, available_on=D + timedelta(days=8))),
    }
    assert approved_nodes(bad, None) == ()
    assert [r.observation.day for r in select_inputs(D + timedelta(days=5), accepted)] == [D]
    assert not select_inputs(D + timedelta(days=6), accepted)
    assert not select_inputs(D - timedelta(days=1), accepted)
    assert select_inputs(D + timedelta(days=8), accepted)[0].observation == future


def test_source_hierarchy_and_native_percent_conversion():
    a = source()
    fixed = source(source="explicit_6m")
    choices = {(o.day, o.source): candidate(o, review(o)) for o in (fixed, a)}
    calls = []

    def fitter(spot, forward, vols):
        calls.append(vols)
        return {"status": "ok"}

    i, m = fit_inputs(100, D, select_inputs(D, choices), fitter)
    assert i is m and i["item"].observation.source == "archive_180d"
    np.testing.assert_allclose(calls, [[0.2] * 5])
    assert (
        fit_inputs(100, D, [choices[D, "explicit_6m"]], fitter)[0]["item"].observation.source
        == "explicit_6m"
    )


def test_review_is_bound_to_values_forward_and_evidence(tmp_path):
    obs = source()
    with pytest.raises(ValueError, match="Forward"):
        approved_nodes(obs, review(obs, forward=101))
    with pytest.raises(ValueError, match="field and value"):
        approved_nodes(source((20, 20, 19, 20, 20)), review(obs))
    for name in ("quote", "parity"):
        (tmp_path / name).write_text(name)
    receipt = dict(
        observation_date=str(D),
        available_on=str(D),
        source="archive_180d",
        tenor_days=180,
        moneyness="strike/spot",
        units="iv_percent",
        independent_forward_date=str(D),
        forward=100.0,
        expiry_convention="180D interpolated total variance",
        native_close="JPX close",
        independent_forward_source="paired option premiums",
        quote_evidence={"file": "quote", "sha256": digest(tmp_path / "quote")},
        independent_evidence={"file": "parity", "sha256": digest(tmp_path / "parity")},
        confirmed_nodes={"100": {"field": "100", "iv_pct": 20.0, "anomaly_corroborated": True}},
    )
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps({"observations": [receipt]}))
    assert approved_nodes(obs, read_reviews(path)[D, obs.source]) == (100,)
    (tmp_path / "parity").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        read_reviews(path)


def test_uncertified_fit_never_qualifies_and_recovery_uses_only_certified_anchors():
    obs = source((30.0, 25.0, 20.0, 18.0, 17.0))
    choices = [candidate(obs, review(obs, keys=(80, 100, 120)))]
    seen = []

    def fitter(spot, fwd, vols):
        seen.append(vols.tolist())
        return {"status": "ok" if len(seen) == 2 else "refinement_failed"}

    i, m = fit_inputs(100, D, choices, fitter)
    assert i["status"] == "unavailable" and m["method"] == "flat_atm"
    assert m["anchors"] == (100,) and m["target"] == [0.2] * 5
    both = fit_inputs(100, D, [candidate(obs, review(obs))], lambda *_: {"status": "refinement_failed"})
    assert [v["status"] for v in both] == ["unavailable", "unavailable"]
    assert (
        fit_inputs(100, D, [], lambda *_: pytest.fail("Quarantine reached fitter"))[1]["status"]
        == "unavailable"
    )


def test_wheel_market_and_live_vintage_paths(tmp_path):
    dates = pd.date_range(D, periods=3)
    dates_s = [d.date().isoformat() for d in dates]
    # A provisional historic issue, then a three-anchor reconstruction, then a full substitution.
    second = source(day=dates[1].date())
    third = source(day=dates[2].date(), source="explicit_6m")
    approved = {
        (o.day, o.source): candidate(o, review(o, keys=k))
        for o, k in ((second, (80, 100, 120)), (third, STRIKES))
    }
    raw = pd.DataFrame({"NKY": [100.0] * 3}, index=dates_s)
    nodes, days = make_panel(dates_s, raw, approved, "test", tmp_path)
    assert days.issue_fit.tolist() == ["unavailable", "unavailable", "direct_fit"]
    assert days.mark_fit.tolist() == ["unavailable", "reconstructed_surface", "direct_fit"]
    nodes.to_parquet(tmp_path / "selected_nodes.parquet", index=False)
    days.to_csv(tmp_path / "daily_gate.csv")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                policy=POLICY,
                input_sha256={".market_cache/market.csv": "raw"},
                adapter_sha256=digest(Path(__import__("nky_candidate_market").__file__)),
                policy_sha256=digest(Path(__import__("nky_provenance").__file__)),
                calibration_key="fit",
                replay_key="replay",
                outputs={f.name: digest(f) for f in tmp_path.iterdir()},
            )
        )
    )
    panel = pd.DataFrame(
        {
            "NKY": 100.0,
            **{f"NKY_{t}_F": 100.0 for t in (7, 30, 90, 180, 360)},
            **{f"NKY_180_{k}": 99.0 for k in STRIKES},
        },
        index=dates,
    )
    frozen = MarketHistory(panel.copy(), panel, panel.copy(), {}, pd.Series(dtype=float), dates[0], "raw")
    reader = CandidateMarket(tmp_path, frozen)
    im, mm = reader.market("issue"), reader.market("mark")
    assert pd.isna(im.panel.at[dates[1], "NKY_180_100"]) and mm.panel.at[dates[1], "NKY_180_100"] == 20.0
    assert frozen.panel.at[dates[1], "NKY_180_100"] == 99.0
    fkeys = [calibration_key(m, 5) for m in (frozen, im, mm)]
    assert len(set(fkeys)) == 3
    assert len({pricing_key(k, "lows", dates[0], 0, 4096, 481) for k in fkeys}) == 3
    cov = pd.DataFrame(
        dict(spot_ok=True, discount_ok=True, quanto_ok=True, fx_vol=0.1, equity_fx=0.2),
        index=pd.MultiIndex.from_product([dates, ["NKY"]]),
    )
    with pytest.raises(ValueError, match="No qualified"):
        reader.accrual_model(im, cov, dates[1], dates[1] + pd.Timedelta(days=365), "issue")
    with pytest.raises(ValueError, match="different candidate or purpose"):
        reader.accrual_model(mm, cov, dates[1], dates[1] + pd.Timedelta(days=365), "issue")
    model = reader.accrual_model(mm, cov, dates[1], dates[1] + pd.Timedelta(days=365), "mark")
    assert model.asset_ids == ("NKY",)
    original = {"strike_ratio": 0.91, "barrier": 105.0}

    def pricer(terms, fit):
        assert terms is original and terms["strike_ratio"] == 0.91 and fit["status"] == "ok"
        return {"status": "ok", "value": 1.25}

    mark = reader.value_live_position(dates[0], dates[1], original, pricer)
    assert mark["issue_fit"] == "unavailable" and mark["position_reconstructed"] and mark["value"] == 1.25
    direct = reader.value_live_position(dates[0], dates[2], original, pricer)
    assert direct["issue_fit"] == "unavailable" and direct["status"] == "qualified_position_mark"
    fail = reader.value_live_position(
        dates[0], dates[1], original, lambda *_: {"status": "uncertified", "value": 2.0}
    )
    assert fail["value"] is None and not fail["position_reconstructed"]
    assert mark_decision(dates[0], dates[1], False, True, "unavailable") == "contractual_cashflows"
    assert mark_decision(dates[0], dates[1], False, False, "direct_fit") == "unavailable_history"
