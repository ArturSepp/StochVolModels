"""Independent audit of the Stage 2 candidate produced from the unconfirmed November 2026 register."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit(rep, run):
    m = json.loads((run / "manifest.json").read_text())
    for name, h in m["outputs"].items():
        check(sha(run / name) == h, name)
    stage1 = Path(m["stage1"])
    reg = pd.read_csv(stage1 / "derived/exceptions.csv").query("name=='NKY'")
    check(
        set(reg.classification) == {"unavailable"} and m["reviewed_sources"] == 0,
        "A newly reviewed source requires an independent economic review",
    )
    calendar = pd.read_csv(rep / "svm_results/coverage.csv").day
    obs = pd.read_parquet(run / "raw_classifications.parquet")
    obs["observation_date"] = obs.observation_date.astype(str)
    check(not obs.duplicated(["observation_date", "source", "strike"]).any(), "Duplicate raw source")
    archive = pd.read_csv(rep / ".market_cache/market.csv", index_col="date")
    strikes = [80, 90, 100, 110, 120]
    generic = obs[obs.source == "archive_180d"]
    explicit = obs[obs.source == "explicit_6m"]
    wanted = archive.index[
        (archive.index >= (pd.Timestamp(calendar.iloc[0]) - pd.Timedelta(days=5)).date().isoformat())
        & (archive.index <= calendar.iloc[-1])
    ]
    check(
        len(generic) == len(wanted) * 5 and set(generic.observation_date) == set(wanted),
        "Native days before carry",
    )
    equals = {}

    def term(n):
        a = archive[[f"NKY_{n}_{k}" for k in strikes]].copy()
        a.columns = strikes
        return a.loc[wanted]

    v = term(180)
    for n in (90, 360):
        other = term(n)
        complete = ((v > 0) & (other > 0)).all(axis=1)
        same = (v.round(2) == other.round(2)).all(axis=1).where(complete)
        raw_status = generic.pivot(index="observation_date", columns="strike", values=f"equal_{n}").loc[
            wanted
        ]
        for k in strikes:
            pd.testing.assert_series_equal(
                raw_status[k].astype("boolean"), same.astype("boolean"), check_names=False
            )
        equals[n] = int(same.loc[calendar].sum())
    for k in strikes:
        points = generic[generic.strike == k].set_index("observation_date").loc[wanted]
        np.testing.assert_allclose(points.raw_iv_pct, v[k], rtol=0, atol=0, equal_nan=True)
        np.testing.assert_allclose(
            points.raw_forward, archive.loc[wanted, "NKY_180_F"], rtol=0, atol=0, equal_nan=True
        )
        check(np.array_equal(points.positive_atm_below_5, (v[100] > 0) & (v[100] < 5)), "ATM flag")
    atm = generic[generic.strike == 100].set_index("observation_date")
    for d, vols in v.iterrows():
        spot, forward = archive.at[d, "NKY"], archive.at[d, "NKY_180_F"]
        if not all(math.isfinite(x) and x > 0 for x in (spot, forward, *vols)):
            check(pd.isna(atm.at[d, "shape_violation"]), "Shape without a complete observation")
            continue
        strikes_native = [spot * k / 100 for k in strikes]
        calls = []
        for strike, sigma in zip(strikes_native, vols):
            vol = sigma / 100 * math.sqrt(180 / 365)
            d1 = math.log(forward / strike) / vol + vol / 2
            cdf1 = math.erfc(-d1 / math.sqrt(2)) / 2
            cdf2 = math.erfc((vol - d1) / math.sqrt(2)) / 2
            calls.append(forward * cdf1 - strike * cdf2)
        slopes = [(calls[i + 1] - calls[i]) / (strikes_native[i + 1] - strikes_native[i]) for i in range(4)]
        flagged = (
            min(slopes) < -1 - 1e-10
            or max(slopes) > 1e-10
            or any(b < a - 1e-10 for a, b in zip(slopes, slopes[1:]))
        )
        check(bool(atm.at[d, "shape_violation"]) == flagged, "Shape flag on " + d)
    explicit_expected = (
        reg[reg.history_request == "returned"].set_index(["date", "strike_pct"]).sort_index()
    )
    explicit = explicit.set_index(["observation_date", "strike"]).sort_index()
    check(explicit.index.tolist() == explicit_expected.index.tolist(), "Explicit source dates")
    np.testing.assert_allclose(explicit.raw_iv_pct, explicit_expected.fixed_6m_pct, rtol=0, atol=0)
    check(explicit.field.tolist() == explicit_expected.fixed_6m_field.tolist(), "Explicit fields")
    check(set(obs.tenor_decision) == {"unavailable"} and obs.review_id.isna().all(), "Raw classification")
    selected = pd.read_parquet(run / "selected_nodes.parquet")
    check(
        not selected.duplicated(["date", "use", "strike"]).any()
        and len(selected) == len(calendar) * 10
        and set(selected.date) == set(calendar)
        and set(selected.strike) == set(strikes)
        and set(selected.use) == {"issue", "mark"},
        "Selected panel scope",
    )
    check(
        not selected[["is_anchor", "carried", "substituted"]].any().any()
        and selected[
            [
                "raw_iv_pct",
                "anchor_iv_decimal",
                "model_iv_decimal",
                "forward",
                "source",
                "field",
                "original_date",
                "available_on",
                "age_days",
                "review_id",
                "surface_key",
            ]
        ]
        .isna()
        .all()
        .all(),
        "Unresolved / forward leakage",
    )
    daily = pd.read_csv(run / "daily_gate.csv")
    check(
        daily.date.tolist() == calendar.tolist()
        and (daily[["issue_fit", "mark_fit"]] == "unavailable").all().all()
        and (run / "calibrated_surfaces.jsonl").stat().st_size == 0,
        "Fit quarantine",
    )
    keys = ["date", "series"]
    series = pd.read_csv(run / "series_provenance.csv").sort_values(keys).reset_index(drop=True)
    frozen = (
        pd.read_csv(rep / "recovered_history/daily_indices.csv").sort_values(keys).reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        series[[*keys, "nav_reconstructed", "return_uses_recovery"]],
        frozen[[*keys, "nav_reconstructed", "return_uses_recovery"]],
    )
    prev = frozen.groupby("series").nav_reconstructed.shift()
    flags = (frozen.nav_reconstructed | prev.eq(True)).where(prev.notna()).astype("boolean")
    pd.testing.assert_series_equal(flags, frozen.return_uses_recovery.astype("boolean"), check_names=False)
    b = pd.read_csv(rep / "svm_results/issuance_coupons.csv")
    a = (
        pd.read_csv(rep / "accumulator_results/allocations.csv")
        .query("name=='NKY' and composition=='individual'")
        .copy()
    )
    a["series"] = a.side + "_" + a.tier
    issues = pd.read_csv(run / "issue_decisions.csv")
    bk = issues[issues["product"] == "BRC"].set_index(["issue", "series"]).sort_index()
    ak = issues[issues["product"] != "BRC"].set_index(["issue", "series"]).sort_index()
    b = b.set_index(["day", "label"]).sort_index()
    a = a.set_index(["date", "series"]).sort_index()
    check(b.index.tolist() == bk.index.tolist() and a.index.tolist() == ak.index.tolist(), "Issue coverage")
    np.testing.assert_array_equal(b.issued, bk.frozen_funded)
    np.testing.assert_array_equal(a.funding_status.eq("funded"), ak.frozen_funded)
    for col, one, two in (
        ("coupon", b, bk),
        ("units", b, bk),
        ("strike_ratio", a, ak),
        ("issued_notional", a, ak),
    ):
        np.testing.assert_allclose(one[col], two[col], rtol=1e-14, equal_nan=True)
    check(issues.candidate_issue_action.eq("retain_cash").all(), "Missing issue must stay in cash")
    pos = pd.read_parquet(run / "vintage_mark_decisions.parquet")
    pk = ["date", "series", "trade_id"]
    check(
        not pos.duplicated(pk).any() and (pos.date >= pos.issue).all() and (pos.date < pos.maturity).all(),
        "Vintage dates",
    )
    expected = []
    for (day, label), r in b[b.issued].iterrows():
        for d in calendar[(calendar >= day) & (calendar < r.payment)]:
            expected.append(
                (
                    d,
                    label,
                    day + "_" + label,
                    "original_issue_terms"
                    if d == day
                    else "contractual_cashflows"
                    if d >= r.fixing
                    else "unavailable_valuation",
                )
            )
    events = pd.read_csv(rep / "accumulator_results/marks.csv")
    allocated = a[a.funding_status.eq("funded")].reset_index()
    positions = events.merge(
        allocated[["date", "series", "trade_id", "maturity"]].rename(columns={"date": "issue_date"}),
        on="trade_id",
        validate="m:m",
    )
    positions = positions[positions.date < positions.maturity]
    for r in positions.itertuples():
        status = (
            "original_issue_terms"
            if r.date == r.issue_date
            else "unavailable_history"
            if not r.history_complete
            else "contractual_cashflows"
            if r.stopped or r.remaining_fixings == 0
            else "unavailable_valuation"
        )
        expected.append((r.date, r.series, r.trade_id, status))
    check(
        set(expected) == set(pos[[*pk, "mark_action"]].itertuples(index=False, name=None))
        and len(expected) == len(pos),
        "Missing, extra or mislabeled vintage mark",
    )
    properties = pos.merge(issues, on=["series", "trade_id"], suffixes=("", "_issue"), validate="m:1")
    for col in (
        "issue",
        "maturity",
        "issue_fit",
        "issue_surface_key",
        "candidate_issue_action",
        "strike_ratio",
        "coupon",
        "units",
        "issued_notional",
        "barrier",
        "spot",
        "scheduled_fixings",
        "monitoring_clock",
    ):
        lhs, rhs = properties[col], properties[col + "_issue"]
        if pd.api.types.is_numeric_dtype(lhs) and pd.api.types.is_numeric_dtype(rhs):
            np.testing.assert_allclose(lhs, rhs, rtol=1e-14, equal_nan=True)
        else:
            check((lhs.fillna("") == rhs.fillna("")).all(), "Locked terms or issue provenance: " + col)
    check(pos.frozen_funded.all(), "Mark on unissued vintage")
    rec = pd.read_csv(rep / "recovered_history/recovery_marks.csv")
    recovered = set(zip(rec.date, rec["product"], rec.issue))
    actual = [
        (r.date, r.series, r.issue) if r.product == "BRC" else (r.date, r.series.split("_")[0], r.trade_id)
        for r in pos.itertuples()
    ]
    np.testing.assert_array_equal(pos.frozen_position_reconstructed, [k in recovered for k in actual])
    counts = (
        pos.groupby([*keys, "mark_action"])
        .size()
        .unstack(fill_value=0)
        .reindex(pd.MultiIndex.from_frame(series[keys]), fill_value=0)
    )
    np.testing.assert_array_equal(series[counts.columns], counts)
    return dict(
        sessions=len(calendar),
        raw_strike_observations=len(obs),
        verified_unresolved_uses=0,
        future_uses=0,
        nky_equal_90=equals[90],
        nky_equal_360=equals[360],
        selected_date_use_strikes=len(selected),
        anomalous_positive_atm_dates=int(atm.loc[calendar, "positive_atm_below_5"].sum()),
        shape_flag_dates=int(atm.loc[calendar, "shape_violation"].sum()),
        scheduled_allocations=len(issues),
        fixed_book_position_closes=len(pos),
        reconstructed_navs=int(frozen.nav_reconstructed.sum()),
        adjacent_returns_using_recovery=int(flags.sum()),
        mark_actions=pos.mark_action.value_counts().to_dict(),
        funded_original_allocations=int(issues.frozen_funded.sum()),
        conditional_replay_dates=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--replication", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(args.replication, args.run)
    print(json.dumps(result, indent=2))
    if args.write:
        dest = args.run / "independent_audit.json"
        data = json.dumps(
            dict(
                **result,
                manifest_sha256=sha(args.run / "manifest.json"),
                verifier_sha256=sha(Path(__file__)),
            ),
            indent=2,
        )
        if dest.exists() and dest.read_text() != data:
            raise ValueError("Different audit receipt already exists")
        dest.write_text(data, encoding="utf-8")
