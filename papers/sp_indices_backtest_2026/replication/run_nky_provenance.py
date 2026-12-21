"""Run the Stage 2 Nikkei issue and mark gates on the frozen books and Stage 1 evidence."""

import argparse
from datetime import date, datetime, timedelta, timezone
from importlib import metadata
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from nky_provenance import (
    ATM_FLOOR_PCT,
    Approved,
    POLICY,
    SOURCES,
    STRIKES,
    Slice,
    approved_nodes,
    digest,
    equals_at_precision,
    fit_inputs,
    identity,
    mark_decision,
    positive,
    read_reviews,
    select_inputs,
    shape_warning,
)

REP = Path(__file__).resolve().parent
STAGE0 = "validation_candidates/20261127/stage0/20261127T064812680963Z/baseline_audit.json"
STAGE1 = "validation_candidates/20261127/stage1/desktop_20261127T141613244845Z"
FILES = (
    ".market_cache/market.csv",
    ".market_cache/local_closes_lows.csv",
    "svm_results/coverage.csv",
    "svm_results/issuance_coupons.csv",
    "accumulator_results/issues.csv",
    "accumulator_results/marks.csv",
    "accumulator_results/allocations.csv",
    "recovered_history/daily_indices.csv",
    "recovered_history/recovery_marks.csv",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_inputs(rep, stage1):
    frozen = read_json(rep / STAGE0)
    hashes = {name: digest(rep / name) for name in FILES}
    if any(h != frozen["files"][f]["sha256"] for f, h in hashes.items()):
        raise ValueError("Stage 0 source hash mismatch")
    source = stage1 / "derived/exceptions.csv"
    audit = read_json(stage1 / "audit/independent_verification.json")
    comparison = read_json(stage1 / "derived/comparison_manifest.json")
    if digest(source) != comparison["outputs"]["exceptions.csv"] or audit["requests_returned"] != 20:
        raise ValueError("Stage 1 provenance mismatch")
    hashes.update(
        stage1_exceptions=digest(source),
        stage1_audit=digest(stage1 / "audit/independent_verification.json"),
    )
    nodes = pd.read_csv(source)
    nky = nodes.loc[nodes.name.eq("NKY")].set_index(["date", "strike_pct"]).sort_index()
    calendar = pd.read_csv(rep / "svm_results/coverage.csv").day.tolist()
    if (
        nky.index.has_duplicates
        or len(nky) != len(calendar) * 5
        or set(nky.index.get_level_values(0)) != set(calendar)
    ):
        raise ValueError("Stage 1 date/strike coverage mismatch")
    return hashes, nky, calendar


def observe(raw, nky, reviews, first, last):
    fixed_fields = tuple(nky.xs(k, level=1).fixed_6m_field.unique().item() for k in STRIKES)
    registered = {(day, k): r for (day, k), r in nky.iterrows()}
    observations, approved = [], {}
    for day_s, r in raw.loc[(first - timedelta(days=5)).isoformat() : last.isoformat()].iterrows():
        day = date.fromisoformat(day_s)
        spot = r["NKY"]
        archive = {t: tuple(r[f"NKY_{t}_{k}"] for k in STRIKES) for t in (90, 180, 360)}
        registered_rows = [registered.get((day_s, k)) for k in STRIKES]
        if any(row is not None and row.history_request == "returned" for row in registered_rows):
            terms = {
                t: tuple(row[f"fixed_{m}m_pct"] for row in registered_rows)
                for t, m in ((90, 3), (180, 6), (360, 12))
            }
        else:
            terms = None
        for source in SOURCES:
            review = reviews.get((day, source))
            if source == "archive_180d":
                fields = tuple(f"IVOL_MONEYNESS/MATURITY_180D/MONEY_LVL_{k}_0" for k in STRIKES)
                values, fwd, neighbours, digits = archive[180], r["NKY_180_F"], archive, 2
            elif source == "explicit_6m" and terms is not None:
                fields = fixed_fields
                values, fwd, neighbours, digits = terms[180], review.forward if review else None, terms, 4
            elif source == "independent_180d" and review is not None:
                fields = tuple(review.vols.get(k, {}).get("field") for k in STRIKES)
                values = tuple(review.vols.get(k, {}).get("iv_pct") for k in STRIKES)
                fwd, neighbours, digits = review.forward, {90: (None,) * 5, 360: (None,) * 5}, 4
            else:
                if review is not None:
                    raise ValueError(f"No source values for reviewed {source} on {day}")
                continue
            # The frozen 180D forward is only a diagnostic for an unreviewed fixed smile.
            shape = shape_warning(spot, fwd if positive(fwd) else r["NKY_180_F"], values)
            stage1 = tuple(
                row.classification if row is not None and source != "independent_180d" else "unavailable"
                for row in registered_rows
            )
            obs = Slice(
                day,
                source,
                fields,
                values,
                fwd,
                equals_at_precision(values, neighbours[90], digits),
                equals_at_precision(values, neighbours[360], digits),
                positive(values[2]) and values[2] < ATM_FLOOR_PCT,
                shape,
                stage1,
            )
            nodes = approved_nodes(obs, review)
            if nodes:
                approved[day, source] = Approved(obs, review, nodes)
            for k, field, value, cls in zip(STRIKES, fields, values, stage1, strict=True):
                observations.append(
                    dict(
                        observation_date=day,
                        source=source,
                        strike=k,
                        field=field,
                        raw_iv_pct=value,
                        raw_forward=fwd,
                        stage1_class=cls,
                        tenor_decision="confirmed"
                        if k in nodes
                        else ("conflicting" if cls == "conflicting" else "unavailable"),
                        review_id=review.reference if review else None,
                        available_on=review.available_on if review else None,
                        equal_90=obs.equal_90,
                        equal_360=obs.equal_360,
                        positive_atm_below_5=obs.low_atm,
                        shape_violation=shape,
                    )
                )
    seen = {(r["observation_date"], r["source"]) for r in observations}
    if reviews.keys() - seen:
        raise ValueError("Reviewed observation outside the source panel")
    return pd.DataFrame(observations), approved


def make_panel(calendar, raw, approved, fit_key, out):
    nodes, days = [], []
    with (out / "calibrated_surfaces.jsonl").open("w", encoding="utf-8") as checkpoint:
        for day_s in calendar:
            day = date.fromisoformat(day_s)
            choices = select_inputs(day, approved)
            issue, mark = fit_inputs(raw.at[day_s, "NKY"], day, choices)
            line = {"date": day_s}
            saved = set()
            for use, decision in (("issue", issue), ("mark", mark)):
                item, anchors = decision["item"], decision["anchors"]
                obs = item.observation if item else None
                age = (day - obs.day).days if obs else None
                key = (
                    identity(fit_key, day_s, obs.source, item.review.reference, decision["method"], anchors)
                    if obs
                    else None
                )
                line.update(
                    {
                        use + "_fit": decision["status"],
                        use + "_surface_key": key,
                        use + "_source": obs.source if obs else None,
                        use + "_original_date": obs.day if obs else None,
                        use + "_age_days": age,
                        use + "_method": decision["method"],
                    }
                )
                if key and key not in saved:
                    checkpoint.write(
                        json.dumps(dict(key=key, fit=decision["fit"], review_id=item.review.reference))
                        + "\n"
                    )
                    saved.add(key)
                for i, k in enumerate(STRIKES):
                    used = k in anchors
                    nodes.append(
                        dict(
                            date=day_s,
                            use=use,
                            strike=k,
                            fit_status=decision["status"],
                            source=obs.source if obs else None,
                            field=obs.fields[i] if used else None,
                            original_date=obs.day if used else None,
                            available_on=item.review.available_on if used else None,
                            age_days=age if used else None,
                            review_id=item.review.reference if used else None,
                            tenor_decision="confirmed" if used else "unavailable",
                            is_anchor=used,
                            raw_iv_pct=obs.values[i] if used else None,
                            anchor_iv_decimal=obs.values[i] / 100 if used else None,
                            model_iv_decimal=decision["target"][i] if obs else None,
                            forward=item.review.forward if obs else None,
                            substituted=bool(used and obs.source != SOURCES[0]),
                            carried=bool(used and age),
                            transformation=decision["method"],
                            surface_key=key,
                        )
                    )
            days.append(line)
    return pd.DataFrame(nodes), pd.DataFrame(days).set_index("date")


def books(rep, daily, out):
    """Keep original terms and issue lineage on each fixed-book mark. Report cash decisions separately."""
    b = pd.read_csv(rep / "svm_results/issuance_coupons.csv").rename(
        columns={"day": "issue", "label": "series"}
    )
    b["product"] = "BRC"
    b["trade_id"] = b.issue + "_" + b.series
    b["frozen_funded"] = b.issued
    b["maturity"] = b.payment
    a = pd.read_csv(rep / "accumulator_results/allocations.csv")
    a = a[a.name.eq("NKY") & a.composition.eq("individual")].copy().rename(columns={"date": "issue"})
    q = pd.read_csv(rep / "accumulator_results/issues.csv")
    a = a.merge(
        q[["trade_id", "barrier", "spot", "scheduled_fixings"]], on="trade_id", how="left", validate="m:1"
    )
    a["series"] = a.side + "_" + a.tier
    a["product"] = "NKY overlay leg"
    a["frozen_funded"] = a.funding_status.eq("funded")
    issues = pd.concat([b, a], ignore_index=True)
    issues = issues.merge(daily.filter(regex="^issue_"), left_on="issue", right_index=True, validate="m:1")
    issues["candidate_issue_action"] = issues.issue_fit.map(
        {"unavailable": "retain_cash", "direct_fit": "continue_issue_checks"}
    )
    if issues.candidate_issue_action.isna().any():
        raise ValueError("Issue gate missing")
    keep = [
        "issue",
        "maturity",
        "product",
        "series",
        "trade_id",
        "frozen_funded",
        "coupon",
        "units",
        "strike_ratio",
        "spot",
        "barrier",
        "scheduled_fixings",
        "issued_notional",
        "monitoring_clock",
        "candidate_issue_action",
        *daily.filter(regex="^issue_").columns,
    ]
    issues[keep].to_csv(out / "issue_decisions.csv", index=False)
    dates = daily.index.to_series()
    bpos = []
    for row in b[b.frozen_funded].itertuples():
        # The frozen BRC is held post-close up to payment. Current release has same-day fixing/payment.
        for d in dates[(dates >= row.issue) & (dates < row.maturity)]:
            bpos.append((d, row.trade_id, row.series, d < row.fixing, True))
    brc = pd.DataFrame(bpos, columns=["date", "trade_id", "series", "needs_model", "history_complete"])
    m = pd.read_csv(
        rep / "accumulator_results/marks.csv",
        usecols=["date", "trade_id", "remaining_fixings", "stopped", "history_complete", "status"],
    )
    m = m.merge(a[a.frozen_funded][["trade_id", "series", "maturity"]], on="trade_id", validate="m:m")
    m = m[m.date < m.maturity].copy()
    m["needs_model"] = ~m.stopped & m.remaining_fixings.gt(0)
    pos = pd.concat([brc, m[brc.columns]], ignore_index=True)
    pos = pos.merge(issues[keep], on=["trade_id", "series"], validate="m:1").merge(
        daily.filter(regex="^mark_"), left_on="date", right_index=True, validate="m:1"
    )
    pos["mark_action"] = [
        mark_decision(i, d, n, h, f)
        for i, d, n, h, f in zip(pos.issue, pos.date, pos.needs_model, pos.history_complete, pos.mark_fit)
    ]
    hist = pd.read_csv(
        rep / "recovered_history/daily_indices.csv",
        usecols=["date", "series", "nav_reconstructed", "return_uses_recovery"],
    )
    pos = pos.merge(hist, on=["date", "series"], validate="m:1")
    recovered = pd.read_csv(
        rep / "recovered_history/recovery_marks.csv", usecols=["date", "product", "issue"]
    )
    # Recovery detail identifies a BRC tier or an underlying/direction accrual trade.
    bkeys = set(zip(recovered.date, recovered["product"], recovered.issue))
    pos["frozen_position_reconstructed"] = [
        ((d, s, issue) if product == "BRC" else (d, s.split("_")[0], trade)) in bkeys
        for d, s, trade, issue, product in zip(
            pos.date, pos.series, pos.trade_id, pos.issue, pos["product"]
        )
    ]
    pos.to_parquet(out / "vintage_mark_decisions.parquet", index=False)
    counts = pos.groupby(["date", "series", "mark_action"]).size().unstack(fill_value=0)
    history = hist.merge(counts, on=["date", "series"], how="left", validate="1:1")
    for c in counts:
        history[c] = history[c].fillna(0).astype(int)
    history.to_csv(out / "series_provenance.csv", index=False)
    return issues.candidate_issue_action.value_counts().to_dict(), pos.mark_action.value_counts().to_dict()


def run(rep, stage1, output, reviews_file=None):
    hashes, nky, calendar = source_inputs(rep, stage1)
    raw = pd.read_csv(rep / FILES[0], index_col="date")
    if not raw.index.is_unique or not raw.index.is_monotonic_increasing:
        raise ValueError("Invalid frozen observation calendar")
    reviews = read_reviews(reviews_file)
    provenance_file = Path(__file__).with_name("nky_provenance.py")
    policy_key = identity(
        POLICY,
        digest(provenance_file),
        digest(__file__),
        digest(reviews_file) if reviews_file else None,
        hashes["stage1_exceptions"],
        hashes["stage1_audit"],
    )
    from accumulator_inputs import verify_wheel

    wheel = rep / "wheels/stochvolmodels-2.21.0.dev5-py3-none-any.whl"
    versions = {
        n: metadata.version(n)
        for n in (
            "stochvolmodels",
            "numpy",
            "scipy",
            "pandas",
            "numba",
            "vanilla-option-pricers",
            "qis",
            "pandas-market-calendars",
        )
    }
    versions.update(verify_wheel(wheel, installed=True))
    fit_key = identity(
        "calibration", policy_key, hashes[FILES[0]], digest(rep / "svm_brc_fits.py"), versions
    )
    replay_key = identity(
        "issue_and_mark", fit_key, hashes, digest(Path(__file__).with_name("nky_candidate_market.py"))
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent, prefix=".stage2-") as td:
        work = Path(td) / "run"
        work.mkdir()
        obs, approved = observe(
            raw, nky, reviews, date.fromisoformat(calendar[0]), date.fromisoformat(calendar[-1])
        )
        obs.to_parquet(work / "raw_classifications.parquet", index=False)
        nodes, daily = make_panel(calendar, raw, approved, fit_key, work)
        nodes.to_parquet(work / "selected_nodes.parquet", index=False)
        daily.to_csv(work / "daily_gate.csv")
        issue_counts, mark_counts = books(rep, daily, work)
        summary = dict(
            policy=POLICY,
            policy_key=policy_key,
            calibration_key=fit_key,
            replay_key=replay_key,
            adapter_sha256=digest(Path(__file__).with_name("nky_candidate_market.py")),
            policy_sha256=digest(provenance_file),
            input_sha256=hashes,
            runtime=versions,
            stage1=str(stage1.resolve()),
            sessions=len(daily),
            decisions_at_issue=issue_counts,
            frozen_vintage_mark_actions=mark_counts,
            reviewed_sources=len(reviews),
            qualified_issue_days=int(daily.issue_fit.eq("direct_fit").sum()),
            qualified_mark_days=int(daily.mark_fit.ne("unavailable").sum()),
            outputs={f.name: digest(f) for f in sorted(work.iterdir())},
        )
        (work / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        work.rename(output)
    print(
        json.dumps(
            {
                k: v
                for k, v in summary.items()
                if k
                in (
                    "sessions",
                    "decisions_at_issue",
                    "frozen_vintage_mark_actions",
                    "qualified_issue_days",
                    "qualified_mark_days",
                )
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replication", type=Path, default=REP)
    p.add_argument("--stage1", type=Path)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run(
        a.replication,
        a.stage1 or a.replication / STAGE1,
        a.output or a.replication / "validation_candidates/20261127/stage2" / stamp,
        a.reviews,
    )
