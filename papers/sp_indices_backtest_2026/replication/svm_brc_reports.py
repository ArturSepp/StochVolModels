"""Publish private historical series, coverage, attribution and benchmark diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from svm_brc_fits import database, package_identity
from svm_brc_inputs import FWD_COLS, NAMES, SSPA_START, TIERS, VOL_COLS
from svm_brc_ledger import run_ledger
from svm_brc_risk import cached_risk
from svm_brc_settlements import audit_settlements
from svm_brc_summary import build_summary
from svm_brc_vintage_check import compare_single_marks


def benchmark_intervals(frame, benchmark, start=SSPA_START):
    """Compound the fee on each calculation day. Preserve gaps and their durations."""
    frame = frame.loc[start:].copy()
    benchmark = benchmark.reindex(frame.index)
    endpoints = benchmark[benchmark.gt(0)].index
    previous = frame.nav.shift()
    fee = frame.index.to_series().diff().dt.days * 0.01 / 365
    factors = pd.DataFrame(
        {
            "net": frame.nav / previous - fee,
            "contractual_net": frame.contractual_nav / frame.contractual_nav.shift()
            - fee,
        }
    )
    rows = []
    for a, b in zip(endpoints[:-1], endpoints[1:]):
        days = frame.loc[a:b].index[1:]
        product = factors.loc[days].prod(min_count=len(days))
        level = frame.at[a, "nav"]
        gross = frame.at[b, "nav"] / level - 1
        observed = benchmark.at[b] / benchmark.at[a] - 1
        valid = frame.loc[a:b, "nav"].notna().all()
        full = frame.loc[a:b, "lines"].eq(12).all()
        net = product.net - 1
        rows.append(
            dict(
                day=b,
                previous_day=a,
                joint_days=len(days),
                calendar_days=(b - a).days,
                published_level=benchmark.at[b],
                funded_lines=frame.at[b, "lines"],
                cash_weight=frame.at[b, "cash"] / frame.at[b, "nav"]
                if "cash" in frame
                else np.nan,
                gross_proxy_level=frame.at[b, "nav"],
                proxy_gross_return=gross,
                proxy_net_return=net,
                fee_effect=net - gross,
                sspa_return=observed,
                active_return=net - observed,
                contractual_net_return=product.contractual_net - 1,
                coupon_contribution=(
                    frame.at[b, "cumulative_coupon"] - frame.at[a, "cumulative_coupon"]
                )
                / level,
                redemption_contribution=(
                    frame.at[b, "cumulative_redemption_pnl"]
                    - frame.at[a, "cumulative_redemption_pnl"]
                )
                / level,
                priced=valid,
                twelve_lines=full,
            )
        )
    return pd.DataFrame(
        rows,
        columns=[
            "day",
            "previous_day",
            "joint_days",
            "calendar_days",
            "published_level",
            "funded_lines",
            "cash_weight",
            "gross_proxy_level",
            "proxy_gross_return",
            "proxy_net_return",
            "fee_effect",
            "sspa_return",
            "active_return",
            "contractual_net_return",
            "coupon_contribution",
            "redemption_contribution",
            "priced",
            "twelve_lines",
        ],
    )


def tracking(frame):
    priced = frame[frame.priced & frame.joint_days.eq(1)]
    valid = priced.loc[priced.twelve_lines.astype(bool)]
    out = {
        "official_matched_intervals": len(frame),
        "eligible_one_session_intervals": len(valid),
        "priced_one_session_intervals_including_cash": len(priced),
        "tracking_error_including_uninvested_cash": None,
        "multi_session_intervals": int(frame.joint_days.gt(1).sum()),
        "unpriced_intervals": int((~frame.priced.astype(bool)).sum()),
        "underinvested_intervals": int((~frame.twelve_lines.astype(bool)).sum()),
    }
    if len(priced) > 1:
        from qis.portfolio.risk.ex_post_tracking_error import compute_te_ir_errors

        pairs = priced.set_index("day")
        diffs = pd.DataFrame(
            {
                "including_cash": pairs.active_return,
                "fully_funded": pairs.active_return.where(pairs.twelve_lines),
                "contractual": (pairs.contractual_net_return - pairs.sspa_return).where(
                    pairs.twelve_lines
                ),
            }
        ).asfreq("B")
        errors, _ = compute_te_ir_errors(diffs.loc[:, diffs.count().ge(2)])
        errors = errors.reindex(diffs.columns)
        out["tracking_error_including_uninvested_cash"] = float(errors.including_cash)
        out["tracking_error"] = float(errors.fully_funded)
        out["contractual_tracking_error"] = float(errors.contractual)
    if len(valid) > 1:
        out.update(
            correlation=float(valid.proxy_net_return.corr(valid.sspa_return)),
            beta=float(
                valid.proxy_net_return.cov(valid.sspa_return) / valid.sspa_return.var()
            )
            if valid.sspa_return.var() > 0
            else None,
            mean_active_bp_per_session=float(valid.active_return.mean() * 1e4),
        )
    return out


def noise_adjustment(positions, alternate):
    """Same issued holdings and initial coupons. Reprice only the surviving redemption."""
    other = {(r["label"], r["issue"]): r for r in alternate}
    differences = {}
    for row in positions.itertuples():
        delta = 0.0
        if row.issue != row.day and row.day != row.payment:
            alt = other.get((row.label, row.issue))
            delta = np.nan
            if alt and alt["status"] in ("ok", "fixed"):
                delta = row.units * (alt["redemption"] - row.redemption_pv)
        differences[row.label] = differences.get(row.label, 0.0) + delta
    return differences


def dealer_comparison(path, issues):
    """Matched contract schedule, currency, underlyings, monitoring and payout."""
    q = pd.read_csv(path, dtype={"day": str, "fixing": str, "payment": str})
    fields = [
        "day",
        "label",
        "fixing",
        "payment",
        "basket",
        "currency",
        "strike",
        "barrier",
        "monitoring",
        "coupon_timing",
    ]
    for c in [*fields, "dealer_coupon"]:
        if c not in q:
            raise ValueError(f"Missing dealer column {c}")
    terms = issues.loc[issues.issued].assign(
        basket="SPX/SX5E/NKY", currency="USD", strike=1.0, coupon_timing="maturity"
    )
    terms["barrier"] = terms.label.map({k: v[0] for k, v in TIERS.items()})
    terms["monitoring"] = terms.label.map(
        {k: "continuous" if v[1] else "maturity" for k, v in TIERS.items()}
    )
    matches = q.merge(
        terms[fields + ["coupon"]],
        on=fields,
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    matches["dealer_less_model"] = matches.dealer_coupon - matches.coupon
    return matches


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def vintage_reconciliation(positions, market, lows):
    if positions.empty:
        return positions.copy(), {}
    both = positions[positions.label.isin(["medium_70", "maturity_70"])]
    for issue, vintage in both.groupby("issue", sort=True):
        if vintage.label.nunique() != 2:
            continue
        payment = vintage.payment.iloc[0]
        terminal = vintage[vintage.day.eq(payment)]
        if len(terminal) != 2 or terminal.report_value.isna().any():
            continue
        fixing = pd.Timestamp(vintage.fixing.iloc[0])
        s0 = market.raw.loc[issue, list(NAMES)].to_numpy(float)
        terminal_ratio = min(market.raw.loc[fixing, list(NAMES)].to_numpy(float) / s0)
        min_ratio = min(
            lows.loc[
                (lows.index > pd.Timestamp(issue)) & (lows.index <= fixing),
                [n + "_PX_LOW" for n in NAMES],
            ]
            .min()
            .to_numpy(float)
            / s0
        )
        for row in terminal.itertuples():
            hit = terminal_ratio <= 0.70 or (
                row.label == "medium_70" and min_ratio <= 0.70
            )
            actual = row.coupon + 1 - max(0.0, 1 - terminal_ratio) * hit
            if not np.isclose(actual, row.report_value, atol=1e-12):
                raise ArithmeticError(
                    "Vintage settlement failed independent observed-payoff reconciliation"
                )
        vintage = vintage.copy()
        vintage["change_in_value"] = vintage.groupby("label").report_value.diff()
        vintage["change_in_coupon"] = vintage.groupby("label").coupon_accrued.diff()
        vintage["change_in_redemption"] = vintage.groupby("label").redemption_pnl.diff()
        return vintage, {
            "issue": issue,
            "payment": payment,
            "terminal_worst_ratio": float(terminal_ratio),
            "minimum_observed_local_low_ratio": float(min_ratio),
            "unavailable_daily_marks": int(vintage.report_value.isna().sum()),
        }
    return both.iloc[:0], {}


def publish(market, lows, low_hash, dates, args, fit_key, key, noise_key):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source = market.sources.loc[dates, [*VOL_COLS, *FWD_COLS, "rate"]]
    coverage = pd.DataFrame(index=dates)
    coverage["last_observed_input_day"] = source.max(axis=1)
    coverage["oldest_used_quote_day"] = source.min(axis=1)
    coverage["unavailable_quotes"] = source.isna().sum(axis=1)
    coverage["carried_quotes"] = source.lt(source.index.to_series(), axis=0).sum(axis=1)
    coverage["oldest_quote_age_days"] = (
        coverage.index.to_series() - coverage.oldest_used_quote_day
    ).dt.days
    coverage["missing_native_spots"] = (
        market.panel.loc[dates, list(NAMES)].isna().sum(axis=1)
    )
    weekly = cached_risk(market, args.work)
    risk_days = pd.DatetimeIndex(sorted(weekly))
    cutoff = risk_days.get_indexer(dates, method="pad")
    coverage["weekly_risk_cutoff"] = [
        risk_days[i] if i >= 0 else pd.NaT for i in cutoff
    ]
    native = market.raw.reindex(market.panel.index)[[*NAMES,"EURUSD","USDJPY"]]
    observed_days = native.index[native.gt(0).all(axis=1)].to_series()
    weekly_last_close = observed_days.resample("W-FRI").last()
    coverage["weekly_risk_last_observed_close"] = coverage.weekly_risk_cutoff.map(weekly_last_close)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        coverage[f"rho_{NAMES[i]}_{NAMES[j]}"] = [
            weekly[risk_days[k]][0][i, j] if k >= 0 else np.nan for k in cutoff
        ]
    with database(args.work) as db:
        daily, positions, issues = run_ledger(db, key, dates, set(market.rolls))
        alts = {}
        failed_fits = []
        pos_by_day = positions.groupby("day") if len(positions) else None
        for table_day in dates:
            day = table_day.date().isoformat()
            fit = json.loads(
                db.execute(
                    "SELECT data FROM fits WHERE key=? AND day=?", (fit_key, day)
                ).fetchone()[0]
            )
            for n in NAMES:
                coverage.loc[table_day, n + "_fit"] = fit[n]["status"]
                if fit[n]["status"] != "ok":
                    fields = [
                        f"{n}_180_F",
                        *[c for c in VOL_COLS if c.startswith(n + "_")],
                    ]
                    observations = source.loc[table_day, fields]
                    failed_fits.append(
                        dict(
                            day=day,
                            name=n,
                            status=fit[n]["status"],
                            diagnostic=fit[n].get("detail", fit[n]["status"]),
                            inputs_carried=int((observations < table_day).sum()),
                            inputs_missing=int(observations.isna().sum()),
                            refined_iv_bp=fit[n].get("fine_iv_bp", np.nan),
                        )
                    )
                coverage.loc[table_day, n + "_refined_iv_bp"] = fit[n].get(
                    "fine_iv_bp", np.nan
                )
            if table_day >= SSPA_START:
                item = db.execute(
                    "SELECT data FROM marks WHERE key=? AND day=?", (noise_key, day)
                ).fetchone()
                if item:
                    p = (
                        pos_by_day.get_group(day)
                        if pos_by_day is not None and day in pos_by_day.groups
                        else positions
                    )
                    alts[day] = noise_adjustment(p, json.loads(item[0])["rows"])
    pd.DataFrame(
        failed_fits,
        columns=[
            "day",
            "name",
            "status",
            "diagnostic",
            "inputs_carried",
            "inputs_missing",
            "refined_iv_bp",
        ],
    ).to_csv(output / "failed_fits.csv", index=False)
    monitoring = {label: "synchronized continuous" if continuous else "maturity only"
                  for label,(_,continuous) in TIERS.items()}
    daily["monitoring"] = daily.label.map(monitoring)
    daily["mark_convention"] = "original coupon accrual plus redemption P&L"
    daily["latest_curve_quote_day"] = pd.to_datetime(daily.day).map(coverage.last_observed_input_day)
    daily.to_csv(output / "daily_attribution.csv", index=False)
    issues["monitoring_clock"] = issues.label.map(monitoring)
    issues.to_csv(output / "issuance_coupons.csv", index=False)
    paid, settlement_checks = audit_settlements(market, lows, positions, issues)
    paid.to_csv(output / "realized_settlements.csv", index=False)
    wide = daily.pivot(index="day", columns="label", values=["nav", "daily_return"])
    wide.columns = [label + "_" + field for field, label in wide.columns]
    wide.to_csv(output / "daily_indices.csv")
    coverage.index.name = "day"
    status = daily.pivot(index="day", columns="label", values="status").add_suffix(
        "_status"
    )
    status.index = pd.to_datetime(status.index)
    coverage = coverage.join(status)
    if len(positions):
        p = positions.copy()
        p["day"] = pd.to_datetime(p.day)
        widths = p.pivot_table(
            index="day", columns="label", values="width_bp", aggfunc="max"
        )
        coverage = coverage.join(widths.add_suffix("_max_bridge_width_bp"))
        failures = (
            p[~p.status.isin(["ok", "fixed"])]
            .groupby(["day", "label"])
            .size()
            .unstack()
        )
        counts = (
            failures.reindex(index=dates, columns=list(TIERS)).fillna(0).astype(int)
        )
        coverage = coverage.join(counts.add_suffix("_uncertified_live_notes"))
    market_flags = daily.drop_duplicates("day").set_index("day").market_status
    market_flags.index = pd.to_datetime(market_flags.index)
    coverage["market_status"] = market_flags
    coverage.to_csv(output / "coverage.csv")
    vintage, check = vintage_reconciliation(positions, market, lows)
    vintage.to_csv(output / "one_vintage_70.csv", index=False)
    single = compare_single_marks(
        market, args.work, fit_key, positions, args.paths, args.seed
    )
    single.to_csv(output / "standalone_marks.csv", index=False)
    if len(single):
        check["single_note_marks_checked"] = len(single)
        check["max_single_note_difference_bp"] = float(single.difference_bp.abs().max())
    first_funded = {}
    for label, g in daily.groupby("label"):
        full = g.loc[g.lines.eq(12), "day"]
        first_funded[label] = full.iloc[0] if len(full) else None
    comparator = daily.loc[daily.label.eq("maturity_70")].set_index("day").copy()
    comparator.index = pd.to_datetime(comparator.index)
    matched = benchmark_intervals(comparator, market.raw.SSPA)
    # Accumulate net drawdown only within a verified contiguous matched chain.
    if len(matched):
        matched["eligible_chain"] = (~(matched.priced & matched.twelve_lines)).cumsum()
        for col, ret in [("proxy", "proxy_net_return"), ("benchmark", "sspa_return")]:
            eligible = matched.priced & matched.twelve_lines
            growth = (
                (1 + matched[ret].where(eligible))
                .groupby(matched.eligible_chain)
                .cumprod()
            )
            high = growth.groupby(matched.eligible_chain).cummax().clip(lower=1.0)
            matched[col + "_drawdown"] = growth / high - 1
    matched.to_csv(output / "sspa_matched.csv", index=False)
    metrics = tracking(matched)
    levels = (
        pd.concat(
            [comparator.nav.rename("proxy"), market.raw.SSPA.rename("benchmark")],
            axis=1,
            join="inner",
        )
        .loc[SSPA_START:]
        .dropna()
    )
    levels = levels[levels.benchmark.gt(0)]
    if len(levels) > 1:
        endpoint = levels.iloc[-1] / levels.iloc[0] - 1
        observed_dd = (levels / levels.cummax() - 1).min()
        metrics["common_observed_levels_including_cash"] = dict(
            first=str(levels.index[0].date()),
            last=str(levels.index[-1].date()),
            count=len(levels),
            gross_proxy_return=endpoint.proxy,
            published_sspa_return=endpoint.benchmark,
            gross_proxy_drawdown=observed_dd.proxy,
            published_sspa_drawdown=observed_dd.benchmark,
        )
    if len(matched):
        metrics.update(
            worst_observed_proxy_chain_drawdown=matched.proxy_drawdown.min(),
            worst_observed_benchmark_chain_drawdown=matched.benchmark_drawdown.min(),
        )
    noise = daily.loc[
        daily.day.ge(str(SSPA_START.date())), ["day", "label", "nav", "lines"]
    ].copy()
    noise["alternate_nav"] = [
        r.nav + alts[r.day].get(r.label, 0.0) if r.day in alts else np.nan
        for r in noise.itertuples()
    ]
    for col in ["nav", "alternate_nav"]:
        noise[col + "_return"] = noise.groupby("label")[col].pct_change(
            fill_method=None
        )
    noise["return_difference"] = noise.nav_return - noise.alternate_nav_return
    noise.to_csv(output / "seed_noise.csv", index=False)
    priced_days = set(
        matched.loc[matched.priced & matched.joint_days.eq(1), "day"].astype(str)
    )
    all_seed_pairs = noise.loc[
        noise.label.eq("maturity_70") & noise.day.isin(priced_days), "return_difference"
    ].dropna()
    metrics["seed_pairs_including_cash"] = len(all_seed_pairs)
    metrics["annualized_return_noise_including_cash"] = all_seed_pairs.std() * np.sqrt(
        252 / 2
    )
    eligible_dates = set(
        matched.loc[
            matched.priced & matched.twelve_lines & matched.joint_days.eq(1), "day"
        ].astype(str)
    )
    residual = noise.loc[
        noise.label.eq("maturity_70") & noise.day.isin(eligible_dates),
        ["day", "return_difference"],
    ].dropna()
    metrics["independent_seed_observations"] = len(residual)
    metrics["annualized_single_seed_return_noise"] = (
        residual.return_difference.std() * np.sqrt(252 / 2)
    )
    if len(residual):
        joined = matched.set_index(matched.day.astype(str)).join(
            residual.set_index("day")
        )
        paired = joined.dropna(subset=["return_difference"])
        metrics["primary_te_on_seed_pairs"] = paired.active_return.std() * np.sqrt(252)
        metrics["alternate_te_on_seed_pairs"] = (
            paired.active_return - paired.return_difference
        ).std() * np.sqrt(252)
    comparison = "No matched auction or dealer quotes supplied"
    if args.dealer_quotes:
        dealer = dealer_comparison(args.dealer_quotes, issues)
        dealer.to_csv(output / "dealer_coupons.csv", index=False)
        comparison = (
            f"{dealer.coupon.notna().sum()} matched dealer quotes out of {len(dealer)}"
        )
    first_by_name = {}
    for name in NAMES:
        columns = [
            name,
            f"{name}_180_F",
            *[c for c in VOL_COLS if c.startswith(name + "_")],
        ]
        native = market.raw[columns]
        first = native.where(native.gt(0)).dropna().index.min()
        first_by_name[name] = str(first.date()) if pd.notna(first) else None
    required = [*NAMES, *VOL_COLS, *FWD_COLS, "rate"]
    ready = market.panel.loc[market.first_smile :, required].notna().all(axis=1)
    ready &= risk_days.get_indexer(ready.index, method="pad") >= 0
    complete_date = ready[ready].index.min()
    manifest = dict(
        packages=package_identity(),
        market_sha256=market.cache_hash,
        lows_sha256=low_hash,
        fit_key=fit_key,
        price_key=key,
        noise_key=noise_key,
        paths=args.paths,
        seed=args.seed,
        noise_seed=args.noise_seed,
        first_complete_observed_smile=str(market.first_smile.date()),
        first_complete_dated_market_inputs=str(complete_date.date())
        if pd.notna(complete_date)
        else None,
        first_observed_spot_forward_and_five_vols_by_name=first_by_name,
        first_eligible_issue=str(dates[0].date()),
        asof_end=str(dates[-1].date()),
        joint_sessions=len(dates),
        first_twelve_funded=first_funded,
        official_sspa_start=str(SSPA_START.date()),
        first_joint_sspa_print=str(matched.previous_day.iloc[0].date())
        if len(matched)
        else None,
        first_official_sspa_match=str(levels.index[0].date()) if len(levels) else None,
        last_official_sspa_match=str(levels.index[-1].date()) if len(levels) else None,
        issued=issues.groupby("label").issued.sum().astype(int).to_dict(),
        valid_marks=daily.groupby("label").nav.count().to_dict(),
        valid_daily_returns=daily.groupby("label").daily_return.count().to_dict(),
        fit_status_counts={
            name: coverage[name + "_fit"].value_counts().to_dict() for name in NAMES
        },
        skipped_issue_reasons={
            label: group.loc[~group.issued, "status"].value_counts().to_dict()
            for label, group in issues.groupby("label")
        },
        vintage_reconciliation=check,
        settlement_reconciliation=settlement_checks,
        sspa=metrics,
        dealer_comparison=comparison,
        economics={
            "currency": "USD quanto",
            "strike": 1,
            "sleeves": TIERS,
            "cash_rate": 0,
            "rate": "flat USD one-year Fed Funds OIS, then SOFR OIS from 2020-10-19",
            "fee": "1% ACT/365 on maturity comparator for net benchmark comparison",
            "fix_to_pay_joint_sessions": args.payment_lag,
            "max_quote_carry_calendar_days": args.carry_days,
            "local_vol": "five 180D spot strikes, weekly PDE, flat wings and time extrapolation",
            "simulation": "252 steps/year, synchronized continuous future clock, local historical lows",
            "dated_inputs": "native EOD fields, exact source intraday timestamps unavailable",
            "historical_weekly_risk": "52-return minimum; 52-week EWMA; 60% empirical + 40% all ones",
            "bridge": "1 face bp dependence budget, up to one shared correlated refinement",
        },
    )
    (output / "run_manifest.json").write_text(
        json.dumps(finite_json(manifest), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    build_summary(output)
    print(
        f"Wrote {len(dates)} historical dates and {len(matched)} benchmark intervals to {output}",
        flush=True,
    )
