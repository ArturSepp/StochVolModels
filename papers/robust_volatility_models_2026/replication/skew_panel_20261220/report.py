"""Summarise the original GLD screen across the volatility-index panel."""

import pandas as pd

from .fetch import HISTORY_START
from .scan import CACHED, EXTRA, CRYPTO, OUT, PROXIES, REFS, dates


def sample_checks(direct: list[pd.DataFrame]) -> list[str]:
    panel = pd.concat(direct, ignore_index=True)
    assert not panel.duplicated(["symbol", "date"]).any()
    flags = pd.DataFrame(
        dict(
            beta_pos=panel.beta > 0,
            skew_pos=panel.skew_class == "positive",
            skew_neg=panel.skew_class == "negative",
            joint_pos=panel["class"] == "positive",
            joint_neg=panel["class"] == "negative",
            other=panel["class"] == "mixed",
        )
    )
    series = pd.concat([panel[["symbol", "date"]], flags], axis=1)
    coverage = panel.pivot(index="date", columns="symbol", values="class")
    coverage = coverage.reindex(dates("GVZ").index).rename_axis("date")
    coverage.to_csv(OUT / "common_months.csv", na_rep="unavailable")
    compare = ["GLD", "TLT", "USO", "SPXW"]
    same = coverage[compare].dropna()
    same.to_csv(OUT / "matched_four_dates.csv")
    windows = [
        (
            "since_2020",
            series.loc[series.date >= pd.Timestamp(HISTORY_START)],
            list(coverage.columns),
        ),
        (
            "matched_four",
            series.loc[series.date.isin(same.index) & series.symbol.isin(compare)],
            compare,
        ),
    ]
    summary = []
    for stem, frame, roots in windows:
        counts = frame.groupby("symbol")[list(flags.columns)].sum().reindex(roots, fill_value=0)
        counts.insert(0, "N", counts.joint_pos + counts.joint_neg + counts.other)
        if stem == "matched_four":
            assert counts.N.eq(len(same)).all()
        counts.to_csv(OUT / f"{stem}.csv")
        summary.append(counts)
    lines = [
        "## Comparing dates across assets",
        "",
        f"Of the {len(coverage)} scheduled US dates, {len(coverage.dropna())} pass the screen "
        f"for every one of the {len(coverage.columns)} US underlyings. "
        "The file common_months.csv records eligibility and classification by date. "
        "The file since_2020.csv applies the same 82 candidate dates to each US underlying, "
        "with a separate denominator for each.",
        "",
        f"Gold, Treasury bonds, oil and the S&P 500 all qualify on {len(same)} identical dates. "
        "The following counts use just these dates. See matched_four_dates.csv for the dates "
        "and matched_four.csv for all sign counts.",
        "",
        "| Options | N | Slope > 0 | Skew + | Joint + | Joint − | Other |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for root, item in summary[1].iterrows():
        lines.append(
            f"| {root} | {item.N} | {item.beta_pos} | {item.skew_pos} | "
            f"{item.joint_pos} | {item.joint_neg} | {item.other} |"
        )
    lines.extend(
        [
            "",
            "On these dates the slope is often positive for TLT and USO, but the two "
            "conditions rarely hold together. Gold stands out even on identical dates. "
            "Use the comparison as a description of these selected months. The sign of the "
            "historical slope alone does not determine the sign of an option smile.",
            "",
        ]
    )
    return lines


def generate() -> None:
    missing = [s for s in (CACHED | EXTRA) if not (OUT / f"{s}_3pp.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Run scan and normalize for {missing}")
    results = []
    monthly = []
    direct = []
    for index, ref in REFS.items():
        symbols = [
            s
            for s, code in (CACHED | EXTRA).items()
            if index == code and (OUT / f"{s}_3pp.csv").exists()
        ]
        primary = [s for s in symbols if s not in PROXIES] or [None]
        for s in primary + [s for s in symbols if s in PROXIES]:
            calendar = dates(index)
            d = dict(
                index=index,
                reference=ref,
                root=s or "—",
                proxy=s in PROXIES,
                target_dates=len(calendar),
                beta_positive_all=int((calendar.beta > 0).sum()),
            )
            results.append(d)
            if s is None:
                continue
            x = pd.read_csv(OUT / f"{s}_3pp.csv", parse_dates=["date", "slope_label"])
            assert list(x.date) == list(calendar.index)
            monthly.append(x.assign(proxy=s in PROXIES))
            assert (x.slope_label == x.date - pd.Timedelta(days=int(s in CRYPTO))).all()
            z = x.loc[x["class"] != "unavailable"].copy()
            if z.empty:
                d["N"] = 0
                d["snapshots"] = x.timestamp.notna().sum()
                continue
            if s not in CRYPTO | PROXIES:
                direct.append(z)
            skew = z[[f"skew{i}_pp" for i in range(1, 5)]]
            p = (skew > 0).all(axis=1)
            n = (skew < 0).all(axis=1)
            jp = p & (z.low > 0)
            jn = n & (z.high < 0)
            assert (jp == (z["class"] == "positive")).all()
            assert (jn == (z["class"] == "negative")).all()
            tight = z.max_delta_error <= 0.05
            d.update(
                first=z.date.min().date(),
                last=z.date.max().date(),
                snapshots=x.timestamp.notna().sum(),
                N=len(z),
                skew_pos=p.sum(),
                skew_neg=n.sum(),
                beta_pos=(z.beta > 0).sum(),
                band_pos=(z.low > 0).sum(),
                band_neg=(z.high < 0).sum(),
                joint_pos=jp.sum(),
                joint_neg=jn.sum(),
                other=len(z) - jp.sum() - jn.sum(),
                tight=tight.sum(),
                tight_pos=(jp & tight).sum(),
                tight_neg=(jn & tight).sum(),
                median_max_delta_gap=z.max_delta_error.median(),
            )
            for k in ("skew_pos", "skew_neg", "joint_pos", "joint_neg", "beta_pos"):
                d[k + "_pct"] = 100 * d[k] / len(z)
    pd.DataFrame(results).to_csv(OUT / "skew_panel.csv", index=False, float_format="%.6g")
    common = set.intersection(*(set(z.date) for z in direct))
    windows = sample_checks(direct)
    all_months = pd.concat(monthly, ignore_index=True)
    all_months.to_csv(OUT / "monthly_panel.csv", index=False)
    annual = (
        all_months.groupby(
            ["index", "symbol", "proxy", all_months.date.dt.year.rename("year"), "class"]
        )
        .size()
        .unstack(fill_value=0)
    )
    annual["N"] = annual.positive + annual.negative + annual.mixed
    annual.to_csv(OUT / "annual_counts.csv")
    tex = [
        r"\begin{table}[tbp]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Month-end option skews and observed leverage. Skew signs require "
        r"the same sign at all four expiries. Joint signs also require the pointwise "
        r"95\% band of the span-65 slope to lie entirely on that side of zero. "
        r"The last five columns are percentages of the $N$ eligible dates in each row. "
        r"$b_t>0$ uses the point estimate alone. Dashes indicate "
        r"unavailable estimates.}",
        r"\label{tab:skew-panel}",
        r"\begin{tabular}{@{}llllrrrrrr@{}}\toprule",
        r" & & & & & & \multicolumn{2}{c}{Skew} & \multicolumn{2}{c}{Joint}\\",
        r"\cmidrule(lr){7-8}\cmidrule(l){9-10}",
        r"Index & Ref. & Root & First--last & $N$ & $b_t>0$ & $+$ & $-$ & $+$ & $-$\\\midrule",
    ]
    md = [
        "# Month-end implied skews and observed leverage",
        "",
        "Gold has the most frequent joint positive sign among the US assets. "
        "Across the equity indices the joint negative sign predominates. "
        "For a model intended to cover gold across regimes, allow either sign of "
        "spot–volatility dependence. For bonds and oil, check the option smile directly "
        "before inferring its direction from realised co-movement.",
        "",
    ]
    for group in (False, True):
        group_rows = [d for d in results if d["proxy"] == group]
        if not group:
            assert len(group_rows) == len(REFS)
        if group:
            tex.append(
                r"\midrule\multicolumn{10}{@{}l}{\textit{Proxy checks with the "
                r"original index slopes}}\\"
            )
        md.extend(
            [
                "## Proxy checks" if group else "## Matched underlyings",
                "",
                "| Index | Reference | Options | First to last usable | N | "
                "Slope > 0 | Skew + | Skew − | Joint + | Joint − | Other |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for d in group_rows:
            ids = [d["index"], d["reference"], d["root"]]
            if d["root"] == "BTC":
                tex.append(r"\midrule")
            if d.get("N", 0) > 0:
                keys = ["beta_pos", "skew_pos", "skew_neg", "joint_pos", "joint_neg"]
                vals = [f"{d[k + '_pct']:.1f}" for k in keys]
                counts = [f"{d[k]} ({pct}%)" for k, pct in zip(keys, vals)]
                period = f"{d['first']:%m/%y}--{d['last']:%m/%y}"
                t = ids + [period, str(d["N"])] + vals
                m = (
                    ids
                    + [f"{d['first']:%Y-%m} to {d['last']:%Y-%m}", str(d["N"])]
                    + counts
                    + [str(d["other"])]
                )
            else:
                count = "0" if "N" in d else "—"
                t = ids + ["—", count] + ["—"] * 5
                m = ids + ["—", count] + ["—"] * 6
            tex.append(" & ".join(t).replace("—", "---") + r" \\")
            md.append("| " + " | ".join(m) + " |")
        md.append("")
    tex.extend(
        [
            r"\bottomrule\end{tabular}\par\smallskip",
            r"\begin{minipage}{.98\linewidth}\footnotesize "
            r"US options use ThetaData end-of-day quotes through 28 October 2026 "
            r"(partial month). The archive starts in January 2016. The new RUTW, NDXP, "
            r"DJX, EFA and DIA series start in January 2020. "
            r"Deribit quotes at 08:00 UTC through April 2024 "
            r"use the preceding DVOL close. The skew is call minus put implied volatility "
            r"using the call and put nearest absolute forward delta 0.25 at each of "
            r"four listed expiries nearest 12, 30, 60 and 90 days. Dates are month/year. "
            r"All other sign combinations make up the balance.\end{minipage}",
            r"\end{table}",
        ]
    )
    (OUT / "skew_panel.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    md.extend(
        [
            "[Seven-stock OCA comparison](atm30/stock_atm30.md)",
            "",
            "## Interpretation and data",
            "",
            "The slope column counts positive point estimates on the eligible month-ends. "
            "Skew + and − require all four call-minus-put midpoint IV "
            "differences to have the indicated sign. "
            "Joint + and − also require the pointwise 95% Newey–West band of "
            "the span-65 slope to exclude zero "
            "on the same side. Other covers all remaining eligible dates. A "
            "dash denotes missing history. "
            "Each denominator counts eligible months, distinct from the daily "
            "positive slope share in the paper.",
            "",
            "The US schedule uses January 2016 through 28 October 2026, "
            "including a partial final month. "
            "We use the 11 December 2026 OCA archive and new ThetaData EOD chains for "
            "EFA, RUTW, NDXP, DJX and DIA from January 2020 "
            "(82 dates per root under the available subscription), assigning "
            "the report to its New York date. "
            "SPXW uses the ThetaData history without Cboe backfill. The proxy "
            "checks keep the original return and slope "
            "series. IWM, QQQ and DIA are ETFs.",
            "",
            "The [ThetaData EOD specification]"
            "(https://thetadata.net/docs/operations/option_history_eod.html) "
            "identifies created as the report generation time. In November 2025 through "
            "February 2026 the RUTW reports have separate timestamps for calls "
            "and puts. The conversion uses the later report timestamp for each pair after "
            "checking the same trading date, one after-close report per side and identical "
            "strike and expiry sets. Raw times are preserved.",
            "",
            "OCA estimates each forward and discount from put–call parity. "
            "Use 16:00 New York time for the PM-settled RUTW and NDXP contracts "
            "and 09:30 for the AM-settled DJX contracts. See the "
            "[Cboe Russell 2000 specifications]"
            "(https://www.cboe.com/tradable-products/ftse-russell/russell-2000-index-options/), "
            "[Nasdaq NDXP factsheet](https://www.nasdaq.com/NDX_NDXP_Factsheet) and "
            "[Cboe DJX specifications](https://www.cboe.com/tradable_products/dow_jones/"
            "dow_jones_industrial_average_options/specifications).",
            "",
            "DJX and EFA have few qualifying months, so their percentages are descriptive only. "
            "DIA is shown separately to assess Dow exposure without pooling ETF and index options. "
            "The nearest-delta rule can select quotes far from 0.25 on high-volatility assets. "
            "Check the sensitivity counts below before interpreting crypto or oil signs.",
            "",
            "The Deribit archive via Tardis overlaps DVOL at 36 month-ends "
            "before screening, May 2021 to April 2024. "
            "At 08:00 UTC on the last calendar day, use the candle labelled "
            "the previous day, closed at 00:00 UTC.",
            "",
            "We use two-sided OTM quotes with positive discount and a spread "
            "at most three volatility points. "
            "Absolute log-moneyness must be at most 0.15 and at most 2.25 "
            "midpoint standard deviations. "
            "Each expiry needs both sides and at least six eligible quotes. "
            "From 7–120 days select distinct expiries "
            "nearest 12, 30, 60 and 90 days in that order. Keep up to 25 "
            "evenly spaced strikes plus the nearest forward "
            "strike. Select the call and put closest to absolute forward Black "
            "delta 0.25 on each expiry. No interpolation.",
            "",
            *windows,
            "## Sensitivity to the distance from 25 delta",
            "",
            "Require all eight selected absolute deltas between 0.20 and 0.30. "
            "The main panel retains the original GLD rule.",
            "",
            "| Options | Original N | Within range | Joint + | Joint − |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for d in results:
        if d.get("N", 0) > 0:
            md.append(
                f"| {d['root']} | {d['N']} | {d['tight']} | {d['tight_pos']} | {d['tight_neg']} |"
            )
    md.extend(
        [
            "",
            "## Interpolated 25-delta check",
            "",
            "For delta_check.csv hold the dates and four expiries fixed. Use all screened "
            "OTM quotes before thinning and drop the 0.15 log-strike cap. Keep the spread "
            "and standardised moneyness limits. Interpolate midpoint IV linearly between "
            "adjacent strikes in absolute delta, with no extrapolation. The bracketed column "
            "counts dates with both sides at all four expiries. The paired counts in that "
            "file compare the two rules on that common set.",
            "",
            "Across the eligible GLD months with both measures, the joint classification "
            "changes twice. Both approaches distinguish gold from the equity indices. "
            "Interpret exact frequencies for the smaller crypto samples cautiously.",
            "",
            "The monthly_panel.csv file contains every scheduled observation, the four skews, "
            "actual deltas, slope band, class and reason for exclusion. See annual_counts.csv "
            "for the annual pattern by symbol. The proxy flag separates alternative option roots.",
            "",
            "## Reproduction",
            "",
            "With the paper environment, OCA archives, saved slope tables, and original "
            "GLD scan available, run from the StochVolModels root with src on PYTHONPATH. "
            "Set $PythonExe to the SVM interpreter and $OcaPython to the OCA interpreter "
            "with the official ThetaData client. The fetch step needs an entitled account. "
            "Skip it for a replay with the archived raw records.",
            "",
            "~~~powershell",
            "& $PythonExe -B -m "
            "papers.robust_volatility_models_2026.replication.skew_panel_20261220.scan",
            "& $OcaPython -B "
            "papers/robust_volatility_models_2026/replication/skew_panel_20261220/fetch.py "
            "--prompt",
            "& $PythonExe -B -m "
            "papers.robust_volatility_models_2026.replication.skew_panel_20261220.normalize",
            "& $PythonExe -B -m "
            "papers.robust_volatility_models_2026.replication.skew_panel_20261220.delta_check",
            "& $PythonExe -B -m "
            "papers.robust_volatility_models_2026.replication.skew_panel_20261220.report",
            "~~~",
        ]
    )
    (OUT / "skew_panel.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Matched US series", len(direct), "Common dates", len(common))


if __name__ == "__main__":
    generate()
