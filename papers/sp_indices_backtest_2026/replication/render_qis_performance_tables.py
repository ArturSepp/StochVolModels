"""Rebuild the white paper's three benchmark-relative QIS tables from archived USD NAVs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import qis

from render_estimated_multi_asset_factsheet import BENCH, NAMES
from render_sspa_continuous import verify


STRATEGIES = [name for name in NAMES if name != BENCH]
SSPA = "SSPA BRC USD"
SSPA_START = pd.Timestamp("2024-08-30")  # Solactive index guideline, section 1.3
YEAR_END = pd.Timestamp("2019-12-31")
SSPA_STRATEGIES = ["medium_70", *(s for s in STRATEGIES if s.startswith(("accumulator_", "decumulator_")))]

# Headers follow the installed QIS weekly factsheet column set, with compact print labels.
STAT_HEADERS = {
    qis.PerfStat.TOTAL_RETURN: ("Total", True),
    qis.PerfStat.PA_RETURN: ("Ann.", True),
    qis.PerfStat.VOL: ("Vol.", True),
    qis.PerfStat.SHARPE_RF0: ("Sharpe", False),
    qis.PerfStat.MAX_DD: ("DD", True),
    qis.PerfStat.MAX_DD_VOL: ("DD/vol.", False),
    qis.PerfStat.SKEWNESS: ("Skew", False),
    qis.PerfStat.ALPHA_AN: (r"$\alpha$", True),
    qis.PerfStat.BETA: (r"$\beta$", False),
    qis.PerfStat.R2: (r"$R^2$", True),
    qis.PerfStat.ALPHA_PVALUE: (r"$p_\alpha$", False),
}


def common_panel(history, benchmark, columns):
    navs = history.pivot(index="date", columns="series", values="nav").loc[:, columns].sort_index()
    if not np.isfinite(navs).all().all() or (navs <= 0).any().any():
        raise ValueError("Missing or invalid strategy NAV in the source history")
    observed = benchmark.dropna().sort_index()
    if not np.isfinite(observed).all() or (observed <= 0).any():
        raise ValueError(f"Invalid observed {benchmark.name} level")
    panel = observed.to_frame().join(navs, how="inner", validate="one_to_one")
    if len(panel) < 2:
        raise ValueError(f"Insufficient shared dates for {benchmark.name}")
    return panel


def input_panels(rep):
    frozen_dir = rep / "recovered_history"
    frozen_path = frozen_dir / "daily_indices.csv"
    frozen_receipt = json.loads((frozen_dir / "run_manifest.json").read_text())
    verify(frozen_path, frozen_receipt["outputs"][frozen_path.name])
    frozen = pd.read_csv(frozen_path, usecols=["date", "series", "nav"], parse_dates=["date"],
                         float_precision="round_trip")
    receipt = rep / "validation_candidates/20261128/stage5/estimated_6m_exhibits/manifest.json"
    balanced_key = ".market_cache/SPTGGUT_Index_PX_LAST.csv"
    verify(rep / balanced_key, json.loads(receipt.read_text())["sources"]["replication_inputs"][balanced_key])
    balanced = pd.read_csv(rep / balanced_key, index_col="date", parse_dates=["date"],
                           float_precision="round_trip")["SPTGGUT Index"].rename(BENCH)
    full = common_panel(frozen, balanced, STRATEGIES)
    opening = full.index.asof(YEAR_END)
    if pd.isna(opening) or opening.year != YEAR_END.year:
        raise ValueError("Missing common year-end opening level")

    receipt = rep / "validation_candidates/20261205/sspa_usd/manifest.json"
    sources = json.loads(receipt.read_text())["source_paths_relative_to_replication"]
    fee_key = "validation_candidates/20261203/embedded_fee_2pct/estimated_6m/daily.parquet"
    market_key = ".market_cache/market.csv"
    for key in (fee_key, market_key):
        verify(rep / key, sources[key])
    candidate = pd.read_parquet(rep / fee_key, columns=["date", "series", "basis", "composition", "nav"])
    candidate = candidate.query("basis == 'cash_backed' and composition == 'individual'")
    market = pd.read_csv(rep / market_key, usecols=["date", "SSPA"], index_col="date",
                         parse_dates=["date"], float_precision="round_trip")["SSPA"].rename(SSPA)
    sspa = common_panel(candidate, market, SSPA_STRATEGIES).loc[SSPA_START:]
    if sspa.index[0] != SSPA_START:
        raise ValueError("Missing the published SSPA starting close")
    return full, full.loc[opening:], sspa


def qis_table(panel, benchmark):
    options = qis.fetch_default_report_kwargs(time_period=qis.TimePeriod(panel.index[0], panel.index[-1]),
                                              reporting_frequency=qis.ReportingFrequency.WEEKLY,
                                              add_rates_data=False)
    table = qis.compute_ra_perf_table_with_benchmark(prices=panel, benchmark=benchmark,
                                                     perf_params=options["perf_params"])
    columns = tuple(options["perf_columns"])
    if columns != tuple(STAT_HEADERS):
        raise ValueError("The QIS weekly factsheet columns have changed")
    result = table.loc[panel.columns, [stat.to_str() for stat in columns]].copy()
    result.columns = list(columns)
    if not np.isfinite(result).all().all():
        raise ValueError(f"Non-finite QIS performance statistic for {benchmark}")
    np.testing.assert_allclose(result[qis.PerfStat.TOTAL_RETURN], panel.iloc[-1] / panel.iloc[0] - 1,
                               rtol=0, atol=1e-11)
    return result


def row_label(key):
    if key == BENCH:
        return "USD 60/40"
    if key == SSPA:
        return SSPA
    return (NAMES[key].replace(" continuous", "").replace(" maturity-only", " (mat.)")
            .replace("Accumulator", "Acc.").replace("Decumulator", "Dec.")
            .replace("%", r"\%").replace("×", r"$\times$"))


def format_table(panel, benchmark, title, label):
    values = qis_table(panel, benchmark)
    start, end = panel.index[[0, -1]]
    dates = f"{start:%d %b %Y} to {end:%d %b %Y}"
    lines = [r"\begin{table}[!ht]", r"\centering", r"\caption{" + title + r"}\label{tab:" + label + "}",
             r"{\footnotesize " + dates + rf" $\cdot$ {len(panel):,} common closes" + r"\par}\smallskip",
             r"{\fontsize{8.4}{10.4}\selectfont\setlength{\tabcolsep}{2.4pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrrr@{}}\toprule",
             r" & \multicolumn{7}{c}{Performance and risk} & \multicolumn{4}{c}{Relative to " +
             row_label(benchmark) + r"} \\",
             r"\cmidrule(lr){2-8}\cmidrule(l){9-12}",
             "USD index & " + " & ".join(header for header, _ in STAT_HEADERS.values()) + r" \\",
             " & " + " & ".join(r"(\%)" if percent else "" for _, percent in STAT_HEADERS.values()) + r" \\",
             r"\midrule"]
    for key, row in values.iterrows():
        fields = []
        for stat, (_, percent) in STAT_HEADERS.items():
            value = row[stat] * (100 if percent else 1)
            digits = 1 if percent and stat != qis.PerfStat.ALPHA_AN else 2
            # The benchmark's own intercept has no significance test.
            if key == benchmark and stat == qis.PerfStat.ALPHA_PVALUE:
                formatted = "---"
            elif stat == qis.PerfStat.ALPHA_PVALUE and value < .01:
                formatted = "$<0.01$"
            else:
                formatted = f"{value:.{digits}f}"
                if float(formatted) == 0:
                    formatted = f"{0:.{digits}f}"
            fields.append(formatted)
        lines.append(row_label(key) + " & " + " & ".join(fields) + r" \\")
        if key == benchmark:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule\end{tabular*}}", r"\end{table}"])
    return "\n".join(lines)


def render(replication, paper):
    full, recent, sspa = input_panels(replication)
    definitions = [
        ("raFrozenFull", full, BENCH, "Frozen gross USD returns against 60/40 since inception", "rafull"),
        ("raFrozenRecent", recent, BENCH, "Frozen gross USD returns against 60/40 since year-end 2019", "rarecent"),
        ("raSspa", sspa, SSPA, "Risk-adjusted performance since SSPA benchmark inception", "rasspa"),
    ]
    blocks = []
    for macro, panel, benchmark, title, label in definitions:
        blocks.append(r"\newcommand{\%s}{%%" % macro + "\n" + format_table(panel, benchmark, title, label) + "\n}")
    (paper / "qis_performance_tables.tex").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", type=Path, default=project / "replication")
    parser.add_argument("--paper", type=Path, default=project / "paper")
    args = parser.parse_args()
    render(args.replication, args.paper)

