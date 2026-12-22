"""Reproduce the matched monthly sign table (tab:cboe-panel) without editing the paper."""

from __future__ import annotations

import argparse
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MANUSCRIPT = HERE.parents[1] / "paper" / "robust_volatility_models.tex"
SKEWS = [f"skew{i}_pp" for i in range(1, 5)]
VALUES = ["beta", "low", "high", *SKEWS]
SIGNS = ("beta_positive", "skew_positive", "both_positive", "strict_positive")
HEADINGS = {
    "A": "Cboe volatility indices",
    "B": "Deribit volatility indices",
    "C": "Additional single stocks with 30-day at-the-money implied volatility",
}
# Panel, reference asset, volatility series, option root, in manuscript order.
SERIES = (
    ("A", "SPX", "VIX", "SPXW"),
    ("A", "RTY", "RVX", "RUTW"),
    ("A", "NDX", "VXN", "NDXP"),
    ("A", "INDU", "VXD", "DJX"),
    ("A", "EEM", "VXEEM", "EEM"),
    ("A", "EFA", "VXEFA", "EFA"),
    ("A", "EWZ", "VXEWZ", "EWZ"),
    ("A", "GLD", "GVZ", "GLD"),
    ("A", "USO", "OVX", "USO"),
    ("A", "TLT", "VXTLT", "TLT"),
    ("A", "AAPL", "VXAPL", "AAPL"),
    ("A", "AMZN", "VXAZN", "AMZN"),
    ("B", "BTC", "BTC DVOL", "BTC"),
    ("B", "ETH", "ETH DVOL", "ETH"),
    ("C", "AMD", "ATM IV", "AMD"),
    ("C", "META", "ATM IV", "META"),
    ("C", "MSFT", "ATM IV", "MSFT"),
    ("C", "NVDA", "ATM IV", "NVDA"),
    ("C", "TSLA", "ATM IV", "TSLA"),
)


def observations(indices: pd.DataFrame, stocks: pd.DataFrame) -> pd.DataFrame:
    """Match one direct option root per asset and classify complete months from numeric data."""
    direct = indices.loc[indices.proxy.eq(False)]
    blocks = []
    for panel, asset, series, symbol in SERIES:
        if panel == "C":
            rows = stocks.loc[stocks.symbol.eq(symbol)].copy()
        else:
            rows = direct.loc[
                direct["index"].eq(series) & direct.reference.eq(asset) & direct.symbol.eq(symbol)
            ].copy()
        rows["date"] = pd.to_datetime(rows.date, errors="raise")
        if rows.date.isna().any() or rows.date.dt.to_period("M").duplicated().any():
            raise ValueError(f"{asset}: missing date or duplicate month")
        if not rows.date.between("2016-01-01", "2026-10-28").all():
            raise ValueError(f"{asset}: date outside the paper sample")
        if panel != "C":
            label = rows.date - pd.Timedelta(days=int(panel == "B"))
            if not pd.to_datetime(rows.slope_label).eq(label).all():
                raise ValueError(f"{asset}: incorrect slope date")
        complete = rows[VALUES].notna().all(axis=1)
        if "class" in rows and not complete.eq(rows["class"].ne("unavailable")).all():
            raise ValueError(f"{asset}: saved eligibility disagrees with the numerical fields")
        used = rows.loc[complete].sort_values("date")
        if used.empty:
            raise ValueError(f"{asset}: no eligible monthly observations for {symbol}")
        if panel == "B":
            quotes = pd.to_datetime(used.timestamp, utc=True)
            expected = used.date.dt.tz_localize("UTC") + pd.Timedelta(hours=8)
            if not quotes.eq(expected).all():
                raise ValueError(f"{asset}: expected a Deribit quote at 08:00 UTC")
        valid_band = used.beta.between(used.low, used.high)
        if not np.isfinite(used[VALUES]).all().all() or not valid_band.all():
            raise ValueError(f"{asset}: nonfinite observation or invalid confidence band")
        block = used[["date", *VALUES]].assign(
            panel=panel, asset=asset, iv_series=series, option_symbol=symbol
        )
        block["beta_positive"] = block.beta.gt(0)
        block["skew_positive"] = block[SKEWS].gt(0).all(axis=1)
        block["both_positive"] = block.beta_positive & block.skew_positive
        block["strict_positive"] = block.both_positive & block.low.gt(0)
        if "class" in used and not block.strict_positive.eq(used["class"].eq("positive")).all():
            raise ValueError(f"{asset}: saved classification disagrees with Strict")
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def summarize(monthly: pd.DataFrame) -> pd.DataFrame:
    """Count the four signs on the same eligible month-ends within each asset."""
    keys = ["panel", "asset", "iv_series", "option_symbol"]
    grouped = monthly.groupby(keys, sort=False)
    result = grouped.date.agg(first_month="min", last_month="max", N="size")
    for key in ("first_month", "last_month"):
        result[key] = result[key].dt.strftime("%Y-%m")
    for key in SIGNS:
        result[key + "_n"] = grouped[key].sum()
    for key in SIGNS:
        result[key + "_pct"] = 100 * result[key + "_n"] / result.N
    return result.reset_index()


_HEADER = r"""\begin{table}[tbp]
\centering
\caption{Positive historical level betas and positive implied-volatility skews by asset.}
\label{tab:cboe-panel}
\small\setlength{\tabcolsep}{3.5pt}
\renewcommand{\arraystretch}{1.07}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrr@{}}
\toprule
Asset & Vol.\ series & First--last & $N$ & $b_t>0$ & Skew $+$ & \textbf{Both} & Strict \\
\midrule"""

_FOOTER = (
    r"""\bottomrule
\end{tabular*}\par\smallskip
\begin{minipage}{\linewidth}\footnotesize
Each row uses its own $N$ monthly observations with a level beta and four eligible option skews.
Dates are month/year. Entries after $N$ are counts with percentages of $N$ in parentheses.
The level beta $b_t$ is the span-65 slope in~\eqref{eq:level-beta-regression}.
Skew $+$ requires positive call-minus-put implied-volatility differences at all four
expiries nearest 12, 30, 60 and 90 days, using the call and put closest to 0.25 in absolute forward
delta at each expiry. \textit{Both} counts months satisfying both sign conditions. """
    r"""\textit{Strict} also requires
the lower endpoint of the pointwise 95\% Newey--West band for $b_t$ to exceed zero.
Panel C uses 30-day at-the-money implied volatility (ATM IV). The final US observation
is 28 October 2026 where available. For the 08:00 UTC Deribit observations we use the
most recent completed daily DVOL close.
\end{minipage}
\end{table}"""
)


def render(summary: pd.DataFrame) -> str:
    """Render the self-contained LaTeX float without reading any manuscript values."""
    lines = [_HEADER]
    for panel, title in HEADINGS.items():
        if panel != "A":
            lines.append(r"\addlinespace[4pt]")
        lines.append(r"\multicolumn{8}{@{}l}{\itshape " + panel + ". " + title + r"}\\")
        lines.append(r"\addlinespace[1pt]")
        for row in summary.loc[summary.panel.eq(panel)].to_dict("records"):
            span = "--".join(
                pd.Timestamp(row[k]).strftime("%m/%y") for k in ("first_month", "last_month")
            )
            cells = [row["asset"], row["iv_series"], span, str(row["N"])]
            for key in SIGNS:
                cells.append(f"{row[key + '_n']} ({row[key + '_pct']:.1f})")
            lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, _FOOTER, ""])


def check_manuscript(tex: str, path: Path) -> None:
    """Require a single matching table, including the notes, allowing native line endings."""
    paper = path.read_text(encoding="utf-8")
    if paper.count(r"\label{tab:cboe-panel}") != 1 or tex.strip() not in paper:
        raise ValueError(f"Generated tab:cboe-panel differs from {path}")


class Locals(Enum):
    MONTHLY = "monthly"
    CHAINS = "chains"


def run_local(
    local: Locals = Locals.MONTHLY,
    *,
    input_dir: Path = RESULTS,
    output_dir: Path = RESULTS / "cboe_panel",
    check: bool = False,
) -> None:
    """Build from the two monthly files or first reconstruct them from the local archives."""
    if local == Locals.CHAINS:
        from .rebuild import rebuild

        input_dir = output_dir / "snapshots"
        rebuild(input_dir, SERIES)
    frames = []
    for name in ("monthly_panel.csv", "atm30/monthly_detail.csv"):
        path = input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Supply {path} or use --from-chains with the offline archives")
        frames.append(pd.read_csv(path, float_precision="round_trip"))
    monthly = observations(*frames)
    summary = summarize(monthly)
    tex = render(summary)
    output_dir.mkdir(exist_ok=True, parents=True)
    monthly.to_csv(output_dir / "observations.csv", index=False, lineterminator="\n")
    summary.to_csv(output_dir / "cboe_panel.csv", index=False, lineterminator="\n")
    (output_dir / "cboe_panel.tex").write_text(tex, encoding="utf-8", newline="\n")
    print(f"{len(summary)} assets, {len(monthly)} eligible asset-months in {output_dir}")
    if check:
        check_manuscript(tex, MANUSCRIPT)
        print("Verified tab:cboe-panel against the manuscript")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-chains", action="store_true", help="Rebuild from offline archives")
    source.add_argument("--input-dir", type=Path, default=RESULTS, help="Monthly CSV directory")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "cboe_panel")
    parser.add_argument("--check", action="store_true", help="Compare with the embedded table")
    args = parser.parse_args()
    run_local(
        local=Locals.CHAINS if args.from_chains else Locals.MONTHLY,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        check=args.check,
    )
