"""Build the paper's USD 60/40 factsheet for the estimated six-month Nikkei replay."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

BENCH = "60/40"
NAMES = {
    BENCH: "USD 60/40 benchmark",
    "low_60": "BRC 60% continuous",
    "medium_70": "BRC 70% continuous",
    "high_80": "BRC 80% continuous",
    "maturity_70": "BRC 70% maturity-only",
    "accumulator_low": "Accumulator 0.5×",
    "accumulator_medium": "Accumulator 1.0×",
    "accumulator_high": "Accumulator 1.5×",
    "decumulator_low": "Decumulator 0.5×",
    "decumulator_medium": "Decumulator 1.0×",
    "decumulator_high": "Decumulator 1.5×",
}
INK, MUTED, TEAL, RULE = "#162f42", "#445b64", "#006c68", "#bcccd0"


def verified(path, expected):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"Archive checksum differs for {path}")
    return path


def inputs(rep):
    dated = rep / "validation_candidates/20261128"
    exhibits = dated / "stage5/estimated_6m_exhibits"
    replay = dated / "estimated_6m_replay"
    manifest = json.loads((exhibits / "manifest.json").read_text())
    audit = verified(
        replay / "audit.json", manifest["sources"]["estimated_stage4_audit"]
    )
    hashes = {
        key.replace("\\", "/"): digest
        for key, digest in json.loads(audit.read_text())["outputs"].items()
    }
    ledger = "estimated_6m/daily_indices.csv"
    daily = pd.read_csv(
        verified(replay / ledger, hashes[ledger]),
        usecols=[
            "date",
            "series",
            "composition",
            "nav",
            "nky_input_basis",
            "nav_reconstructed",
        ],
        parse_dates=["date"],
        float_precision="round_trip",
    ).query("composition == 'individual'")
    nav = daily.pivot(index="date", columns="series", values="nav").sort_index()
    if (
        set(nav.columns) != set(NAMES) - {BENCH}
        or nav.isna().any().any()
        or (nav <= 0).any().any()
    ):
        raise ValueError(
            "The estimated replay must supply ten complete, positive NAV histories."
        )
    key = ".market_cache/SPTGGUT_Index_PX_LAST.csv"
    bench = pd.read_csv(
        verified(rep / key, manifest["sources"]["replication_inputs"][key]),
        index_col="date",
        parse_dates=["date"],
        float_precision="round_trip",
    )["SPTGGUT Index"]
    panel = nav.join(bench.rename(BENCH), validate="one_to_one").loc[:, list(NAMES)]
    common = panel.dropna()
    if (common <= 0).any().any() or not np.isfinite(common).all().all():
        raise ValueError("Invalid benchmark or strategy levels on the common dates.")
    daily = daily[daily.date.isin(common.index)]
    if not daily.groupby("date").nky_input_basis.nunique().eq(1).all():
        raise ValueError("Quote provenance differs across portfolios on the same date.")
    methods = daily.drop_duplicates("date").nky_input_basis.value_counts()
    flags = daily.pivot(index="date", columns="series", values="nav_reconstructed")
    years = (common.index[-1] - common.index[0]).days / 365.25
    wealth = 100 * common / common.iloc[0]
    r = panel.pct_change(fill_method=None).dropna()
    metrics = pd.DataFrame(
        {
            "end": wealth.iloc[-1],
            "cagr": (wealth.iloc[-1] / 100) ** (1 / years) - 1,
            "vol": r.std() * np.sqrt(252),
            "dd": (wealth / wealth.cummax() - 1).min(),
            "te": r.sub(r[BENCH], axis=0).std() * np.sqrt(252),
            "beta": r.cov()[BENCH] / r[BENCH].var(),
        }
    )
    tab = "estimated_6m/saa_6040.csv"
    control = (
        pd.read_csv(verified(exhibits / tab, manifest["outputs"][tab]))
        .query("basis == 'zero_carry'")
        .set_index("series")
    )
    np.testing.assert_allclose(
        metrics.loc[control.index, ["cagr", "te", "beta"]],
        control[["strategy_cagr", "tracking_error", "beta"]],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        metrics.loc[BENCH, "cagr"], control.benchmark_cagr, atol=1e-12, rtol=0
    )
    if (
        not control.common_closes.eq(len(common)).all()
        or not control.adjacent_pairs.eq(len(r)).all()
    ):
        raise ValueError("Benchmark coverage differs from the allocation exhibit.")
    detail = "estimated_6m/factsheet_zero_carry.pdf"
    return (
        wealth,
        metrics,
        len(r),
        methods,
        flags,
        verified(exhibits / detail, manifest["outputs"][detail]),
    )


def overview(path, wealth, metrics, pairs, methods, flags):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")

    def text(x, y, value, size, color=INK, **kw):
        fig.text(x, y, value, fontsize=size, color=color, ha="left", va="top", **kw)

    def rule(y):
        fig.add_artist(
            Line2D([0.07, 0.93], [y, y], transform=fig.transFigure, color=RULE, lw=0.65)
        )

    start, end = wealth.index[[0, -1]]
    text(0.07, 0.956, "MULTI-ASSET FACTSHEET", 9, TEAL, weight="bold")
    fig.text(
        0.93,
        0.956,
        f"{start:%d %b %Y} – {end:%d %b %Y}",
        fontsize=9,
        color=MUTED,
        ha="right",
        va="top",
    )
    rule(0.932)
    text(0.07, 0.912, "Structured-product indices vs. 60/40", 22, weight="bold")
    text(
        0.07,
        0.868,
        "Estimated six-month Nikkei replay  ·  Gross USD returns  ·  Zero interest on cash",
        10,
        MUTED,
    )
    text(0.07, 0.817, "Growth of USD 100", 13, weight="bold")
    ax = fig.add_axes([0.117, 0.602, 0.80, 0.182])
    lines = [
        (BENCH, "60/40 benchmark", INK, "--"),
        ("medium_70", "70% continuous BRC", TEAL, "-"),
        ("accumulator_medium", "Accumulator 1.0×", "#4776a6", "-"),
        ("decumulator_medium", "Decumulator 1.0×", "#ad5a35", "-"),
    ]
    for k, label, color, style in lines:
        ax.plot(wealth.index, wealth[k], label=label, color=color, ls=style, lw=1.6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(labelsize=8, colors=MUTED, length=0, pad=5)
    ax.grid(axis="y", color="#dbe3e5", lw=0.65)
    ax.set_axisbelow(True)
    ax.set_xlim(start, end)
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.legend(
        *ax.get_legend_handles_labels(),
        bbox_to_anchor=(0.50, 0.573),
        loc="upper center",
        ncol=4,
        fontsize=8.1,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.9,
    )
    text(0.07, 0.528, "Performance and benchmark risk", 13, weight="bold")
    columns = [
        "Index",
        "End value",
        "Ann. return",
        "Ann. vol.",
        "Max. DD",
        "Tracking error",
        "Beta",
    ]
    rows = []
    for key, label in NAMES.items():
        v = metrics.loc[key]
        rows.append(
            [
                label,
                f"{v.end:,.2f}",
                f"{v.cagr:.2%}",
                f"{v.vol:.2%}",
                f"{v.dd:.2%}",
                "—" if key == BENCH else f"{v.te:.2%}",
                f"{v.beta:.2f}",
            ]
        )
    table_ax = fig.add_axes([0.07, 0.245, 0.86, 0.248])
    table_ax.axis("off")
    table = table_ax.table(
        cellText=rows,
        colLabels=columns,
        bbox=[0, 0, 1, 1],
        cellLoc="right",
        colLoc="right",
        colWidths=[0.257, 0.114, 0.143, 0.116, 0.12, 0.154, 0.096],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    for (i, j), cell in table.get_celld().items():
        cell.set_linewidth(0.4)
        cell.set_edgecolor("white")
        cell.PAD = 0.05
        cell.set_facecolor(
            INK
            if i == 0
            else ("#dcebe9" if i == 1 else "#eef3f4" if i % 2 == 0 else "white")
        )
        cell.get_text().set(
            color="white" if i == 0 else INK, weight="bold" if i in (0, 1) else "normal"
        )
        if j == 0:
            cell.get_text().set_ha("left")
    text(
        0.07,
        0.224,
        f"Annualized return uses elapsed calendar time. Volatility, tracking error and beta use {pairs:,} adjacent daily",
        8.4,
        MUTED,
    )
    text(
        0.07,
        0.207,
        "return pairs. Maximum drawdown uses the running peak on common closes. Page 2 gives weekly analytics.",
        8.4,
        MUTED,
    )
    rule(0.178)
    text(0.07, 0.163, "Coverage and valuation", 10, TEAL, weight="bold")
    text(
        0.07,
        0.141,
        f"The S&P Target Risk Balanced Total Return Index (SPTGGUT) and the strategies share {len(wealth):,} closes.",
        8.4,
    )
    text(
        0.07,
        0.124,
        f"Nikkei inputs used {int(methods['frozen_provisional']):,} archived smiles, {int(methods['carry'])} short carries and {int(methods['market_model']):,} model estimates.",
        8.4,
    )
    text(
        0.07,
        0.090,
        f"Across the ten indices, {int(flags.sum().sum()):,} NAVs on {int(flags.any(axis=1).sum()):,} common dates used a reconstructed position mark.",
        8.4,
    )
    text(
        0.07,
        0.073,
        "BRC denotes a barrier reverse convertible. Accumulator and decumulator multiples scale scheduled notional to capital.",
        8.4,
    )
    text(
        0.07,
        0.107,
        "The replay uses the archived 180-day forward. The historical six-month expiry and forward remain unverified.",
        8.4,
    )
    fig.savefig(path)
    plt.close(fig)


def build(rep, output):
    if pdf_library := os.environ.get("STAGE5_PDF_LIB"):
        sys.path.append(pdf_library)
    from pypdf import PdfReader, PdfWriter

    wealth, metrics, pairs, methods, flags, detail = inputs(rep)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        temp = Path(temporary)
        overview(temp / "overview.pdf", wealth, metrics, pairs, methods, flags)
        with PdfWriter() as writer:
            for page in (temp / "overview.pdf", detail):
                writer.append(str(page), import_outline=False)
            writer.add_metadata(
                {
                    "/Title": "Structured-product indices vs. 60/40 | Estimated six-month Nikkei replay"
                }
            )
            writer.write(str(temp / "factsheet.pdf"))
        if len(PdfReader(temp / "factsheet.pdf").pages) != 2:
            raise ValueError(
                "Expected the daily overview and the weekly QIS factsheet."
            )
        (temp / "factsheet.pdf").replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replication", type=Path, default=Path(__file__).resolve().parent
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(
        args.replication,
        args.output
        or args.replication.parent
        / "paper/figures/multi_asset_factsheet_estimated_6m.pdf",
    )
