"""Appendix D exhibits. Keep the production renderer's geometry and verify its original pixels."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib.colors import same_color
from PIL import Image

from ..direct_c.exhibits import SMILES
from .diagnostics import HERE, INDEX, MODELS, PNG, PROD, check, density

TEX = Path("tables/stationary_diagnostics.tex")
CSV = Path("stationary_diagnostics.csv")
REPORT = Path("REPORT.md")
OUTPUTS = [CSV, TEX, PNG, PNG.with_suffix(".pdf"), REPORT]
STYLES = {
    "Heston": ("#6B6B6B", "--", 1.1),
    "ExpOU": ("#658000", (0, (1.25, 1, 1.25, 3.1)), 1.45),
    "Linear": ("#00776C", (0, (8, 1.8)), 1.2),
    "Quadratic": ("#1F4E9A", "-", 1.6),
    "GARCH": ("#824993", (0, (1.65, 1.35)), 1.25),
    "ThreeHalves": ("#A12F52", "-.", 1.12),
}


def date(text):
    d = pd.Timestamp(text)
    return f"{d.day} {d:%b %Y}"


def draw(path, rows, laws, styles, title):
    # Capture the arrays passed to the production renderer without changing any source file.
    with (
        patch.multiple(density, FIGURE=path.with_suffix(""), STYLES=styles, panel_title=title),
        patch.object(density.plt, "close", wraps=density.plt.close) as close,
    ):
        limits = density.plot(rows, laws)
        fig = close.call_args.args[0]
    lines = {}
    for asset, ax in zip(density.EXAMPLES, fig.axes, strict=True):
        check(ax.get_title(loc="left") == title(asset), "Panel title")
        for line in ax.get_lines():
            lines[asset, line.get_label()] = line.get_xydata().copy()
    check(len(lines) == 24 and all(a.shape == (1601, 2) for a in lines.values()), "Missing curves")
    return limits, lines


def dash_pattern(style):
    """Compare the repeating sequence, independent of aliases and starting phase."""
    if not isinstance(style, str):
        return tuple(style[1])
    name = {"-": "solid", "--": "dashed", ":": "dotted", "-.": "dashdot"}.get(style, style)
    return () if name == "solid" else tuple(rcParams[f"lines.{name}_pattern"])


def check_styles():
    check(len({s[1] for s in STYLES.values()}) == 6, "Repeated line pattern")
    for model, (colour, pattern, _) in STYLES.items():
        for other, (other_colour, other_pattern, *_) in SMILES.items():
            if other == model:
                continue
            check(not same_color(colour, other_colour), f"{model} uses the {other} smile colour")
            check(
                dash_pattern(pattern) != dash_pattern(other_pattern),
                f"{model} uses the {other} smile pattern",
            )


def figure(target, rows, laws):
    titles = {
        r["asset"]: f"{r['asset']}, {date(r['sample_start'])} to {date(r['sample_end'])}"
        for r in rows
    }
    check_styles()
    with TemporaryDirectory(dir=HERE) as tmp:
        original = Path(tmp) / "original.png"
        bounds, old = draw(original, rows, laws, density.STYLES, density.panel_title)
        with Image.open(original) as replay, Image.open(PROD / PNG) as frozen:
            check(
                np.array_equal(np.asarray(replay), np.asarray(frozen)), "K5 production pixel replay"
            )
    new_bounds, new = draw(target / PNG, rows, laws, STYLES, titles.__getitem__)
    check(bounds == new_bounds and old.keys() == new.keys(), "K5 bounds or labels")
    for key, pairs in old.items():
        np.testing.assert_array_equal(pairs, new[key])
    return dict(
        curves=len(old),
        pairs=sum(len(v) for v in new.values()),
        original_pixels_equal=True,
        max_abs_xy_change=0.0,
        titles=titles,
    )


def table(df):
    rows = df.set_index(["asset", "model"])
    names = list(INDEX)
    cells = [
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Kolmogorov distances (unitless, from zero to one). "
        r"Normal compares stationary $\log\sigma$ with a Gaussian of the same mean and variance. "
        r"In the observed row it compares the empirical log index with its own matched Gaussian. "
        r"Index compares the stationary log index, including the fitted 30-day map and Gaussian "
        r"measurement noise, with the empirical log index. "
        r"The first 21 observations initialise each filter. Scored samples are "
        + ", ".join(
            f"{INDEX[a]} ({date(rows.loc[(a, 'Observed'), 'score_start'])} to "
            f"{date(rows.loc[(a, 'Observed'), 'sample_end'])})"
            for a in names[:-1]
        )
        + f" and BTC DVOL ({date(rows.loc[('BTC', 'Observed'), 'score_start'])} to "
        + f"{date(rows.loc[('BTC', 'Observed'), 'sample_end'])}). "
        + r"Bloomberg supplies VIX, GVZ and VXTLT. Deribit supplies BTC DVOL at 08:00 UTC.}",
        r"\label{tab:stationary-diagnostics}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}\toprule",
        "Specification & " + " & ".join(r"\multicolumn{2}{c}{" + a + "}" for a in names) + r"\\",
        "".join(r"\cmidrule(lr){" + f"{i}-{i + 1}" + "}" for i in (2, 4, 6, 8)),
        " & " + " & ".join(["Normal", "Index"] * 4) + r"\\\midrule",
    ]
    for model in (*MODELS, "Observed"):
        if model == "Observed":
            cells.append(r"\midrule")
        line = [rows.loc[("SPXW", model), "specification"]]
        for asset in names:
            entry = rows.loc[asset, model]
            line.extend(
                [
                    f"{entry.normal_distance:.3f}",
                    "" if model == "Observed" else f"{entry.index_distance:.3f}",
                ]
            )
        cells.append(" & ".join(line) + r" \\")
    cells.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(cells) + "\n"


if __name__ == "__main__":
    from .diagnostics import compute

    frame, data, curves = compute()
    print(figure(HERE, data, curves))
    print(table(frame))
