"""Build manuscript tables from the two frozen panel stages, using medians of transformed values."""

from enum import Enum
from pathlib import Path
import json
from hashlib import sha256
import pandas as pd
import numpy as np

from papers.robust_volatility_models_2026.replication.own_speed_panel_20261220 import history

src = history.HERE
work = Path(__file__).resolve().parent
out = work / "tables"


class Locals(Enum):
    COMPACT = "compact"


def run_local(local=Locals.COMPACT):
    if local != Locals.COMPACT:
        raise ValueError(local)
    out.mkdir(exist_ok=True)
    hashes = json.loads((src / "run_record.json").read_bytes())["outputs_sha256_relative_to_here"]

    def raw(f):
        buf = (src / f).read_bytes()
        assert sha256(buf).hexdigest() == hashes[f], f
        return buf

    def read(f):
        return json.loads(raw(f))

    models = {
        "Heston": "Heston",
        "Gaussian": "Signed Gaussian",
        "ExpOU": "Exponential OU",
        "Linear": "Linear LogSV",
        "Quadratic": "Quadratic LogSV",
        "GARCH": "GARCH diffusion",
        "ThreeHalves": "3/2",
    }
    assets = {"SPX": 9, "GLD": 9, "TLT": 10, "BTC": 10}
    names = ["historical-panel-compact", "option-panel-compact", "binding-constraints"]
    for fn in ["historical.csv", "parameters.csv"]:
        raw(fn)
    h = pd.read_csv(src / "historical.csv", float_precision="round_trip")
    o = pd.read_csv(src / "parameters.csv", float_precision="round_trip").query("fit=='own'").copy()
    fits = read("fits.json")["fits"]
    keys = ["asset", "market", "model", "date"]
    assert len(h) == len(o) == len(fits) == 266
    paired = h.merge(o, on=keys, validate="one_to_one", suffixes=("_hist", "_opt"))
    assert len(paired) == 266 and (paired.speed_hist == paired.speed_opt).all()
    assert (h.end < h.date).all()
    h["stationary_rms_pct"] = 100 * h.historical_rms
    o["stationary_rms_pct"] = 100 * o.rms
    h["D"] = h.nu.fillna(h.v)
    o["D"] = o.total_volvol
    o["rho"] = o.correlation
    o["sigma0_pct"] = 100 * o.sigma_0
    h["K"] = h.speed

    def history_tags(r):
        tags = []
        sel = r["runs"][r["selected_start"] - 1]
        assert sel["success"]
        for nm, x, (lo, hi) in zip(r["optimizer_fields"], sel["x"], r["bounds"], strict=True):
            tol = 1.0e-8 if lo is None or hi is None else 1e-4 * (hi - lo)
            if lo is not None and x - lo < tol:
                tags.append(nm + ".lower")
            if hi is not None and hi - x < tol:
                tags.append(nm + ".upper")
        if r["model"] == "GARCH" and 0.9999 - r["moment_usage"] < 1e-6:
            tags.append("usage.upper")
        return tags

    histmap = {
        "kappa_Q.lower": "kappa_Q_min",
        "c_Q_excess.lower": "c_Q_min",
        "historical_Q_margin_times_020.lower": "pricing_margin_min",
        "usage.upper": "moment",
    }
    omap = {
        "feller_usage.upper": "Feller",
        "usage.upper": "moment",
        "beta.upper": "zero_leverage",
        "theta.lower": "level_min",
        "target_vol.lower": "level_min",
        "target_vol.upper": "level_max",
        "rho.lower": "rho_min",
        "rho.upper": "rho_max",
        "volvol.lower": "loading_min",
    }
    events = []
    for row in h.itertuples():
        f = fits[row.market + "/" + row.model]
        r = read(row.history_file)
        assert f["status"] == "validated" and f["model"] == r["model"] == row.model
        assert f["own_speed"] == r["speed"] == row.K
        tag1 = history_tags(r)
        tag2 = f["active_limits"]
        outtag = [omap[k] if v != "martingale" else "zero_leverage" for k, v in tag2.items()]
        for stage, tags in [("historical", [histmap[k] for k in tag1]), ("option", outtag)]:
            events.append(
                dict(
                    model=row.model,
                    asset=row.asset,
                    date=row.date,
                    stage=stage,
                    any_hit=int(bool(tags)),
                    **{k: 1 for k in tags},
                )
            )
    e = pd.DataFrame(events).fillna(0)
    e["index_map"] = e[["kappa_Q_min", "c_Q_min", "pricing_margin_min"]].max(axis=1)
    conditions = [
        "any_hit",
        "moment",
        "index_map",
        "kappa_Q_min",
        "c_Q_min",
        "pricing_margin_min",
        "Feller",
        "zero_leverage",
        "level_min",
        "level_max",
        "rho_min",
        "rho_max",
        "loading_min",
    ]

    def counts(frame, stage, m, asset):
        sub = frame[frame.stage == stage]
        if m != "All":
            sub = sub[sub.model == m]
        if asset != "All":
            sub = sub[sub.asset == asset]
        assert len(sub) == (7 if m == "All" else 1) * (38 if asset == "All" else assets[asset])
        return {
            "stage": stage,
            "model": models.get(m, m),
            "asset": asset,
            "fits": len(sub),
            **{k: int(sub[k].sum()) for k in conditions},
        }

    detail = pd.DataFrame(
        [
            counts(e, s, m, a)
            for s in ("historical", "option")
            for m in [*models, "All"]
            for a in ["All", *assets]
        ]
    )
    for k in conditions:
        detail[k + "_pct"] = 100 * detail[k] / detail.fits
    detail.to_csv(out / (names[2] + ".csv"), index=False, lineterminator="\n")

    def serialize(idx, head, rows, notes):
        body = head[head.index(r"\setlength{\tabcolsep}") :] + "\n".join(rows)
        tail = r"""
\bottomrule
\end{tabular*}
\endgroup
"""
        text = (
            r"""\begin{table}[htbp]\centering
\begingroup\footnotesize
"""
            + body
            + tail
            + r"\caption{"
            + notes
            + r"}"
            + "\n"
            + r"\label{tab:"
            + labels[idx]
            + r"}\end{table}"
            + "\n"
        )
        (out / (names[idx] + ".tex")).write_text(text, encoding="utf8", newline="\n")

    labels = ["historical-panel-medians", "option-panel-medians", "binding-constraint-frequency"]
    ks = h.query("model=='Quadratic'").groupby("asset")[["kappa1", "kappa2"]].median()
    kpairs = [f"$({k1:.2f},{k2:.2f})$" for k1, k2 in ks.loc[list(assets)].values]
    hnote = (
        r"Median historical parameters by asset (surface counts in parentheses). "
        r"Annual speed $K=\kappa$, with $K=a$ for 3/2 and "
        r"$K=\kappa_1+\kappa_2\theta_P$ for quadratic LogSV. "
        r"Stationary RMS volatility $100\sqrt{\mathbb{E}_P[V]}$ in annual percent, "
        r"shock correlation $\rho$ and diffusion coefficient "
        r"$D=\nu$ or $v$ (LogSV) in model units. "
        r"Median $(\kappa_1,\kappa_2)$ pairs in asset order "
        + ", ".join(kpairs[:-1])
        + " and "
        + kpairs[-1]
        + "."
    )
    onote = (
        r"Median option parameters at each model's own historical speeds "
        r"(Table~\ref{tab:historical-panel-medians}). Initial volatility $\sigma_0$ and stationary "
        r"RMS volatility $100\sqrt{\mathbb{E}_Q[V]}$ in annual percent, shock correlation "
        r"$\rho$ and diffusion coefficient $D=\nu$ or $v$ (LogSV) in model units."
    )
    for idx, frame in enumerate((h, o)):
        first = "K" if idx == 0 else "sigma0_pct"
        cols = [first, "stationary_rms_pct", "rho", "D"]
        assert np.isfinite(frame[cols]).all().all()
        rows = []
        data = []
        for m, name in models.items():
            fields = []
            for a, n in assets.items():
                block = frame[(frame.asset == a) & (frame.model == m)]
                assert len(block) == block.date.nunique() == n
                vals = block[cols].median()
                entry = dict(model=name, asset=a, surfaces=n, **vals.to_dict())
                if idx == 0 and m == "Quadratic":
                    entry.update(ks.loc[a].to_dict())
                data.append(entry)
                fields.extend(
                    [
                        f"{vals[first]:.2f}" if idx == 0 else f"{vals[first]:.1f}",
                        f"{vals.stationary_rms_pct:.1f}",
                        "$" + f"{vals.rho:z.2f}" + "$",
                        f"{vals.D:.2f}",
                    ]
                )
            rows.append(name + " & " + " & ".join(fields) + r" \\")
        pd.DataFrame(data).to_csv(out / (names[idx] + ".csv"), index=False, lineterminator="\n")
        variables = [r"$K$" if idx == 0 else r"$\sigma_0$", "RMS", r"$\rho$", "$D$"]
        top = (
            r"""\setlength{\tabcolsep}{1.3pt}
\renewcommand{\arraystretch}{1.04}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{\hspace{8pt}}rrrr@{\hspace{8pt}}rrrr@{\hspace{8pt}}rrrr@{}}
\toprule
& \multicolumn{4}{c}{SPX (9)} & \multicolumn{4}{c}{GLD (9)}
& \multicolumn{4}{c}{TLT (10)} & \multicolumn{4}{c}{BTC (10)}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}
Model & """
            + " & ".join(variables * 4)
            + r"""\\
\midrule
"""
        )
        serialize(idx, top, rows, (hnote, onote)[idx])

    ctop = r"""\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.02}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccr@{\hspace{10pt}}ccccccr@{}}
\toprule
& \multicolumn{3}{c}{Historical estimation} & \multicolumn{7}{c}{Option calibration}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-11}
Model & Moment & Index & Any (\%) & Feller & Moment & Zero & Level & $\rho$ & Loading & Any (\%)\\
\midrule
"""
    crows = []
    for m in [*models, "All"]:
        name = models.get(m, m)
        ix = detail[(detail.model == name) & (detail.asset == "All")].set_index("stage")
        a, b = ix.loc["historical"], ix.loc["option"]

        def any_cell(r):
            return f"{int(r.any_hit)} ({r.any_hit_pct:.1f})"

        def val(n):
            return str(int(n)) if n else "0"

        def pair(lo, hi):
            return f"{int(lo)} / {int(hi)}"

        if m == "All":
            crows.append(r"\midrule")
            name = "All 266 fits"
        crows.append(
            " & ".join(
                [
                    name,
                    val(a.moment),
                    val(a.index_map),
                    any_cell(a),
                    val(b.Feller),
                    val(b.moment),
                    val(b.zero_leverage),
                    pair(b.level_min, b.level_max),
                    pair(b.rho_min, b.rho_max),
                    val(b.loading_min),
                    any_cell(b),
                ]
            )
            + r" \\"
        )
    cnote = (
        r"Binding constraints across 38 surfaces per model. Index, the lower bound on the "
        r"historical index "
        r"coefficient or pricing margin (quadratic LogSV, 29 exact and one near zero). "
        r"Moment, the second-moment limit for variance. Zero, the "
        r"martingale limit at zero leverage. Level and $\rho$, lower / upper bounds excluding "
        r"zero leverage. Loading, the diffusion floor. Any, distinct fits with at least one "
        r"binding limit (percentage in parentheses). Tolerances of $10^{-4}$ of the range for "
        r"box bounds, $10^{-8}$ for one-sided bounds and $10^{-6}$ for Feller and moment ratios."
    )
    serialize(2, ctop, crows, cnote)


if __name__ == "__main__":
    run_local()
