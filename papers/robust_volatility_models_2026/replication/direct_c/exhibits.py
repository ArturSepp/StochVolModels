"""Generate native-drift tables and figures. Never write the author's manuscript or figure tree."""

from __future__ import annotations
from contextlib import redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from enum import Enum
import numpy as np
import pandas as pd

from . import panel
from .panel import (
    BASE,
    HERE,
    PAPER,
    FITS,
    NAME,
    FLOOR,
    TOL,
    historical,
    hf,
    core,
    check,
    read,
    write,
    csv,
    fit,
    sim,
    compare,
)
from ..warmup_21_20261221 import densities as laws
from ..warmup_exhibits_20261221 import tables as t, diagnostics as diag

res, free = t.res, t.free
TAB = HERE / "tables"
FIG = HERE / "figures"
RECORD = HERE / "exhibit_record.json"
save = t.save
text = t.text


def history_laws(hist):
    """Check all 266 invariant laws. The two example figures use unrounded historical estimates."""
    with TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        (work / "tables").mkdir()
        for r in hist[hist.example].itertuples():
            file = historical(r.asset, r.date, r.model)
            target = work / "histories" / r.asset.lower() / r.date / r.model / "history.json"
            target.parent.mkdir(parents=True)
            target.write_bytes(file.read_bytes())
        with patch.object(laws, "HERE", work):
            cells = laws.table()
        save(TAB / "filter_estimates.tex", text(work / "tables/filter_estimates.tex"))

    def lookup(case, model):
        return historical(case["asset"], case["date"], model)

    with (
        patch.object(laws, "HERE", HERE),
        patch.object(laws.h, "dest", lookup),
        res.ex.plt.rc_context(),
    ):
        frame, stats = laws.densities()
    check(stats["laws"] == 266 and cells > 100, "History validation")
    frame = frame.rename(
        columns={k: k.replace("old_", "pre_warmup_") for k in frame if k.startswith("old_")}
    )
    frame.to_csv(HERE / "stationary_summary.csv", index=False)
    return dict(printed_cells=cells, **stats)


def limits(hist, fits):
    """A shape limit and a zero index coefficient have different economic meanings."""
    events = []
    for r in hist.itertuples():
        h = read(historical(r.asset, r.date, r.model))
        opt = fits[r.market + "/" + r.model]
        if r.model == NAME:
            s = h["stationary"]["alpha"]
            m = h["index_stationary"]["alpha"]
            q = opt["stationary"]["alpha"]
            p = h["parameters"]
            check(min(s, m, q) >= FLOOR - 1e-12, r.market)
            cmin = max(fit.hf.LOW, fit.lower_c(p["nu"], fit.DELTA, p["rho"]))
            index = p["c_Q"] - cmin <= 1e-8
            shape = s <= FLOOR + TOL
            check(("alpha.lower" in opt["active_limits"]) == (q <= FLOOR + TOL), r.market)
            moment = False
        else:
            tags = []
            sel = h["runs"][h["selected_start"] - 1]
            check(sel["success"], r.market)
            for k, x, (lo, hi) in zip(h["optimizer_fields"], sel["x"], h["bounds"], strict=True):
                tol = 1e-8 if lo is None or hi is None else 1e-4 * (hi - lo)
                if lo is not None and x - lo < tol:
                    tags.append(k)
            index = bool(set(tags) & {"kappa_Q", "c_Q_excess", "historical_Q_margin_times_020"})
            moment = r.model == "GARCH" and 0.9999 - h["moment_usage"] < 1e-6
            s = m = q = None
            shape = False
        events.append(
            dict(
                asset=r.asset,
                market=r.market,
                date=r.date,
                model=r.model,
                alpha_P=s,
                alpha_index=m,
                alpha_option=q,
                index_floor=int(index),
                garch_moment=int(moment),
                physical_shape=int(shape),
                option_shape=int("alpha.lower" in opt["active_limits"]),
                interior=int(not bool(opt["active_limits"])),
                limits=", ".join(opt["active_limits"] or {}),
            )
        )
    detail = pd.DataFrame(events)
    detail.to_csv(TAB / "limits_by_fit.csv", index=False)
    counts = detail.groupby("model")[
        ["index_floor", "garch_moment", "physical_shape", "option_shape", "interior"]
    ].sum()
    counts.to_csv(TAB / "limits_by_model.csv")
    return detail, dict(
        histFits=str(len(hist)),
        histIndexBinds=str(detail.index_floor.sum()),
        garchHistMomentBinds=str(detail.garch_moment.sum()),
    )


def medians(data):
    params = t.analyse.parameters({}, data).query("fit=='own'").copy()
    params["sigma0_pct"] = 100 * params.sigma_0
    params["stationary_rms_pct"] = 100 * params.rms
    params["rho"] = params.correlation
    params["D"] = params.total_volvol
    params.to_csv(HERE / "parameters.csv", index=False)
    # Keep actual coordinates for each 3/2 option vector even in the compact input data.
    cols = ["sigma0_pct", "stationary_rms_pct", "rho", "D"]
    lines = []
    rows = []
    for key, label in diag.NAMES.items():
        cells = [label]
        for asset, count in fit.ASSETS.items():
            part = params[(params.model == key) & (params.asset == asset)]
            check(len(part) == count and np.isfinite(part[cols]).all().all(), (key, asset))
            v = part[cols].median()
            rows.append(dict(model=label, asset=asset, surfaces=count, **v.to_dict()))
            cells.extend(
                [
                    f"{v.sigma0_pct:.1f}",
                    f"{v.stationary_rms_pct:.1f}",
                    f"${v.rho:z.2f}$",
                    f"{v.D:.2f}",
                ]
            )
        lines.append(" & ".join(cells) + r" \\")
    pd.DataFrame(rows).to_csv(TAB / "option-panel-compact.csv", index=False)
    head = (
        r"""\begin{table}[htbp]\centering
\begingroup\footnotesize
\setlength{\tabcolsep}{1.3pt}
\renewcommand{\arraystretch}{1.04}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{\hspace{8pt}}rrrr@{\hspace{8pt}}rrrr@{\hspace{8pt}}rrrr@{}}
\toprule
& \multicolumn{4}{c}{SPX (9)} & \multicolumn{4}{c}{GLD (9)}
& \multicolumn{4}{c}{TLT (10)} & \multicolumn{4}{c}{BTC (10)}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(lr){14-17}
Model & """
        + " & ".join([r"$\sigma_0$ & $\sigma_\infty$ & $\rho$ & $\nu,v$"] * 4)
        + r"""\\
\midrule
"""
    )
    tail = r"""
\bottomrule
\end{tabular*}
\endgroup
\caption{Median option parameters at each model's historical speed. Initial volatility $\sigma_0$ and stationary root-mean-square volatility $\sigma_\infty=\sqrt{\mathbb{E}_Q[V]}$ are in annual percent. The remaining columns give shock correlation $\rho$ and the diffusion coefficient $\nu$ or $v$. For 3/2 we report $\sigma_\infty=\sqrt{a/(c_Q+\nu^2/2)}$ at the fitted $c_Q$.}
\label{tab:option-panel-medians}\end{table}"""
    save(TAB / "option-panel-compact.tex", head + "\n".join(lines) + tail)


def current_controls(data):
    full = data["unrestricted"]
    fits = data["fits"]
    costs = csv(BASE / "heston_feller_cost.csv").set_index("key")
    keys = read(res.OLD / "fits.json")["reference"]
    check(len(full) == 38 and len(keys) == 7, "Feller scope")
    refs = {}
    for k, r in full.items():
        check(r["status"] == "validated" and not r["impose_feller"] and fits[k]["impose_feller"], k)
        check(r["parameters"]["kappa"] == fits[k]["own_speed"], k)
        ref = costs.loc[k]
        np.testing.assert_allclose(ref.new_rmse_pp, r["rmse_pp"], atol=1.0e-12, rtol=0)
        if k in keys:
            refs[k] = dict(
                rmse_pp=ref.new_rmse_pp,
                parameters={p: ref["new_param_" + p] for p in r["parameters"]},
            )
    check(all(x["passed"] for x in free.check_references(full, refs)), "Feller replay")
    rows = free.comparisons(fits, full)
    line, _ = free.panel_row(rows)
    save(
        TAB / "heston_free_row.tex", line.replace("Heston without Feller &", "Heston, no Feller &")
    )
    return dict(
        fellerCostMax=f"{max(r['cost'] for r in rows):.3f}",
        fellerCostMedian=f"{np.median([r['cost'] for r in rows]):.3f}",
        logsvBelowHestonFree=str(sum(r["quadratic"] < r["without"] for r in rows)),
        hestonFreeFellerViolations=str(sum(r["ratio"] > 1 for r in rows)),
        hestonFreeMeanA=f"{np.mean([r['without'] for r in rows]):.3f}",
    )


SMILES = {
    "Quadratic": ("#1F4E9A", "-", 1.6, "Quadratic LogSV"),
    "Heston": ("#6B6B6B", "--", 1.1, "Heston with Feller"),
    "Gaussian": ("#B35806", ":", 1.5, "Signed Gaussian"),
    NAME: ("#A12F52", "-.", 1.12, "3/2"),
}


def save_smiles(fig, fits):
    """Remove the supplementary SPXW fit, preserving the archived plot geometry and quotes."""
    check(len(fig.axes) == 8 and len(fig.legends) == 1, "Expected the two four-expiry smile rows")
    fig.canvas.draw()
    limits = [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes]
    for ax in fig.axes[:4]:
        extra = [line for line in ax.lines if line.get_label() == "Heston without Feller (SPXW)"]
        check(len(extra) == 1, "SPXW overlay")
        extra[0].remove()
    fig.legends[0].remove()
    handles, labels = fig.axes[0].get_legend_handles_labels()
    check(labels == ["Quotes, bid to ask", *[spec[3] for spec in SMILES.values()]], "Smile legend")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        columnspacing=1.4,
        handlelength=2.8,
        fontsize=7.5,
    )
    fig.canvas.draw()
    quotes = res.ex.selected_quotes()
    total = 0
    max_gap = 0.0
    param_gap = 0.0
    for i, (market, date) in enumerate([("SPXW", "2026-07-15"), ("BTC Mar", "2024-03-04")]):
        q = quotes.loc[quotes.market == market].reset_index(drop=True)
        check(
            q.contract.tolist()
            == core.surface(sim.rv.design.HERE, market).selected.contract.tolist(),
            market,
        )
        y = {}
        for model in SMILES:
            rec = fits[market + "/" + model]
            check(
                rec["date"] == date and rec["status"] == "validated" and len(q) == rec["quotes"],
                market,
            )
            if model == "Heston":
                check(rec["impose_feller"], market + " unconstrained Heston")
            params = panel.paper_parameters(model, rec["physical"], rec["x"])
            p = {k: v for k, v in asdict(params).items() if v is not None}
            expected = rec["parameters"]
            check(p.keys() == expected.keys(), model)
            for field, val in p.items():
                gap = abs(val - expected[field])
                check(gap <= 1.0e-10, (market, model, field))
                param_gap = max(param_gap, gap)
            y[model] = np.asarray(rec["iv"])
        for ax, (_, g) in zip(fig.axes[4 * i : 4 * i + 4], q.groupby("ttm"), strict=True):
            g = g.sort_values("strike")
            x = g.strike.to_numpy() / g.forward_price.to_numpy()
            bars = np.asarray(ax.collections[0].get_segments())
            ref = np.stack(
                [np.column_stack((x, 100 * g[col])) for col in ("bid_iv", "ask_iv")], axis=1
            )
            np.testing.assert_allclose(bars, ref, rtol=0, atol=1.0e-10)
            check(len(ax.collections) == 1 and len(ax.lines) == 4, "Unexpected smile artist")
            for artist, (model, (_, style, _, label)) in zip(ax.lines, SMILES.items(), strict=True):
                check(artist.get_label() == label and artist.get_linestyle() == style, label)
                np.testing.assert_allclose(artist.get_xdata(), x, rtol=0, atol=1.0e-10)
                gap = np.max(np.abs(artist.get_ydata() - 100 * y[model][g.index]))
                check(np.isfinite(gap), label)
                max_gap = max(max_gap, float(gap))
                total += len(g)
    check(total == 580 and max(max_gap, param_gap) <= 1.0e-10, "Smile source mismatch")
    np.testing.assert_array_equal(limits, [(ax.get_xlim(), ax.get_ylim()) for ax in fig.axes])
    fig.savefig(FIG / "example_smiles.png")
    return total, param_gap, max_gap


def raw_exhibits(data):
    # The dated generator appends the unrestricted fit and closes its figure.
    # Keep a reference to the completed figure for the direct-c version.
    figures = []
    original = res.ex.smile_figure

    def capture(*args, **kwargs):
        fig = original(*args, **kwargs)
        figures.append(fig)
        return fig

    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        dest = root / "tables"
        (root / "references").mkdir()
        for key in read(res.OLD / "fits.json")["reference"]:
            write(
                root / "references" / (key.replace("/", "_") + ".json"),
                dict(inputs=core.digest(FITS), fit=data["unrestricted"][key]),
            )
        with (
            patch.multiple(res, BASE=HERE, HERE=root, TABLES=dest, OUT=root / "monte_carlo"),
            patch.dict(res.ex.LIMIT_NAMES, {("alpha.lower", "moment"): "shape floor"}),
            patch.dict(res.ex.SMILE_MODELS, SMILES, clear=True),
            patch.object(res.ex, "smile_figure", capture),
            res.ex.plt.rc_context(),
            redirect_stdout(StringIO()),
        ):
            res.tables(data["fits"])
            (fig,) = figures
            count, param_gap, iv_gap = save_smiles(fig, data["fits"])
        print(
            f"Checked {count} IV points and 145 bid-ask bars. Max parameter gap {param_gap:g}, IV gap {iv_gap:g} pp."
        )
        for name in [
            "solver_accuracy",
            "example_parameter_rows",
            "examples_scores",
            "panel_summary",
        ]:
            body = text(dest / (name + ".tex"))
            if name == "examples_scores":
                body = body.replace("$A$ & $R$", "RMSE & Rel.")
            if name == "panel_summary":
                body = (
                    body.replace("$A$ over the panel", "RMSE")
                    .replace("Lowest $A$ among", "Lowest RMSE")
                    .replace(r"\bottomrule\end{tabular}", r"\midrule")
                )
                check("coordinate cap" not in body and "shape floor" in body, "Limits")
            save(TAB / (name + ".tex"), body)
        return t.parse_macros(text(dest / "panel_macros.tex").splitlines())


def macros(values, history, controls, events):
    """Retire the level-cap macro and record all old and new values, including unchanged cells."""
    lines = text(PAPER).splitlines()
    changes = []
    blocks = {}
    for name, v in zip(t.MACROS, [values, history, controls], strict=True):
        marker = name + ".tex"
        if not any(line.startswith("% Source:") and marker in line for line in lines):
            marker = t.MACROS[name]
        old = t.parse_macros(t.after(lines, marker))
        new = {}
        for k, prior in old.items():
            if k in ("threeHalvesCapBinds", "threeHalvesShapeBinds"):
                key = "threeHalvesShapeBinds"
                value = str(events.option_shape.sum())
            else:
                key = k
                value = v[k]
            new[key] = value
            changes.append(
                dict(
                    file=name + ".tex",
                    old_macro=k,
                    macro=key,
                    old=prior,
                    new=value,
                    changed=k != key or prior != value,
                )
            )
        save(
            TAB / (name + ".tex"), "\n".join(rf"\newcommand{{\{k}}}{{{x}}}" for k, x in new.items())
        )
        blocks.update(new)
    check(len(blocks) == len(changes) == 89, "Complete macro set")
    # Once the manuscript includes the direct-c macros, retain the original
    # before/after comparison if all emitted names and values still match.
    ledger = TAB / "macro_changes.csv"
    if ledger.exists() and not any(d["changed"] for d in changes):
        old = pd.read_csv(ledger, dtype=str, keep_default_na=False)
        if old[["file", "macro", "new"]].equals(pd.DataFrame(changes)[["file", "macro", "new"]]):
            return blocks
    pd.DataFrame(changes).to_csv(ledger, index=False)
    return blocks


def score_check(hist, opts, stats, macros):
    reference = (
        csv(fit.HERE / "panel.csv")
        .query("scenario=='direct_c'")
        .set_index(["market", "model"])
        .sort_index()
    )
    his = hist.set_index(["market", "model"]).sort_index()
    np.testing.assert_array_equal(his["rank"], reference.historical_rank)
    np.testing.assert_allclose(his.mean_score, reference.historical_score, atol=1e-11, rtol=0)
    for key, r in opts.items():
        v = reference.loc[(r["market"], r["model"])]
        np.testing.assert_allclose(
            [r[f] for f in compare.previous.METRICS],
            [v[f] for f in compare.previous.METRICS],
            rtol=0,
            atol=1.0e-10,
            err_msg=key,
        )
    frame = csv(fit.HERE / "model_summary.csv").query("scenario=='direct_c'").copy()
    frame.to_csv(TAB / "model_summary.csv", index=False)
    reference.reset_index().to_csv(TAB / "panel.csv", index=False)
    summary = text(TAB / "panel_summary.tex").splitlines()
    for r in frame[frame.scope == "All"].itertuples():
        cells = next(x for x in summary if x.startswith(diag.NAMES[r.model] + " & ")).split(" & ")
        check(
            cells[1:5]
            == [
                f"{r.rmse_pp:.3f}",
                f"{r.median_rmse:.3f}",
                str(r.wins),
                "---" if r.model == "Gaussian" else str(int(r.wins_six)),
            ],
            r.model,
        )
        np.testing.assert_allclose(
            stats["selection"]["chebyshev"]["mean_A"][r.model], r.rmse_pp, rtol=0, atol=1.0e-10
        )
    check(
        macros["threeHalvesShapeBinds"]
        == str(
            sum("alpha.lower" in r["active_limits"] for r in opts.values() if r["model"] == NAME)
        ),
        "Shape binds",
    )
    check(stats["smile"]["floor"] and not stats["failures"], "Inspect diagnostics")


class Locals(Enum):
    BUILD = "build"
    VERIFY = "verify"


def run_local(local=Locals.BUILD):
    if local == Locals.VERIFY:
        compare.audit.verify_hashes(RECORD)
        return
    panel.run_local(panel.Locals.VERIFY)
    compare.audit.verify_hashes(fit.HERE / "comparison_checks.json")
    raw = read(FITS)
    hist = csv(HERE / "historical.csv")
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    inputs = hf.digests(
        [
            Path(__file__),
            PAPER,
            panel.INDEX,
            panel.SIMULATED,
            fit.HERE / "comparison_checks.json",
            fit.HERE / "model_summary.csv",
            fit.HERE / "panel.csv",
            BASE / "heston_feller_cost.csv",
            FITS,
            HERE / "historical.csv",
            res.OLD / "fits.json",
            res.OLD / "exhibit_values.json",
            res.ex.HISTORY,
            laws.density.SUMMARY,
            *[res.ex.PANEL / v for v in ["quotes.csv", "screen.csv", "gld_dependence.csv"]],
            *[
                Path(m.__file__)
                for m in [
                    laws,
                    laws.TAB,
                    laws.density,
                    diag,
                    t,
                    free,
                    res,
                    res.ex,
                    res.prev,
                    t.analyse,
                ]
            ],
        ]
    )
    with patch.multiple(diag, HERE=HERE, BASE=HERE), patch.object(sim, "STAMP", panel.SIMULATED):
        q, stats = diag.mc_check(HERE)
        stats = diag.panel(HERE, q, stats)
    check(t.mc_rows(raw["fits"], HERE) == text(TAB / "mc_rows.tex"), "MC table")
    controls = current_controls(raw)
    detail, history = limits(hist, raw["fits"])
    medians(raw)
    values = raw_exhibits(raw)
    blocks = macros(values, history, controls, detail)
    score_check(hist, raw["fits"], stats, blocks)
    print("Panel and MC verified", history, controls, flush=True)
    ds = history_laws(hist)
    print(ds, flush=True)
    out = HERE / "exhibit_values.json"
    write(out, dict(macros=blocks, diagnostics=stats, densities=ds))
    artifacts = [
        out,
        HERE / "stationary_summary.csv",
        HERE / "parameters.csv",
        *FIG.glob("*"),
        *TAB.glob("*"),
    ]
    write(RECORD, dict(inputs=inputs, outputs=hf.digests(artifacts)))
    compare.audit.verify_hashes(RECORD)


if __name__ == "__main__":
    run_local()
