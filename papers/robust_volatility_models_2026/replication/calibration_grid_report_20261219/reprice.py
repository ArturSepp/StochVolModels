"""Report the seven-specification panel on the calibration grid of each fit.

The 17 December panel (``calibration_panel_20261217``) reports the implied volatilities and
scores of its finer check grid. After the author's decision of 19 December, the reported values
are those of the calibration grid on which the optimiser ran. The finer check grid and the
independent reference check them. Nothing is refitted: quotes, weights and parameters are those
of the records.

W1. Reprice the 266 panel fits and the seven Feller-free Heston references on their own
    calibration grid: the record's ``degree``, its ``width`` or the adaptive
    ``one_factor_sv.study.width`` at the optimum, and its quadrature ``order``. This is the
    ``opt`` line of ``calibration_panel_20261217.study.verify``. Writes ``fits.json`` with the
    panel schema, ``archived_references.json`` for the six references archived in
    ``calibration_delta_20261217``, ``heston_feller_cost.csv``, the per-fit summary
    ``reprice.csv`` and the checks K1 to K3 in ``checks.json``.
W3. Compare the stored conditional Monte Carlo prices of the 18 December run that reproduces
    ``tab:mc-validation`` with the calibration-grid prices. No new paths. Writes
    ``monte_carlo/`` with the per-quote, per-surface and per-specification columns of
    ``calibration_panel_20261217.monte_carlo`` and the counts of Section 7.5.
COMPARE. List every printed number, rank and count that changes between the 17 December
    exhibits and the outputs of W2 (``make_exhibits.py``) and W3. Writes ``printed_changes.csv``,
    ``rank_changes.csv``, ``first_places.csv`` and ``comparison.md``.

Gaps are absolute implied-volatility differences in volatility points (``_pp``). The tolerance
of Section 5.4 is 50e-4 points (``calibration_panel_20261217.design.TOL``).

Entry point: ``run_local``. Run from the repository root with the checkout ``src`` on
``PYTHONPATH`` and one thread per process::

    python -B -m <package>.reprice --local REPRICE
    python -B -m <package>.make_exhibits
    python -B -m <package>.reprice --local MONTE_CARLO
    python -B -m <package>.reprice --local COMPARE

with ``<package>`` the dotted path of this folder,
``papers.robust_volatility_models_2026.replication.calibration_grid_report_20261219``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

import stochvolmodels as svm
from ..calibration_panel_20261217.design import HERE as PANEL
from ..calibration_panel_20261217.design import TOL, core, invert, price, score, write_json
from ..calibration_panel_20261217.monte_carlo import summarise
from ..calibration_panel_20261217.select import quote_audit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[3]
ARCHIVE = ROOT / "calibration_delta_20261217" / "fits.json"
OLD_EXHIBITS = ROOT / "fmf_exhibits_20261217"
MANUSCRIPT = ROOT.parent / "paper" / "robust_volatility_models.tex"
MC_RUNS = PANEL / "mc_comparison"
MC_OUT = HERE / "monte_carlo"
FREE = "GLD 2024-03-28/Heston"
SCORES = ("rmse_pp", "relative_pct", "coverage_pct", "inside", "quotes", "unweighted_coverage_pct")
K1_TOL = 1e-10
MODELS = ["Heston", "Gaussian", "ExpOU", "Linear", "Quadratic", "GARCH", "ThreeHalves"]
POSITIVE_STATE = [m for m in MODELS if m != "Gaussian"]
NAMES = {"Heston": "Heston", "Gaussian": "Signed Gaussian", "ExpOU": "Exponential OU",
         "Linear": "Linear LogSV", "Quadratic": "Quadratic LogSV", "GARCH": "GARCH diffusion",
         "ThreeHalves": "3/2"}
MC_COLUMNS = (("price_rmse_bp", 3), ("rms_se_bp", 3), ("outside_3se", 0), ("iv_rmse_pp", 3),
              ("cheb_fit_pp", 3), ("mc_fit_pp", 3))
MC_HEADERS = ("RMS price gap (bp)", "RMS SE (bp)", ">3 SE", "RMS IV gap", "Mean A Chebyshev",
              "Mean A MC")
TABLES = {
    "examples_scores.tex": ["Specification", "SPXW A", "SPXW R", "GLD A", "GLD R", "TLT A",
                            "TLT R", "BTC A", "BTC R"],
    "panel_summary.tex": ["Specification", "Mean A", "Median A", "Lowest A among seven",
                          "Lowest A among six", "Interior fits", "Limits that bind (fits)"],
    "examples_parameters.tex": ["Example", "sigma0", "theta_P", "theta", "kappa1", "kappa2",
                                "beta_P", "beta", "epsilon_P", "epsilon", "RMS"],
    "feller_cost.tex": ["Row", "SPXW", "GLD Jul", "TLT Jul", "TLT Aug", "BTC Nov", "BTC Mar",
                        "GLD Mar"],
    "solver_accuracy.tex": ["Specification", "Independent reference", "Fits", "Grid column",
                            "Reference"],
}


def environment() -> dict:
    """Interpreter, library versions and the checkout commit of this run."""
    core.require((REPO / "src").resolve() in Path(svm.__file__).resolve().parents,
                 "Use checkout src on PYTHONPATH")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO).decode().strip()

    return dict(
        commit=git("rev-parse", "HEAD"),
        src_clean=not git("status", "--porcelain", "--", "src"),
        executable=sys.executable,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        package=svm.__version__,
        threads={name: os.environ.get(name) for name in (
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
        )},
    )


def reprice(r: dict) -> dict:
    """Price the selected quotes of one record on its own calibration grid.

    Identical to the ``opt`` line of ``calibration_panel_20261217.study.verify``. The shape check
    (parity, monotonicity and convexity in strike) of the finer grid is run on the result as a
    diagnostic and does not change it.
    """
    start = perf_counter()
    model = r["model"]
    s = core.surface(PANEL, r["market"])
    p = core.parameters(model, r["physical"], r["x"])
    width = r["width"] or core.width(p, model, r["degree"])
    iv, prices = price(s, p, [r["degree"], width], r["order"], shape=False)
    parts = np.split(prices, np.cumsum([len(i) for i in s.indices])[:-1])
    try:
        invert(s.chain, parts, True)
        shape = True
    except ValueError:
        shape = False
    return dict(iv=iv, prices=prices, width_used=float(width), shape=shape,
                seconds=perf_counter()-start, **score(s, iv))


def report_record(old: dict, new: dict) -> dict:
    """Calibration-grid values in place of the finer check grid, which is kept under ``_finer``."""
    iv = np.asarray(new["iv"])
    record = {k: v for k, v in old.items() if k != "optimizer_gap_pp"}
    record.update(iv=iv, prices=new["prices"], **{k: new[k] for k in SCORES})
    record["grid_gap_pp"] = float(100*np.max(np.abs(iv-np.asarray(old["iv"]))))
    record["reference_gap_pp"] = float(100*np.max(np.abs(iv-np.asarray(old["reference_iv"]))))
    record.update(iv_finer=old["iv"], prices_finer=old["prices"], rmse_pp_finer=old["rmse_pp"])
    return record


def feller_cost(fits: dict, reference: dict, archived: dict) -> pd.DataFrame:
    """The columns of ``calibration_panel_20261217.select.feller_cost`` from the given records."""
    rows = []
    for market in [*core.MARKETS, FREE.split("/")[0]]:
        key = market+"/Heston"
        fit = fits[key]
        ref = reference[key] if key == FREE else archived[key]
        core.require(fit["bounds"] == ref["bounds"] and fit["physical"] == ref["physical"], key)
        ok = fit["status"] == ref["status"] == "validated"
        a = fit["rmse_pp"] if fit["status"] == "validated" else np.nan
        b = ref["rmse_pp"] if ref["status"] == "validated" else np.nan
        v = ref.get("x")
        usage = v[3]**2/(2*ref["physical"]["kappa"]*v[1]) if v is not None else np.nan
        rows.append(dict(
            market=market,
            date=fit["date"],
            status="validated" if ok else "review",
            reference="new" if key == FREE else "archived",
            reference_key=key,
            with_feller_pp=a,
            without_feller_pp=b,
            difference_pp=a-b,
            feller_usage=fit.get("feller_usage"),
            reference_usage=usage,
            K5=bool(ok and b <= a+1e-5),
        ))
    return pd.DataFrame(rows)


def run_reprice(workers: int) -> dict:
    """W1 and the checks K1 to K3."""
    begin = perf_counter()
    env = environment()
    core.require(set(env["threads"].values()) == {"1"}, "Set thread counts to one")
    panel = core.read(PANEL / "fits.json")
    archive = core.read(ARCHIVE)["fits"]
    stored_cost = pd.read_csv(PANEL / "heston_feller_cost.csv")
    archived = stored_cost.loc[stored_cost.reference == "archived", "reference_key"].tolist()
    core.require(len(panel["fits"]) == 266 and set(panel["reference"]) == {FREE}
                 and len(archived) == 6, "Expected 266 fits and seven Feller-free references")
    jobs = {("fits", k): r for k, r in panel["fits"].items()}
    jobs.update({("reference", k): r for k, r in panel["reference"].items()})
    jobs.update({("archived", k): archive[k] for k in archived})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(jobs, pool.map(reprice, jobs.values())))
    priced = perf_counter()-begin

    sections = {"fits": panel["fits"], "reference": panel["reference"],
                "archived": {k: archive[k] for k in archived}}
    new = {name: {k: report_record(r, results[(name, k)]) for k, r in records.items()}
           for name, records in sections.items()}
    data = {k: (new[k] if k in ("fits", "reference") else v) for k, v in panel.items()}
    data["calibration_grid_report"] = dict(
        reported="calibration grid: record degree, width (adaptive at the optimum when null) "
                 "and order; the opt line of calibration_panel_20261217.study.verify",
        grid_gap_pp="largest absolute IV gap to the stored finer check grid (iv_finer)",
        reference_gap_pp="largest absolute IV gap to the stored independent reference",
        environment=env,
        inputs={"calibration_panel_20261217/fits.json": core.digest(PANEL / "fits.json"),
                "calibration_panel_20261217/quotes.csv": core.digest(PANEL / "quotes.csv")},
    )
    write_json(HERE / "fits.json", data)
    write_json(HERE / "archived_references.json", dict(
        source="calibration_delta_20261217/fits.json",
        digest=core.digest(ARCHIVE),
        note="Feller-free Heston references of tab:feller, repriced as fits.json",
        fits=new["archived"],
    ))

    old_cost = feller_cost(panel["fits"], panel["reference"], archive)
    replay = old_cost.to_csv(index=False, lineterminator="\n")
    stored = (PANEL / "heston_feller_cost.csv").read_bytes().decode("utf-8").replace("\r\n", "\n")
    cost = feller_cost(new["fits"], new["reference"], new["archived"])
    cost.to_csv(HERE / "heston_feller_cost.csv", index=False)

    rows = []
    for (name, key), res in results.items():
        old = sections[name][key]
        rec = new[name][key]
        rows.append(dict(
            section=name, key=key, model=old["model"], degree=old["degree"], width=old["width"],
            width_used=res["width_used"], order=old["order"], quotes=rec["quotes"],
            rmse_pp=rec["rmse_pp"], rmse_pp_finer=old["rmse_pp"],
            relative_pct=rec["relative_pct"], relative_pct_finer=old["relative_pct"],
            grid_gap_pp=rec["grid_gap_pp"], optimizer_gap_pp=old["optimizer_gap_pp"],
            k1_diff=abs(rec["grid_gap_pp"]-old["optimizer_gap_pp"]),
            reference_gap_pp=rec["reference_gap_pp"],
            reference_gap_pp_finer=old["reference_gap_pp"],
            shape=res["shape"], seconds=res["seconds"],
        ))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "reprice.csv", index=False)

    # K2 reads the files back from disk.
    written = core.read(HERE / "fits.json")
    disk = {"fits": written["fits"], "reference": written["reference"],
            "archived": core.read(HERE / "archived_references.json")["fits"]}
    changed = {"iv", "prices", *SCORES, "grid_gap_pp", "reference_gap_pp"}
    added = {"iv_finer", "prices_finer", "rmse_pp_finer"}

    def same(old: dict, rec: dict) -> bool:
        """Parameters and quote counts as in the source file."""
        return (old["x"] == rec["x"] and old["parameters"] == rec["parameters"]
                and old["quotes"] == rec["quotes"] == len(rec["iv"]) == len(rec["prices"]))

    def untouched(old: dict, rec: dict) -> bool:
        """Every other field as in the source file, and the finer grid kept under _finer."""
        return (set(old)-set(rec) == {"optimizer_gap_pp"} and set(rec)-set(old) == added
                and all(old[k] == rec[k] for k in old if k not in changed | {"optimizer_gap_pp"})
                and rec["iv_finer"] == old["iv"] and rec["prices_finer"] == old["prices"]
                and rec["rmse_pp_finer"] == old["rmse_pp"])

    pairs = [(sections[n][k], disk[n][k]) for n in sections for k in sections[n]]
    fits = table.loc[table.section == "fits"]
    # Second pass: rebuild the five-delta screen, vega weights and scores from the raw quote columns
    # (calibration_panel_20261217.select.quote_audit), and rank by the independent reference.
    audit_max, audit_changes = quote_audit(written)
    checks = dict(
        K1=bool(len(fits) == 266 and fits.k1_diff.max() <= K1_TOL),
        K1_max_diff=fits.k1_diff.max(),
        K1_references_max_diff=table.loc[table.section != "fits", "k1_diff"].max(),
        K2=bool(len(pairs) == 273 and all(same(o, r) for o, r in pairs)),
        K2_records=len(pairs),
        K2_other_fields_unchanged=all(untouched(o, r) for o, r in pairs),
        K3=bool((table.reference_gap_pp < TOL).all()),
        K3_tolerance_pp=TOL,
        K3_max_reference_gap_pp=table.reference_gap_pp.max(),
        max_grid_gap_pp=table.grid_gap_pp.max(),
        max_grid_gap_pp_by_model=fits.groupby("model").grid_gap_pp.max().to_dict(),
        max_reference_gap_pp_by_model=fits.groupby("model").reference_gap_pp.max().to_dict(),
        max_abs_change_rmse_pp=(table.rmse_pp-table.rmse_pp_finer).abs().max(),
        shape_failures=table.loc[~table["shape"], "key"].tolist(),
        independent_score_max_diff=audit_max,
        reference_rank_changes=audit_changes,
        feller_cost_replay=replay == stored,
        feller_cost_K5=bool(cost.K5.all()),
        workers=workers,
        pricing_seconds=priced,
        seconds=perf_counter()-begin,
    )
    core.require(checks["feller_cost_replay"], "The Feller cost table does not replay")
    write_json(HERE / "checks.json", checks)
    print(json.dumps({k: v for k, v in checks.items() if not isinstance(v, dict)},
                     default=str, indent=1), flush=True)
    return checks


def manuscript_mc() -> dict[str, list[str]]:
    """Rows of ``tab:mc-validation`` as printed in the manuscript."""
    tex = MANUSCRIPT.read_text(encoding="utf-8")
    end = tex.index("\\label{tab:mc-validation}")
    block = tex[tex.rindex("\\begin{tabular}", 0, end):end]
    body = block.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
    rows = [[c.strip() for c in line.split("&")] for line in body.split("\\\\") if line.strip()]
    return {row[0]: row[1:] for row in rows}


def printed_mc(models: pd.DataFrame) -> dict[str, list[str]]:
    """Rows of ``tab:mc-validation`` at the printed precision."""
    z = models.set_index("model")
    return {NAMES[m]: [f"{z.loc[m, c]:.{d}f}" if d else str(int(z.loc[m, c]))
                       for c, d in MC_COLUMNS] for m in MODELS if m in z.index}


def identify_run() -> tuple[Path, list[str]]:
    """The single stored run whose models.csv reproduces the printed table."""
    printed = manuscript_mc()
    runs = sorted(p for p in MC_RUNS.iterdir() if (p / "models.csv").exists())
    matches = [p for p in runs if printed_mc(pd.read_csv(p / "models.csv")) == printed]
    core.require(len(matches) == 1, f"Runs reproducing tab:mc-validation: {matches}")
    return matches[0], [p.name for p in runs]


def mc_surfaces(quotes: pd.DataFrame, cheb: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-surface columns of ``calibration_panel_20261217.monte_carlo.compare``.

    ``cheb`` maps each fit to its Chebyshev prices, implied volatilities and score A. The Monte
    Carlo prices, standard errors and implied volatilities are the stored ones.
    """
    rows, parts = [], []
    for (market, model), q in quotes.groupby(["market", "model"], sort=False):
        prices, iv, fit = cheb[market+"/"+model]
        s = core.surface(PANEL, market)
        core.require(q.contract.tolist() == s.selected.contract.tolist()
                     and np.array_equal(q.weight.to_numpy(), s.selected.weight.to_numpy()),
                     market+"/"+model)
        w = q.weight.to_numpy()
        se = q.mc_se.to_numpy()
        error = q.mc_price.to_numpy()-prices
        iv_error = 100*(q.mc_iv.to_numpy()-iv)
        outside = np.abs(error) > 3*se
        parts.append(q.assign(cheb_price=prices, error=error, error_bp=1e4*error,
                              outside_3se=outside, cheb_iv=iv, iv_error_pp=iv_error))
        rows.append(dict(
            market=market, date=q.date.iloc[0], asset=q.asset.iloc[0], model=model,
            quotes=len(q), bias_bp=w @ (1e4*error), price_rmse_bp=np.sqrt(w @ (1e4*error)**2),
            rms_se_bp=np.sqrt(w @ (1e4*se)**2), outside_3se=int(outside.sum()),
            iv_rmse_pp=np.sqrt(w @ iv_error**2), max_abs_iv_pp=np.abs(iv_error).max(),
            cheb_fit_pp=fit, mc_fit_pp=score(s, q.mc_iv.to_numpy())["rmse_pp"],
        ))
    return pd.DataFrame(rows), pd.concat(parts, ignore_index=True)


def selection(surfaces: pd.DataFrame) -> dict:
    """The counts of Section 7.5 for Chebyshev and Monte Carlo scores A."""
    a, b = (surfaces.pivot(index="market", columns="model", values=c)[MODELS]
            for c in ("cheb_fit_pp", "mc_fit_pp"))
    wa, wb = a.idxmin(axis=1), b.idxmin(axis=1)
    other = [dict(market=m, chebyshev=wa[m], mc=wb[m],
                  chebyshev_gap_pp=float(abs(a.loc[m, wa[m]]-a.loc[m, wb[m]])))
             for m in a.index[wa != wb]]
    result = dict(
        surfaces=len(a),
        same_winner=int((wa == wb).sum()),
        disagreements=other,
        max_contender_gap_pp=max((d["chebyshev_gap_pp"] for d in other), default=0.),
    )
    for name, t in (("chebyshev", a), ("mc", b)):
        result[name] = dict(
            mean_A=t.mean().to_dict(),
            two_lowest_mean=t.mean().nsmallest(2).index.tolist(),
            first_seven={m: int(v) for m, v in t.idxmin(axis=1).value_counts()
                         .reindex(MODELS, fill_value=0).items()},
            first_six={m: int(v) for m, v in t[POSITIVE_STATE].idxmin(axis=1).value_counts()
                       .reindex(POSITIVE_STATE, fill_value=0).items()},
            quadratic_below_heston=int((t.Quadratic < t.Heston).sum()),
        )
    return result


def run_monte_carlo() -> dict:
    """W3: the stored Monte Carlo estimates against the calibration-grid prices of W1."""
    begin = perf_counter()
    run, runs = identify_run()
    meta = core.read(run / "run.json")
    core.require(meta["inputs"]["fits.json"] == core.digest(PANEL / "fits.json")
                 and meta["inputs"]["quotes.csv"] == core.digest(PANEL / "quotes.csv"),
                 "The Monte Carlo run used other inputs")
    quotes = pd.read_csv(run / "quotes.csv", float_precision="round_trip")
    core.require({"mc_price", "mc_se", "mc_iv"} <= set(quotes.columns),
                 "Per-contract Monte Carlo prices are not stored. Stop W3.")
    stored = pd.read_csv(run / "surfaces.csv", float_precision="round_trip")
    stored_models = pd.read_csv(run / "models.csv", float_precision="round_trip")
    panel = core.read(PANEL / "fits.json")["fits"]
    fits = core.read(HERE / "fits.json")["fits"]

    def split(column: str) -> dict:
        return {m+"/"+n: g[column].to_numpy() for (m, n), g in
                quotes.groupby(["market", "model"], sort=False)}

    old_prices, old_iv = split("cheb_price"), split("cheb_iv")
    finer = max(float(np.max(np.abs(old_prices[k]-panel[k]["prices"]))) for k in old_prices)
    finer_iv = max(float(np.max(np.abs(old_iv[k]-panel[k]["iv"]))) for k in old_iv)
    a_old = stored.set_index(stored.market+"/"+stored.model).cheb_fit_pp
    old = {k: (old_prices[k], old_iv[k], a_old[k]) for k in old_prices}
    replay, _ = mc_surfaces(quotes, old)
    columns = [c for c in replay.columns if c in stored.columns and replay[c].dtype.kind in "fi"]
    replay_diff = float(np.max(np.abs(replay[columns].to_numpy()-stored[columns].to_numpy())))
    models_diff = float(np.max(np.abs(summarise(replay).drop(columns="model").to_numpy()
                                      - stored_models.drop(columns="model").to_numpy())))

    new = {k: (np.asarray(fits[k]["prices"]), np.asarray(fits[k]["iv"]), fits[k]["rmse_pp"])
           for k in old_prices}
    surfaces, per_quote = mc_surfaces(quotes, new)
    models = summarise(surfaces)
    MC_OUT.mkdir(exist_ok=True)
    per_quote.to_csv(MC_OUT / "quotes.csv", index=False)
    surfaces.to_csv(MC_OUT / "surfaces.csv", index=False)
    models.to_csv(MC_OUT / "models.csv", index=False)

    reruns = []
    for other in runs:
        path = MC_RUNS / other
        if path == run:
            continue
        info = core.read(path / "run.json")
        q = pd.read_csv(path / "quotes.csv", float_precision="round_trip")
        for (market, model), g in q.groupby(["market", "model"], sort=False):
            key = market+"/"+model
            core.require(g.contract.tolist() == core.surface(PANEL, market).selected.contract
                         .tolist(), key)
            se = g.mc_se.to_numpy()
            reruns.append(dict(
                run=other, seed=info["simulation"]["seed"],
                refinement=info["simulation"]["refinement"], key=key, quotes=len(g),
                outside_3se_finer=int((np.abs(g.mc_price.to_numpy()-panel[key]["prices"])
                                       > 3*se).sum()),
                outside_3se_calibration=int((np.abs(g.mc_price.to_numpy()-fits[key]["prices"])
                                             > 3*se).sum()),
            ))
    pd.DataFrame(reruns).to_csv(MC_OUT / "reruns.csv", index=False)
    flagged = per_quote.loc[per_quote.outside_3se, ["market", "model", "contract", "optiontype",
                                                     "error_bp", "se_bp"]]
    result = dict(
        run=str(run.relative_to(ROOT)).replace("\\", "/"),
        runs=runs,
        simulation=meta["simulation"],
        replay_surfaces_max_diff=replay_diff,
        replay_models_max_diff=models_diff,
        stored_cheb_vs_finer_price_max=finer,
        stored_cheb_vs_finer_iv_max=finer_iv,
        old=selection(stored),
        new=selection(surfaces),
        outside_3se_old=int(stored.outside_3se.sum()),
        outside_3se_new=int(surfaces.outside_3se.sum()),
        outside_3se_new_contracts=flagged.to_dict("records"),
        seconds=perf_counter()-begin,
    )
    core.require(replay_diff < 1e-12 and models_diff < 1e-12, "W3 does not replay the stored run")
    write_json(MC_OUT / "section_7_5.json", result)
    print(json.dumps({k: result[k] for k in ("run", "replay_surfaces_max_diff",
                                             "replay_models_max_diff", "outside_3se_old",
                                             "outside_3se_new")}, indent=1), flush=True)
    print(models.to_string(index=False), flush=True)
    return result


def plain(cell: str) -> str:
    """A LaTeX table cell as plain text for Markdown."""
    cell = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", cell)
    cell = re.sub(r"\\multicolumn\{\d+\}\{\w+\}\{([^}]*)\}", r"\1", cell)
    return cell.replace("$-", "-").replace("$<", "<").replace("$", "").replace("\\midrule", "")


def table_changes() -> list[dict]:
    """Every cell of the five table fragments that differs from 17 December."""
    rows = []
    for name, labels in TABLES.items():
        old = (OLD_EXHIBITS / "tables" / name).read_text(encoding="utf-8").splitlines()
        new = (HERE / "tables" / name).read_text(encoding="utf-8").splitlines()
        core.require(len(old) == len(new), name)
        for a, b in zip(old, new, strict=True):
            if a == b:
                continue
            x, y = (line.rstrip("\\").split(" & ") for line in (a, b))
            if len(x) != len(y) or len(x) != len(labels):
                rows.append(dict(kind="table", exhibit=name, row="(line)", column="",
                                 old=a, new=b))
                continue
            for label, u, v in zip(labels, x, y, strict=True):
                if u != v:
                    rows.append(dict(kind="table", exhibit=name, row=plain(x[0]).strip(),
                                     column=label, old=plain(u).strip(), new=plain(v).strip()))
    return rows


def macro_changes() -> list[dict]:
    """Every macro whose printed value differs, or which was added or removed."""
    old = json.loads((OLD_EXHIBITS / "exhibit_values.json").read_text(encoding="utf-8"))
    new = json.loads((HERE / "exhibit_values.json").read_text(encoding="utf-8"))
    return [dict(kind="macro", exhibit="panel_macros.tex", row="\\"+k, column="",
                 old=plain(old.get(k, "(none)")), new=plain(new.get(k, "(removed)")))
            for k in [*old, *(k for k in new if k not in old)] if old.get(k) != new.get(k)]


def scores(records: dict, field: str) -> pd.DataFrame:
    frame = pd.DataFrame([dict(market=r["market"], model=r["model"], value=r[field])
                          for r in records.values()])
    return frame.pivot(index="market", columns="model", values="value")[MODELS]


def rank_changes(old: dict, new: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank changes in A and R on every surface, and first-place counts before and after."""
    changes, counts = [], []
    for metric, field in (("A", "rmse_pp"), ("R", "relative_pct")):
        a, b = scores(old, field), scores(new, field)
        ra, rb = a.rank(axis=1, method="min"), b.rank(axis=1, method="min")
        for market in a.index:
            for model in MODELS:
                if ra.loc[market, model] != rb.loc[market, model]:
                    changes.append(dict(metric=metric, market=market, model=model,
                                        old_rank=int(ra.loc[market, model]),
                                        new_rank=int(rb.loc[market, model]),
                                        old_value=a.loc[market, model],
                                        new_value=b.loc[market, model]))
        for among, cols in (("seven", MODELS), ("six", POSITIVE_STATE)):
            x, y = a[cols].idxmin(axis=1).value_counts(), b[cols].idxmin(axis=1).value_counts()
            for model in cols:
                counts.append(dict(metric=metric, among=among, model=model,
                                   old=int(x.get(model, 0)), new=int(y.get(model, 0))))
    columns = ["metric", "market", "model", "old_rank", "new_rank", "old_value", "new_value"]
    return pd.DataFrame(changes, columns=columns), pd.DataFrame(counts)


def markdown(frame: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "|" + "---|"*len(frame.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |"
              for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def run_compare() -> dict:
    """Old and new printed numbers, ranks, first places and Monte Carlo counts."""
    old_fits = core.read(PANEL / "fits.json")["fits"]
    new_fits = core.read(HERE / "fits.json")["fits"]
    printed = pd.DataFrame(table_changes() + macro_changes())
    ranks, first = rank_changes(old_fits, new_fits)
    printed.to_csv(HERE / "printed_changes.csv", index=False)
    ranks.to_csv(HERE / "rank_changes.csv", index=False)
    first.to_csv(HERE / "first_places.csv", index=False)

    mc = core.read(MC_OUT / "section_7_5.json")
    run = ROOT / mc["run"]
    old_mc = printed_mc(pd.read_csv(run / "models.csv"))
    new_mc = printed_mc(pd.read_csv(MC_OUT / "models.csv"))
    mc_rows = []
    for name in old_mc:
        row = {"Specification": name}
        for header, u, v in zip(MC_HEADERS, old_mc[name], new_mc[name], strict=True):
            row[header] = u if u == v else f"{u} → {v}"
        mc_rows.append(row)
    o, n = mc["old"], mc["new"]
    counts = pd.DataFrame([
        ("Same winner by A (of 38)", o["same_winner"], n["same_winner"]),
        ("Largest Chebyshev gap between the two contenders (pp)",
         f"{o['max_contender_gap_pp']:.5f}", f"{n['max_contender_gap_pp']:.5f}"),
        ("Quadratic first among six, Chebyshev", o["chebyshev"]["first_six"]["Quadratic"],
         n["chebyshev"]["first_six"]["Quadratic"]),
        ("Quadratic first among six, MC", o["mc"]["first_six"]["Quadratic"],
         n["mc"]["first_six"]["Quadratic"]),
        ("Quadratic below Heston with Feller, Chebyshev", o["chebyshev"]["quadratic_below_heston"],
         n["chebyshev"]["quadratic_below_heston"]),
        ("Quadratic below Heston with Feller, MC", o["mc"]["quadratic_below_heston"],
         n["mc"]["quadratic_below_heston"]),
        ("Two lowest mean A, Chebyshev", ", ".join(o["chebyshev"]["two_lowest_mean"]),
         ", ".join(n["chebyshev"]["two_lowest_mean"])),
        ("Two lowest mean A, MC", ", ".join(o["mc"]["two_lowest_mean"]),
         ", ".join(n["mc"]["two_lowest_mean"])),
        ("Price gaps above three SE", mc["outside_3se_old"], mc["outside_3se_new"]),
    ], columns=["Count", "17 December (finer grid)", "Calibration grid"])
    six = pd.DataFrame([dict(Specification=NAMES[m],
                             **{"Chebyshev old": o["chebyshev"]["first_six"][m],
                                "Chebyshev new": n["chebyshev"]["first_six"][m],
                                "MC old": o["mc"]["first_six"][m],
                                "MC new": n["mc"]["first_six"][m]})
                        for m in POSITIVE_STATE])
    disagreements = pd.DataFrame([dict(state=state, **d) for state, s in (("old", o), ("new", n))
                                  for d in s["disagreements"]])
    sections = [
        "# Generated comparison\n",
        "## Printed numbers that change\n", markdown(printed.drop(columns="kind")),
        "## Rank changes\n", markdown(ranks) if len(ranks) else "None.\n",
        "## First places\n",
        markdown(first.loc[first.old != first.new]) if (first.old != first.new).any() else
        "No count of first places changes.\n",
        "## tab:mc-validation (old → new)\n", markdown(pd.DataFrame(mc_rows)),
        "## Section 7.5 counts\n", markdown(counts),
        "## First places among six by method\n", markdown(six),
        "## Surfaces where the methods select different specifications\n",
        markdown(disagreements) if len(disagreements) else "None.\n",
    ]
    (HERE / "comparison.md").write_text("\n".join(sections), encoding="utf-8", newline="\n")
    print(printed.to_string(index=False), flush=True)
    print(ranks.to_string(index=False) if len(ranks) else "No rank changes", flush=True)
    return dict(printed=len(printed), ranks=len(ranks))


class Locals(Enum):
    REPRICE = auto()
    MONTE_CARLO = auto()
    COMPARE = auto()


def run_local(local: Locals = Locals.REPRICE, workers: int = 12) -> dict:
    if local == Locals.REPRICE:
        return run_reprice(workers)
    if local == Locals.MONTE_CARLO:
        return run_monte_carlo()
    if local == Locals.COMPARE:
        return run_compare()
    raise ValueError(local)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--local", choices=[x.name for x in Locals], default=Locals.REPRICE.name)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    run_local(local=Locals[args.local], workers=args.workers)
