"""Parameter tables of the four example surfaces of "What Is a Robust Stochastic Volatility Model?".

Work package of 20 December 2026 (``agents/2026-12-20_SOL_BRIEF_example_parameter_tables.md``).
The joint parameter table of quadratic LogSV is split into a historical and a fitted table
(W1), and the fitted parameters of all seven specifications on the four examples are shown in
one table (W2). Nothing is fitted or repriced: the fits are read from
``spx_risklab_exhibits_20261219/fits.json`` through the frame that ``exhibits.py`` passes to
``make_exhibits``, and the estimation samples from the history record of each example.

``number``, ``EXAMPLES``, ``MODELS``, ``NAMES``, ``load_fits`` and ``write`` are those of
``calibration_grid_report_20261219/make_exhibits.py``, so the formatting is the same as in the
other fragments. Writes three LaTeX fragments to ``tables/`` and ``checks.json``,
``REPORT.md`` and ``run_record.json`` to this folder. Run from the repository root with
``PYTHONPATH=src``::

    python -B -m papers.robust_volatility_models_2026.replication.example_parameter_tables_20261220.make_tables

Checks: K1 the W1 tables against the joint fragment and against ``tab:historical`` and
``tab:parameters`` in the manuscript of md5 ``25257dc0...``; K2 ``physical`` of every example
fit against its history record; K3 the W2 table against ``tab:parameters`` and
``examples_scores.tex``. K0 confirms that no input changed during the run.
"""
# packages
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ..calibration_grid_report_20261219 import make_exhibits as mx
from ..spx_risklab_exhibits_20261219 import exhibits as spx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # replication/
REPO = ROOT.parents[2]
OUT = HERE / "tables"
FITS = spx.HERE  # the fits_dir that exhibits.py passes to make_exhibits.run_local
JOINT = FITS / "tables" / "examples_parameters.tex"
SCORES = FITS / "tables" / "examples_scores.tex"
MANUSCRIPT = ROOT.parent / "paper" / "robust_volatility_models.tex"
MANUSCRIPT_MD5 = "25257dc0c1808d56dd7aef177037725b"
BRIEF = "agents/2026-12-20_SOL_BRIEF_example_parameter_tables.md"

# history record of each example: file and the field that holds the record (None: the whole file)
HISTORY: Dict[str, Tuple[Path, str]] = {
    "SPXW": (ROOT / "spx_risklab_history_20261219" / "spx" / "2026-07-15" / "history.json", None),
    "GLD 2024-03-28": (ROOT / "cross_asset_physical_pricing_20261124" / "quarterly_panel" / "gld" / "2024-03-28"
                       / "history.json", None),
    "TLT+": (ROOT / "cross_asset_physical_pricing_20261124" / "tlt_positive_physical.json", None),
    "BTC Mar": (ROOT / "calibration_btc_positive_20261216" / "2024-03-04" / "results.json", "history"),
}
PHYSICAL: List[str] = ["theta", "kappa1", "kappa2", "beta", "epsilon"]
MONTHS: List[str] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

VARIANCE_STATE: Tuple[str, ...] = ("Heston", "GARCH", "ThreeHalves")  # initial state v0, sigma_0 = sqrt(v0)
LOGSV: Tuple[str, ...] = ("Linear", "Quadratic")  # return loading beta, orthogonal loading epsilon (volvol)
# conditions of active_limits in words, in the order of the brief
CONDITIONS: Dict[str, str] = {"feller": "Feller", "moment": "moment", "martingale": "martingale",
                              "correlation": "correlation", "box": "box"}
DASH = "---"
TOL = 1e-9


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path: Path) -> str:
    """Path relative to replication/, with ../ for the manuscript."""
    return Path(os.path.relpath(path.resolve(), ROOT)).as_posix()


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def history_record(market: str) -> dict:
    path, field = HISTORY[market]
    record = read_json(path)
    return record[field] if field else record


def day(text: str) -> str:
    """ISO date as in the manuscript, for example 2003-09-22 -> 22 Sep 2003."""
    year, month, dd = (int(part) for part in text.split("-"))
    return f"{dd} {MONTHS[month - 1]} {year}"


def records() -> Dict[str, dict]:
    """The raw fit records of the four examples, for active_limits and physical."""
    fits = read_json(FITS / "fits.json")["fits"]
    return {f"{market}/{model}": fits[f"{market}/{model}"] for market in mx.EXAMPLES for model in mx.MODELS}


def examples_historical(frame: pd.DataFrame) -> str:
    """W1.1 Historical estimates of quadratic LogSV with the estimation sample of each example."""
    part = frame[frame.model == "Quadratic"].set_index("market")
    lines = ["\\begin{tabular}{@{}llrrrrr@{}}\\toprule",
             "Example & Estimation sample & $\\theta_P$ & $\\kappa_1$ & $\\kappa_2$ & $\\beta_P$ & "
             "$\\varepsilon_P$\\\\\\midrule"]
    for market, (label, date) in mx.EXAMPLES.items():
        row, history = part.loc[market], history_record(market)
        cells = [f"{day(history['start'])} to {day(history['end'])}", mx.number(row.h_theta),
                 mx.number(row.h_kappa1, 2), mx.number(row.h_kappa2, 2), mx.number(row.h_beta),
                 mx.number(row.h_epsilon)]
        lines.append(f"{label}, {date} & " + " & ".join(cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def examples_parameters(frame: pd.DataFrame) -> str:
    """W1.2 Fitted parameters of quadratic LogSV; kappa_1 and kappa_2 are fixed at the historical values."""
    part = frame[frame.model == "Quadratic"].set_index("market")
    lines = ["\\begin{tabular}{@{}lrrrrrrr@{}}\\toprule",
             "Example & $\\sigma_0$ & $\\theta$ & $\\kappa_1$ & $\\kappa_2$ & $\\beta$ & $\\varepsilon$ & "
             "RMS\\\\\\midrule"]
    for market, (label, date) in mx.EXAMPLES.items():
        row = part.loc[market]
        cells = [mx.number(row.p_sigma0), mx.number(row.p_theta), mx.number(row.p_kappa1, 2),
                 mx.number(row.p_kappa2, 2), mx.number(row.p_beta), mx.number(row.p_volvol),
                 mx.number(row.rms_vol)]
        lines.append(f"{label}, {date} & " + " & ".join(cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def limit_words(active: Dict[str, str]) -> str:
    """The conditions of active_limits in words, each once and in the order of CONDITIONS, or a dash."""
    kinds = set((active or {}).values())
    require(kinds <= set(CONDITIONS), f"unknown conditions {kinds - set(CONDITIONS)}")
    return ", ".join(word for kind, word in CONDITIONS.items() if kind in kinds) or DASH


def all_models(frame: pd.DataFrame, raw: Dict[str, dict]) -> pd.DataFrame:
    """One row per example and specification with the values of W2 before formatting."""
    rows = []
    for market in mx.EXAMPLES:
        part = frame[frame.market == market].set_index("model")
        for model in mx.MODELS:
            row = part.loc[model]
            sigma0 = np.sqrt(row.p_v0) if model in VARIANCE_STATE else row.p_sigma0
            if model in LOGSV:
                vol_of_vol = np.hypot(row.p_beta, row.p_volvol)
                rho = row.p_beta / vol_of_vol
            else:
                vol_of_vol, rho = row.p_volvol, row.p_rho
            values = [sigma0, row.rms_vol, rho, vol_of_vol, row.A]
            require(all(np.isfinite(values)), f"{market}/{model}")
            rows.append(dict(market=market, model=model, sigma0=sigma0, rms=row.rms_vol, rho=rho,
                             vol_of_vol=vol_of_vol, A=row.A,
                             limits=limit_words(raw[f"{market}/{model}"]["active_limits"])))
    return pd.DataFrame(rows)


def all_models_cells(table: pd.DataFrame) -> pd.DataFrame:
    """Formatted cells of W2: three decimals for sigma_0, RMS and A, two for rho and vol of vol."""
    return pd.DataFrame(dict(market=table.market, model=table.model, name=table.model.map(mx.NAMES),
                             sigma0=table.sigma0.map(mx.number), rms=table.rms.map(mx.number),
                             rho=table.rho.map(lambda x: mx.number(x, 2)),
                             vol_of_vol=table.vol_of_vol.map(lambda x: mx.number(x, 2)),
                             A=table.A.map(mx.number), limits=table.limits))


def examples_all_models(cells: pd.DataFrame) -> str:
    """W2 Fitted parameters of the seven specifications, one group of rows per example."""
    columns = ["name", "sigma0", "rms", "rho", "vol_of_vol", "A", "limits"]
    lines = ["\\begin{tabular}{@{}lrrrrrl@{}}\\toprule",
             "Specification & $\\sigma_0$ & RMS & $\\rho$ & Vol of vol & $A$ & Limits\\\\\\midrule"]
    for i, (market, (label, date)) in enumerate(mx.EXAMPLES.items()):
        rule = "" if i == 0 else "\\midrule "
        lines.append(f"{rule}\\multicolumn{{{len(columns)}}}{{@{{}}l}}{{{label}, {date}}}\\\\")
        for _, row in cells[cells.market == market].iterrows():
            lines.append(" & ".join(row[c] for c in columns) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    return "\n".join(lines) + "\n"


def rows_of(tabular: str) -> Tuple[List[str], List[List[str]]]:
    """Header and body cells of a one-header tabular as written by make_exhibits."""
    lines = [line for line in tabular.strip().splitlines()
             if line and not line.startswith(("\\begin{tabular}", "\\bottomrule"))]
    split = [[cell.strip() for cell in re.sub(r"\\\\(\\midrule)?$", "", line).split(" & ")] for line in lines]
    return split[0], split[1:]


def manuscript_tabular(tex: str, label: str) -> str:
    """The tabular environment of the table with the given label."""
    end_label = tex.index(f"\\label{{{label}}}")
    start = tex.rindex("\\begin{tabular}", 0, end_label)
    stop = tex.index("\\end{tabular}", start) + len("\\end{tabular}")
    require(stop < end_label, f"tabular of {label}")
    return tex[start:stop]


def check_k1(historical: str, parameters: str) -> dict:
    """K1. Cells against the joint fragment; tabulars against tab:historical and tab:parameters."""
    joint_head, joint_body = rows_of(JOINT.read_text(encoding="utf-8"))
    joint = {row[0]: dict(zip(joint_head, row)) for row in joint_body}
    result = {}
    for name, text in (("examples_historical.tex", historical), ("examples_parameters.tex", parameters)):
        head, body = rows_of(text)
        shared = [column for column in head if column in joint_head]
        mismatches = [dict(example=row[0], column=column, table=cell, joint=joint[row[0]][column])
                      for row in body for column, cell in zip(head, row)
                      if column in shared and cell != joint[row[0]][column]]
        result[name] = dict(columns_compared=shared, cells_compared=len(body) * len(shared),
                            columns_not_in_joint=[c for c in head if c not in joint_head],
                            mismatches=mismatches)
    raw = MANUSCRIPT.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    tex = raw.decode("utf-8")
    for name, text, label in (("examples_historical.tex", historical, "tab:historical"),
                              ("examples_parameters.tex", parameters, "tab:parameters")):
        printed = manuscript_tabular(tex, label)
        result[name]["manuscript_label"] = label
        result[name]["manuscript_identical"] = printed == text.rstrip("\n")
    result["manuscript_md5"] = md5
    result["manuscript_md5_expected"] = md5 == MANUSCRIPT_MD5
    # The tables are checked against the manuscript on disk. If it is no longer the version of the brief,
    # the report says so and gives the md5 that was compared.
    result["pass"] = bool(all(not result[n]["mismatches"] and result[n]["manuscript_identical"]
                              for n in ("examples_historical.tex", "examples_parameters.tex")))
    return result


def check_k2(raw: Dict[str, dict]) -> dict:
    """K2. physical of every fit record of an example against the parameters of its history record."""
    result = {}
    for market in mx.EXAMPLES:
        history = history_record(market)
        estimates = history["parameters"]
        gaps = {key: max(abs(raw[f"{market}/{m}"]["physical"][key] - estimates[key]) for m in mx.MODELS)
                for key in PHYSICAL}
        dates = {raw[f"{market}/{m}"]["date"] for m in mx.MODELS}
        quadratic = raw[f"{market}/Quadratic"]
        speeds = all(quadratic["parameters"][k] == quadratic["physical"][k] for k in ("kappa1", "kappa2"))
        result[market] = dict(history=relative(HISTORY[market][0]) + (f" ({HISTORY[market][1]})"
                                                                      if HISTORY[market][1] else ""),
                              records=len(mx.MODELS), max_abs_difference=gaps,
                              history_date=history["date"], fit_date=sorted(dates),
                              sample=f"{history['start']} to {history['end']}",
                              fitted_speeds_equal_physical=bool(speeds),
                              pass_=bool(max(gaps.values()) <= TOL and dates == {history["date"]}
                                         and history["end"] < history["date"]))
        result[market]["pass"] = result[market].pop("pass_")
    result["tolerance"] = TOL
    result["pass"] = all(result[m]["pass"] for m in mx.EXAMPLES)
    return result


def check_k3(cells: pd.DataFrame) -> dict:
    """K3. Quadratic sigma_0 and RMS against tab:parameters; every A against examples_scores.tex."""
    tex = MANUSCRIPT.read_text(encoding="utf-8")
    head, body = rows_of(manuscript_tabular(tex, "tab:parameters"))
    printed = {row[0]: dict(zip(head, row)) for row in body}
    quadratic = cells[cells.model == "Quadratic"].set_index("market")
    level = []
    for market, (label, date) in mx.EXAMPLES.items():
        row = printed[f"{label}, {date}"]
        level.append(dict(example=label, sigma0=quadratic.loc[market, "sigma0"], sigma0_printed=row["$\\sigma_0$"],
                          rms=quadratic.loc[market, "rms"], rms_printed=row["RMS"]))
    level_ok = all(r["sigma0"] == r["sigma0_printed"] and r["rms"] == r["rms_printed"] for r in level)
    scores = {}
    lines = SCORES.read_text(encoding="utf-8").splitlines()
    for model in mx.MODELS:
        line = next(line for line in lines if line.startswith(mx.NAMES[model] + " & "))
        values = re.sub(r"\\\\$", "", line).split(" & ")[1:]
        a_cells = values[0::2]  # A and R alternate for each example
        require(len(a_cells) == len(mx.EXAMPLES), model)
        for market, cell in zip(mx.EXAMPLES, a_cells):
            scores[(market, model)] = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell).rsplit(" (", 1)[0]
    a_mismatches = [dict(market=r.market, model=r.model, table=r.A, scores=scores[(r.market, r.model)])
                    for r in cells.itertuples() if r.A != scores[(r.market, r.model)]]
    return dict(quadratic_against_tab_parameters=level, quadratic_pass=level_ok,
                A_cells_compared=len(scores), A_mismatches=a_mismatches,
                **{"pass": bool(level_ok and not a_mismatches)})


def protected_files() -> List[Path]:
    """Inputs that this run must not change: the two run folders, the history records and the manuscript."""
    files = [p for folder in (FITS, mx.HERE) for p in sorted(folder.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts]
    return files + [path for path, _ in HISTORY.values()] + [MANUSCRIPT]


def environment() -> dict:
    packages = {name: metadata.version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "stochvolmodels")}
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return dict(python=sys.version, executable=sys.executable, prefix=sys.prefix, platform=platform.platform(),
                git_head=head, packages=packages)


def fence(text: str) -> str:
    return "```latex\n" + text + "```\n"


def report(checks: dict, fragments: Dict[str, str], cells: pd.DataFrame) -> str:
    k1, k2, k3, k0 = checks["K1"], checks["K2"], checks["K3"], checks["K0"]
    status = lambda ok: "pass" if ok else "FAIL"
    yes = lambda ok: "yes" if ok else "NO"
    same = lambda ok: "identical" if ok else "DIFFERENT"
    spxw = cells[cells.market == "SPXW"].set_index("model").vol_of_vol
    k2_gap = max(max(v["max_abs_difference"].values()) for m, v in k2.items() if m in mx.EXAMPLES)
    lines = [
        "# Generated tables for the example parameters",
        "",
        "Date: 2026-12-20. Work package of `" + BRIEF + "` for \"What Is a Robust Stochastic",
        "Volatility Model?\". Written by `make_tables.py` in this folder. Nothing was fitted or repriced.",
        "",
        "Run from the repository root in `C:\\Python\\StochVolModels312` with",
        "`$env:PYTHONPATH = (Resolve-Path src).Path` and",
        "`python -B -m papers.robust_volatility_models_2026.replication.example_parameter_tables_20261220.make_tables`.",
        "",
        "## Outcome of the checks",
        "",
        "| Check | Outcome | Detail |",
        "|---|---|---|",
        f"| K1 | {status(k1['pass'])}{'' if k1['manuscript_md5_expected'] else ' (current manuscript)'} | "
        "Against the joint fragment "
        "`spx_risklab_exhibits_20261219/tables/examples_parameters.tex`: "
        f"{k1['examples_historical.tex']['cells_compared']} cells of `examples_historical.tex`, "
        f"{len(k1['examples_historical.tex']['mismatches'])} differ; "
        f"{k1['examples_parameters.tex']['cells_compared']} cells of `examples_parameters.tex`, "
        f"{len(k1['examples_parameters.tex']['mismatches'])} differ. Against the manuscript "
        f"(md5 `{k1['manuscript_md5']}`, as in the brief: {yes(k1['manuscript_md5_expected'])}): the tabular "
        f"of `tab:historical` is {same(k1['examples_historical.tex']['manuscript_identical'])}, that of "
        f"`tab:parameters` is {same(k1['examples_parameters.tex']['manuscript_identical'])}. |",
        f"| K2 | {status(k2['pass'])} | `physical` of the seven fit records of each example against theta, "
        f"kappa_1, kappa_2, beta and epsilon of its history record: largest absolute difference "
        f"{k2_gap:.1e} (tolerance {TOL:.0e}). Fit date equal to history date and sample ending before it "
        f"on all four examples: {yes(k2['pass'])}. |",
        f"| K3 | {status(k3['pass'])} | Quadratic LogSV sigma_0 and RMS against `tab:parameters` on the "
        f"four examples: {yes(k3['quadratic_pass'])}. {k3['A_cells_compared']} values of A against "
        f"`spx_risklab_exhibits_20261219/tables/examples_scores.tex`: {len(k3['A_mismatches'])} differ. |",
        f"| K0 | {status(k0['pass'])} | SHA-256 of {k0['files']} input files (the folders "
        "`spx_risklab_exhibits_20261219/` and `calibration_grid_report_20261219/`, the four history "
        f"records and the manuscript) before and after the run: {len(k0['changed'])} changed. |",
        "",
    ]
    if not k1["manuscript_md5_expected"]:
        lines += [
            f"The manuscript on disk is not the version of md5 `{MANUSCRIPT_MD5}` named in the brief. K1",
            f"compares the two fragments with the tabulars of the version on disk, md5 `{k1['manuscript_md5']}`.",
            "",
        ]
    lines += [
        "The Estimation sample column has no counterpart in the joint fragment and is checked against",
        "the manuscript only. In `examples_historical.tex`, kappa_1 and kappa_2 are the historical values",
        "(`physical`). The joint fragment prints the fitted values. They are fixed at the historical",
        "values in the calibration and equal them exactly in every quadratic LogSV record: "
        f"{yes(all(k2[m]['fitted_speeds_equal_physical'] for m in mx.EXAMPLES))}.",
        "",
        "## Notes for the port",
        "",
        "- Limits gives the kinds of the conditions in `active_limits`, each once, in the order Feller,",
        "  moment, martingale, correlation, box, as the brief lists them. `box` covers the level floor,",
        "  the cap on the 3/2 coordinate, the correlation cap and the loading floor. Table `tab:panel`",
        "  uses the finer labels of `LIMIT_NAMES` in `make_exhibits.py` (for example zero leverage,",
        "  level floor). The caption should say which vocabulary the column uses.",
        "- Vol of vol is the `volvol` parameter of each specification in its own parameterisation, and",
        "  sqrt(beta^2 + epsilon^2) for the two LogSV specifications. Its values are not comparable",
        f"  across specifications: on SPXW it is {spxw['Heston']} for Heston and {spxw['ThreeHalves']} for 3/2.",
        "  The caption should say so.",
        "- A zero correlation at the martingale limit is stored as -0.0 and printed as 0.00.",
        "- The group rows are `\\multicolumn{7}{@{}l}{<example label>}`, with a `\\midrule` before",
        "  every group but the first. The specifications follow the order of `tab:examples`.",
        "- The manuscript, `paper/`, the run folders and the package were not edited.",
        "  `stage_manuscript.py --sync` was not run. Nothing was committed.",
        "",
        "## Fragments",
        "",
    ]
    for name, text in fragments.items():
        lines += [f"### `tables/{name}`", "", fence(text)]
    lines += ["## Files", "",
              "- `make_tables.py`: the generator.",
              "- `tables/`: the three fragments, the tabular environment only.",
              "- `checks.json`: K0 to K3 in full.",
              "- `run_record.json`: environment, package versions and SHA-256 of the script, inputs and outputs.",
              ""]
    return "\n".join(lines)


class Locals(Enum):
    TABLES = 1


def run_local(local: Locals = Locals.TABLES) -> dict:
    if local != Locals.TABLES:
        raise ValueError(local)
    protected = protected_files()
    before = {relative(p): digest(p) for p in protected}

    frame = mx.load_fits(fits_dir=FITS)
    raw = records()
    cells = all_models_cells(all_models(frame, raw))
    fragments = {"examples_historical.tex": examples_historical(frame),
                 "examples_parameters.tex": examples_parameters(frame),
                 "examples_all_models.tex": examples_all_models(cells)}
    for name, text in fragments.items():
        mx.write(name, text, out=OUT)

    checks = {"K1": check_k1(fragments["examples_historical.tex"], fragments["examples_parameters.tex"]),
              "K2": check_k2(raw), "K3": check_k3(cells)}
    after = {relative(p): digest(p) for p in protected}
    checks["K0"] = {"files": len(before), "changed": sorted(k for k in before if before[k] != after.get(k)),
                    "pass": before == after}
    (HERE / "checks.json").write_text(json.dumps(checks, indent=1) + "\n", encoding="utf-8", newline="\n")
    (HERE / "REPORT.md").write_text(report(checks, fragments, cells), encoding="utf-8", newline="\n")

    inputs = [FITS / "fits.json", JOINT, SCORES, MANUSCRIPT] + [path for path, _ in HISTORY.values()]
    code = [Path(mx.__file__), Path(spx.__file__)]
    outputs = [OUT / name for name in fragments] + [HERE / "checks.json", HERE / "REPORT.md"]
    record = dict(brief=BRIEF, environment=environment(),
                  script={relative(Path(__file__)): digest(Path(__file__))},
                  reused_code_sha256={relative(p): digest(p) for p in code},
                  input_sha256_relative_to_replication={relative(p): digest(p) for p in inputs},
                  output_sha256_relative_to_replication={relative(p): digest(p) for p in outputs},
                  checks={k: checks[k]["pass"] for k in ("K0", "K1", "K2", "K3")})
    (HERE / "run_record.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record["checks"]))
    require(all(record["checks"].values()), "A check failed: see checks.json")
    return checks


if __name__ == "__main__":
    run_local(local=Locals.TABLES)
