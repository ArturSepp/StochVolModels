"""Replay the paper exhibit generators on either archived panel, with no solver calls."""

from contextlib import redirect_stdout
from io import StringIO
import os
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from . import simulation as sim
from ..own_speed_exhibits_20261220 import results as res, compact
from ..own_speed_panel_20261220 import analyse
from ..heston_free_panel_20261220 import run as free

HERE, BASE, OLD, PRIOR = sim.HERE, sim.BASE, sim.OLD, sim.rv.BASE
PAPER = HERE.parents[1] / "paper/robust_volatility_models.tex"
BRIEF = HERE.parents[1] / "agents/2026-12-21_SOL_BRIEF_warmup_exhibits.md"
core = sim.core
check = core.require
write = sim.rv.design.write_json
read = core.read
BASIC = [
    "panel_macros",
    "solver_accuracy",
    "panel_summary",
    "example_parameter_rows",
    "examples_scores",
    "option-panel-compact",
]
CSV = ["binding-constraints.csv", "option-panel-compact.csv"]
TEX = [n + ".tex" for n in BASIC + ["mc_rows"]]
FULL = ["macros.tex", "panel_row.tex"]
PNG = "figures/example_smiles.png"
MACROS = {
    "panel_macros": "panel_macros.tex",
    "history_macros": "binding-constraints.csv",
    "heston_free_macros": "tables/macros.tex",
}
PATTERN = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}$")


def csv(file):
    return pd.read_csv(file, float_precision="round_trip")


def text(file):
    return file.read_text(encoding="utf8")


def save(path, body):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(body.rstrip() + "\n", encoding="utf8", newline="\n")


def inputs():
    paths = [
        PAPER,
        BRIEF,
        Path(__file__),
        res.ex.HISTORY,
        OLD / PNG,
        res.OLD / "fits.json",
        res.OLD / "exhibit_values.json",
    ]
    paths.extend(Path(m.__file__) for m in (compact, analyse, res.ex, res.prev, free))
    paths.extend(res.ex.PANEL / n for n in ["screen.csv", "quotes.csv", "gld_dependence.csv"])
    paths.extend(OLD / "tables" / n for n in TEX + CSV)
    paths.extend(free.TABLES / n for n in FULL)
    paths.extend(
        OLD / "monte_carlo" / n
        for n in ("quotes.csv", "results.json", "surfaces.csv", "models.csv", "reruns.csv")
    )
    paths.extend((OLD / "references").glob("*.json"))
    for root in [PRIOR, free.HERE]:
        rec = root / "run_record.json"
        paths.append(rec)
        actual = read(rec)["outputs_sha256_relative_to_here"]
        files = (
            [
                "fits.json",
                "historical.csv",
                "parameters.csv",
                *csv(PRIOR / "historical.csv").history_file,
            ]
            if root == PRIOR
            else [sim.relative(p).split(root.name + "/")[-1] for p in free.FITS.glob("*.json")]
        )
        for f in files:
            check(core.digest(root / f) == actual[f], f)
            paths.append(root / f)
    return sim.hashes(paths)


def adapt(src, data):
    """Make a temporary schema view for compact.py. Point to the verified histories."""
    src.mkdir()
    hashes = {}
    rows = []
    for h in csv(BASE / "historical.csv").itertuples():
        path = BASE / "histories" / h.asset.lower() / h.date / h.model / "history.json"
        r = read(path)
        rel = Path(os.path.relpath(path, src)).as_posix()
        hashes[rel] = core.digest(path)
        check(
            h.new_speed == r["speed"]
            and h.n - h.scored == 21
            and h.start == r["start"]
            and h.end == r["end"],
            rel,
        )
        rows.append(
            dict(
                asset=h.asset,
                market=h.market,
                date=h.date,
                model=h.model,
                start=h.start,
                end=h.end,
                speed=r["speed"],
                historical_rms=r["stationary_rms_vol"],
                history_file=rel,
                **r["parameters"],
            )
        )
    pd.DataFrame(rows).to_csv(src / "historical.csv", index=False)
    analyse.parameters({}, data).to_csv(src / "parameters.csv", index=False)
    (src / "fits.json").write_bytes((BASE / "fits.json").read_bytes())
    hashes.update({p.name: core.digest(p) for p in src.iterdir()})
    write(src / "run_record.json", {"outputs_sha256_relative_to_here": hashes})


def controls(warm, src, data, work):
    """Supply seven controls for the example generator and all 38 for the panel."""
    sha = core.digest(src / "fits.json")
    keys = list(read(res.OLD / "fits.json")["reference"])

    def archived(p):
        item = read(p)
        check(item["inputs"] == sha, p.name)
        return item["fit"]

    if warm:
        full = data["unrestricted"]
        costs = csv(BASE / "heston_feller_cost.csv").set_index("key")
        refs = {}
        for k, r in full.items():
            c = costs.loc[k]
            reference = dict(
                rmse_pp=c.new_rmse_pp, parameters={n: c["new_param_" + n] for n in r["parameters"]}
            )
            np.testing.assert_allclose(
                [reference["rmse_pp"], *reference["parameters"].values()],
                [r["rmse_pp"], *r["parameters"].values()],
                atol=1e-14,
                rtol=1e-14,
                err_msg=k,
            )
            if k in keys:
                refs[k] = reference
    else:
        full = {k: archived(free.destination(k)) for k in data["fits"] if k.endswith("/Heston")}
        refs = {k: archived(OLD / "references" / (k.replace("/", "_") + ".json")) for k in keys}
    checks = free.check_references(full, refs)
    check(
        len(full) == 38 and len(checks) == 7 and all(r["passed"] for r in checks), "Heston controls"
    )
    (work / "references").mkdir()
    for k, r in full.items():
        check(
            r["parameters"]["kappa"] == data["fits"][k]["own_speed"]
            and not r["impose_feller"]
            and r["status"] == "validated",
            k,
        )
        if k in keys:
            write(
                work / "references" / (k.replace("/", "_") + ".json"),
                dict(inputs=sha, fit=r if warm else refs[k]),
            )
    return full, checks


def mc_rows(fits, root):
    # Rebuild the archived MC table from contract outputs, without simulating the old panel.
    q = csv(root / "monte_carlo/quotes.csv")
    cheb = {k: (np.array(r["prices"]), np.array(r["iv"]), r["rmse_pp"]) for k, r in fits.items()}
    cases, _ = res.grid.mc_surfaces(q, cheb)
    models = res.grid.summarise(cases)
    pd.testing.assert_frame_equal(
        models.reset_index(drop=True), csv(root / "monte_carlo/models.csv"), atol=1e-12, rtol=1e-12
    )
    return (
        "\n".join(
            name + " & " + " & ".join(values) + r"\\"
            for name, values in res.grid.printed_mc(models).items()
        )
        + "\n"
    )


def parse_macros(lines):
    pairs = []
    for line in lines:
        match = PATTERN.fullmatch(line)
        if not match:
            break
        pairs.append(match.groups())
    check(len(dict(pairs)) == len(pairs) > 0, "Macro syntax or duplicate")
    return dict(pairs)


def after(paper, marker):
    matches = [i for i, s in enumerate(paper) if s.startswith("% Source:") and marker in s]
    check(len(matches) == 1, marker)
    return paper[matches[0] + 1 :]


def format_fragments(work, mean):
    paper = text(PAPER).splitlines()
    folder = work / "tables"
    raw = {n: text(folder / n) for n in TEX}
    public = {n: raw[n] for n in TEX}
    public["examples_scores.tex"] = raw["examples_scores.tex"].replace("$A$ & $R$", "RMSE & Rel.")
    public["panel_summary.tex"] = (
        raw["panel_summary.tex"]
        .replace("$A$ over the panel", "RMSE")
        .replace("Lowest $A$ among", "Lowest RMSE")
        .replace(r"\bottomrule\end{tabular}", r"\midrule")
    )
    public["heston_free_row.tex"] = text(work / "free/tables/panel_row.tex").replace(
        "Heston without Feller &", "Heston, no Feller &"
    )
    key = "option-panel-compact.tex"
    opt = raw[key].replace(" & RMS & ", r" & $\sigma_\infty$ & ").replace("$D$", r"$\nu,v$")
    caption = next(s for s in after(paper, key) if s.startswith(r"\caption"))
    public[key] = (
        "\n".join(caption if s.startswith(r"\caption") else s for s in opt.splitlines()) + "\n"
    )
    binds = (
        csv(folder / "binding-constraints.csv")
        .query("stage=='historical' and asset=='All'")
        .set_index("model")
    )
    check(binds.loc["All", "moment"] == binds.loc["GARCH diffusion", "moment"], "Historical moment")
    history = {
        "histFits": str(binds.loc["All", "fits"]),
        "histIndexBinds": str(binds.loc["All", "index_map"]),
        "garchHistMomentBinds": str(binds.loc["GARCH diffusion", "moment"]),
    }
    panel = parse_macros(raw["panel_macros.tex"].splitlines())
    full = parse_macros(text(work / "free/tables/macros.tex").splitlines())
    check(full["spxFellerShare"] == panel["spxFellerShare"], "SPXW Feller share")
    full["hestonFreeMeanA"] = f"{mean:.3f}"
    values = {}
    for n, d in zip(MACROS, [panel, history, full], strict=True):
        names = parse_macros(after(paper, MACROS[n]))
        check(not names.keys() & values.keys(), "Overlapping macro definitions")
        public[n + ".tex"] = "".join(rf"\newcommand{{\{k}}}{{{d[k]}}}" + "\n" for k in names)
        values.update({k: dict(value=d[k], file=n + ".tex") for k in names})
    check(len(values) == 89, "Manuscript macro count")
    return public, values


def compare(work, fragments):
    pairs = [(work / "tables" / n, OLD / "tables" / n) for n in TEX + CSV] + [
        (work / "free/tables" / n, free.TABLES / n) for n in FULL
    ]
    raw = {sim.relative(p): text(t) == text(p) for t, p in pairs}
    raw[sim.relative(OLD / PNG)] = core.digest(OLD / PNG) == core.digest(work / PNG)
    with Image.open(OLD / PNG) as old, Image.open(work / PNG) as new:
        pixels = np.array_equal(np.asarray(old), np.asarray(new))
    paper = text(PAPER)
    return dict(
        archived=raw,
        pixels_equal=pixels,
        manuscript={k: v.rstrip() in paper for k, v in fragments.items()},
    )


class HistoricalView:
    """After compact has hashed the original bytes, project onto supported coordinates.

    The old histogram has no label for a historical L ceiling. Keep those observations
    separately and expose only the requested historical columns in the published CSV.
    """

    def __init__(self):
        self.ceilings = []

    def loads(self, buf):
        r = json.loads(buf)
        if "optimizer_fields" in r and "L" in r["optimizer_fields"]:
            j = r["optimizer_fields"].index("L")
            lo, hi = r["bounds"][j]
            x = r["runs"][r["selected_start"] - 1]["x"][j]
            if hi - x < 1e-4 * (hi - lo):
                check(
                    r["case"] == "spx" and r["model"] == "ThreeHalves" and hi == 0.75,
                    "Unexpected historical ceiling",
                )
                self.ceilings.append(
                    dict(
                        asset=r["case"].upper(),
                        date=r["date"],
                        model=r["model"],
                        level=x,
                        ceiling=hi,
                    )
                )
                r["optimizer_fields"].pop(j)
                r["bounds"].pop(j)
                for run in r["runs"]:
                    run["x"].pop(j)
        return r


def generate(warm, work):
    src = work / "source" if warm else PRIOR
    data = read((BASE if warm else PRIOR) / "fits.json")
    if warm:
        adapt(src, data)
    full, checks = controls(warm, src, data, work)
    tab = work / "tables"
    other = work / "free"
    (other / "tables").mkdir(parents=True)
    with redirect_stdout(StringIO()), res.ex.plt.rc_context():
        with patch.multiple(res, BASE=src, HERE=work, TABLES=tab, OUT=work / "monte_carlo"):
            res.tables(data["fits"])
        view = HistoricalView()
        with patch.multiple(compact, src=src, work=work, out=tab, json=view if warm else json):
            compact.run_local()
        with patch.multiple(free, BASE=src, HERE=other, TABLES=other / "tables"):
            free.report(data["fits"], full, checks)
    save(tab / "mc_rows.tex", mc_rows(data["fits"], HERE if warm else OLD))
    mean = float(np.mean([r["rmse_pp"] for r in full.values()]))
    fragments, values = format_fragments(work, mean)
    result = dict(macros=values, unrestricted_mean=mean)
    if not warm:
        result["K2"] = compare(work, fragments)
    else:
        check(fragments["mc_rows.tex"] == text(HERE / "tables/mc_rows.tex"), "MC rows")
        for n, v in fragments.items():
            if n != "mc_rows.tex":
                save(HERE / "tables" / n, v)
        check(len(view.ceilings) == 9, "Level ceiling diagnostics")
        pd.DataFrame(view.ceilings).sort_values("date").to_csv(
            HERE / "tables/historical_levels_at_cap.csv", index=False
        )
        binds = csv(tab / CSV[0]).query("stage=='historical'")
        binds[
            [
                "stage",
                "model",
                "asset",
                "fits",
                "index_map",
                "moment",
                "kappa_Q_min",
                "c_Q_min",
                "pricing_margin_min",
            ]
        ].to_csv(HERE / "tables/historical_binds.csv", index=False)
        (HERE / "tables" / CSV[1]).write_bytes((tab / CSV[1]).read_bytes())
        (HERE / "figures").mkdir(exist_ok=True)
        (HERE / PNG).write_bytes((work / PNG).read_bytes())
    return result


def build():
    sim.run_local(sim.Locals.VERIFY)
    result = {}
    for name in ("old", "new"):
        with TemporaryDirectory(dir=HERE, prefix="schema_") as folder:
            result[name] = generate(name == "new", Path(folder))
        print(
            name,
            [
                k
                for d in ("archived", "manuscript")
                for k, ok in result[name].get("K2", {}).get(d, {}).items()
                if not ok
            ],
            result[name]["unrestricted_mean"],
        )
    return result


if __name__ == "__main__":
    inputs()
    build()
