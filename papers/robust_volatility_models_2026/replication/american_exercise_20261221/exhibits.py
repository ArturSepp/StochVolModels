"""Build the direct-c exhibits locally and check the original panel against the frozen fragments."""

from __future__ import annotations
import argparse
import re
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from .calibrate import HERE, BASE, OLD_FREE, OUT, REP, core, free, require
from ..direct_c import exhibits as e, run as direct

ex = e.res.ex
PANEL = REP / "calibration_panel_20261217"
OLD = BASE / "tables"
HISTORY = ("histFits", "histIndexBinds", "garchHistMomentBinds")
CONTROLS = (
    "fellerCostMax",
    "fellerCostMedian",
    "logsvBelowHestonFree",
    "hestonFreeFellerViolations",
    "hestonFreeMeanA",
)
EXTRA = {
    ("alpha.lower", "moment"): "shape floor",
    ("volvol.upper", "box"): "vol-of-vol cap",
    ("sigma0.lower", "box"): "initial floor",
    ("sigma0.upper", "box"): "initial cap",
    ("theta.upper", "box"): "level cap",
    ("c.lower", "box"): "c floor",
    ("c.upper", "box"): "c cap",
}


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def speeds(values):
    out = []
    for r in values.values():
        f, x = np.array(r["fixed_x"]), np.array(r["x"])
        changes = np.maximum(f[2:4] / x[2:4], x[2:4] / f[2:4])
        active = r["active_limits"]
        gain = r["fixed_rmse_pp"] - r["rmse_pp"]
        require(abs(gain - r["improvement_pp"]) < 1e-10, r["market"])
        out.append(
            dict(
                market=r["market"],
                asset=r["asset"],
                date=r["date"],
                fixed=r["fixed_rmse_pp"],
                rmse=r["rmse_pp"],
                gain=gain,
                **dict(zip(free.FIELDS, x, strict=True)),
                old_kappa1=f[2],
                old_kappa2=f[3],
                active=" ".join(active),
                interior=not active,
                speed_limit=any(k.startswith("kappa") for k in active),
                k1_near=r["speed_bound"],
                k1_cap="kappa1.upper" in active,
                k2_floor="kappa2.lower" in active,
                k2_beta="kappa2.lower" in active and x[4] > 0,
                half=r["half_life_days"],
                short=r["short_half_life"],
                fixed_short=365 * np.log(2) / (f[2] + f[1] * f[3]) < 15,
                small=abs(gain) < 0.05,
                moved=changes.max() > 2,
                factor=changes.max(),
                moved_small=changes.max() > 2 and abs(gain) < 0.05,
                ref_gap=r["reference_gap_pp"],
            )
        )
    z = pd.DataFrame(out).sort_values(["asset", "date"])
    obj = {
        k: int(z[k].sum())
        for k in (
            "speed_limit",
            "interior",
            "k1_near",
            "k1_cap",
            "k2_floor",
            "k2_beta",
            "short",
            "fixed_short",
            "small",
            "moved",
            "moved_small",
        )
    }
    obj.update(
        fixed=z.fixed.mean(),
        rmse=z.rmse.mean(),
        gain=z.gain.mean(),
        btc=100 * z.loc[z.asset == "BTC", "gain"].sum() / z.gain.sum(),
        regressed=int((z.gain < -1e-8).sum()),
        n=len(z),
    )
    require(obj["n"] == 38 and z.market.nunique() == 38, "speed sample")
    return z, obj


def screen(source):
    quotes = csv(source / "quotes.csv")
    data = core.read(source / "design.json")
    s = csv(PANEL / "screen.csv")
    for i, m in s.market.items():
        d = data[m]
        s.loc[i, ["raw", "selected", "skew_class"]] = [
            (quotes.market == m).sum(),
            sum(d["counts"]),
            d["skew_class"],
        ]
        s.loc[i, ["n1", "n2", "n3", "n4"]] = d["counts"]
        s.loc[i, [f"skew{j}_pp" for j in range(1, 5)]] = d["skew_pp"]
    check = ex.selected_quotes(source).groupby("market").size()
    np.testing.assert_array_equal(check.loc[s.market], s.selected)
    require(len(s) == 38 and len(quotes) == s.raw.sum(), "Quote count")
    return s


def write_panel(tab, data, cost):
    z = csv(OLD / "panel.csv")
    for i, r in z.iterrows():
        fit = data["fits"][r.market + "/" + r.model]
        for k in ("quotes", "rmse_pp", "relative_pct", "coverage_pct"):
            z.at[i, k] = fit[k]
    z.scenario = "american_exercise"
    z["rank_six"] = z.rmse_pp.where(z.model.ne("Gaussian")).groupby(z.market).rank(method="min")
    for name in ("rmse_pp", "relative_pct", "coverage_pct"):
        z["rank_" + name] = (
            z.groupby("market")[name]
            .rank(method="min", ascending=name != "coverage_pct")
            .astype(int)
        )
    z.to_csv(tab / "panel.csv", index=False)
    rows = []
    for scope in ("All", "SPX", "GLD", "TLT", "BTC"):
        part = z if scope == "All" else z.loc[z.asset == scope]
        for model, g in part.groupby("model"):
            rows.append(
                dict(
                    scope=scope,
                    scenario="american_exercise",
                    model=model,
                    n=len(g),
                    rmse_pp=g.rmse_pp.mean(),
                    relative_pct=g.relative_pct.mean(),
                    coverage_pct=g.coverage_pct.mean(),
                    mean_rank=g.rank_rmse_pp.mean(),
                    wins=(g.rank_rmse_pp == 1).sum(),
                    wins_six=(g.rank_six == 1).sum() if model != "Gaussian" else np.nan,
                    relative_wins=(g.rank_relative_pct == 1).sum(),
                    coverage_wins=(g.rank_coverage_pct == 1).sum(),
                    median_rmse=g.rmse_pp.median(),
                    mean_history_rank=g.historical_rank.mean(),
                    history_wins=(g.historical_rank == 1).sum(),
                )
            )
    result = pd.DataFrame(rows)
    for k, v in dict(
        model_rank="rmse_pp",
        relative_rank="relative_pct",
        coverage_rank="coverage_pct",
        history_rank="mean_history_rank",
    ).items():
        result[k] = (
            result.groupby("scope")[v]
            .rank(method="min", ascending=k != "coverage_rank")
            .astype(int)
        )
    result.sort_values(["scope", "model_rank"]).to_csv(tab / "model_summary.csv", index=False)
    assets = result.pivot(index="scope", columns="model", values="rmse_pp").loc[
        ["SPX", "GLD", "TLT", "BTC", "All"], ex.MODELS
    ]
    ctrl = cost.assign(asset=cost.market.map(z.set_index("market").asset.to_dict()))
    assets["Heston_no_Feller"] = ctrl.groupby("asset").without.mean()
    assets.loc["All", "Heston_no_Feller"] = ctrl.without.mean()
    assets["surfaces"] = result.groupby("scope").n.first()
    assets.rename_axis("asset").to_csv(tab.parent / "asset_summary.csv")
    native = csv(OLD / "three_halves.csv")
    for i, m in native.market.items():
        r = data["fits"][m + "/ThreeHalves"]
        p, s = r["parameters"], r["stationary"]
        for key, val in dict(
            nu_Q=p["volvol"],
            rho_Q=p["rho"],
            sigma0=np.sqrt(p["v0"]),
            rmse_pp=r["rmse_pp"],
            relative_pct=r["relative_pct"],
            coverage_pct=r["coverage_pct"],
            c_Q=p["c"],
            alpha_Q=s["alpha"],
            rms_Q=s["rms"],
            cv_Q=s["cv_variance"],
            floor_Q=s["alpha"] <= e.FLOOR + e.TOL,
        ).items():
            native.at[i, key] = val
    with patch.object(direct, "TAB", tab):
        direct.native_table(native)
    return assets


def write_fragments(tab, frame, s, rows):
    def save(k, v):
        (tab / (k + ".tex")).write_text(v.strip() + "\n", encoding="utf8")

    save("examples_scores", ex.examples_scores(frame, s).replace("$A$ & $R$", "RMSE & Rel."))
    save(
        "panel_summary",
        ex.panel_summary(frame)
        .replace("$A$ over the panel", "RMSE")
        .replace("Lowest $A$ among", "Lowest RMSE")
        .replace(r"\bottomrule\end{tabular}", r"\midrule"),
    )
    pars = []
    for line in ex.examples_parameters(frame).splitlines()[2:6]:
        c = line.removesuffix(r"\\").split(" & ")
        pars.append(" & ".join(c[j] for j in [0, 1, 3, 4, 5, 7, 9, 10]) + r"\\")
    save("example_parameter_rows", "\n".join(pars))
    lines = ex.solver_accuracy(frame).splitlines()
    lines[0] = lines[0].replace("llrrr", "llrr")
    lines[1] = r"Specification & Independent reference & Fits & Largest gap\\\midrule"
    for i in range(2, 9):
        cells = lines[i].split(" & ")
        lines[i] = " & ".join(cells[:3] + cells[-1:])
    save("solver_accuracy", "\n".join(lines))
    line, _ = e.free.panel_row(rows)
    save("heston_free_row", line.replace("Heston without Feller &", "Heston, no Feller &"))


def values(frame, s, cost, hist, detail, histcounts, stats, root, source):
    a = frame.pivot(index="market", columns="model", values="A")
    q = frame.loc[frame.model == "Quadratic"].set_index("market")
    h = hist.loc[hist.model == "Quadratic"].set_index("market")
    c = cost.assign(difference_pp=cost.cost, without_feller_pp=cost.without)
    v = ex.macros(frame, s, c, panel=source, fits_dir=root)
    v.update(histcounts)
    g = a.loc["GLD 2024-03-28"]
    months = csv(source / "gld_dependence.csv")
    v.update(
        threeHalvesShapeBinds=str(int(detail.option_shape.sum())),
        referenceGapMax=f"{np.ceil(1.0e6 * frame.reference_gap.max()) / 100:.2f}",
        gldGapThree=f"{g.Quadratic - g.ThreeHalves:.2f}",
        logsvMarginMin=f"{(q.p_kappa2 - q.p_beta).min():.3f}",
        otherLossMax=f"{(a.Quadratic - a.min(axis=1)).loc[q.index[q.asset != 'BTC']].max():.3f}",
        gldAvailableTwentyFive=str(
            int((months.date.str.startswith("2025") & months["class"].ne("unavailable")).sum())
        ),
        spxFellerShare=f"{100 * float(cost.set_index('market').at['SPXW', 'cost']) / (a.at['SPXW', 'Heston'] - a.at['SPXW', 'Quadratic']):.0f}",
        fellerCostMax=f"{cost.cost.max():.3f}",
        fellerCostMedian=f"{cost.cost.median():.3f}",
        hestonFreeFellerViolations=str(int((cost.ratio > 1).sum())),
        logsvBelowHestonFree=str(int((cost.quadratic < cost.without).sum())),
        hestonFreeMeanA=f"{cost.without.mean():.3f}",
        unrestrictedFits=str(stats["n"]),
        unrestrictedSpeedBound=str(stats["k1_near"]),
        unrestrictedShortHalfLife=str(stats["short"]),
        unrestrictedMeanA=f"{stats['rmse']:.3f}",
    )
    ratio = np.hypot(q.p_beta, q.p_volvol) / h.v
    for key, x in [("Min", ratio.min()), ("Median", ratio.median()), ("Max", ratio.max())]:
        v["loadingRatio" + key] = f"{x:.2f}"
    return v


def macros(tab, v, test):
    original = (HERE / "prior_macros.tex").read_text(encoding="utf-8-sig")
    old = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", original))
    require(len(old) == 90 and not (set(old) - set(v)), set(old) - set(v))
    blocks = {"panel_macros": [], "history_macros": [], "heston_free_macros": []}
    rows = []
    for k, before in old.items():
        name = (
            "history_macros"
            if k in HISTORY
            else "heston_free_macros"
            if k in CONTROLS
            else "panel_macros"
        )
        blocks[name].append("\\newcommand{\\" + k + "}{" + v[k] + "}")
        rows.append(dict(file=name + ".tex", macro=k, old=before, new=v[k], changed=before != v[k]))
    for name, lines in blocks.items():
        (tab / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")
    df = pd.DataFrame(rows)
    df.to_csv(tab / "macro_changes.csv", index=False)
    free.write(tab.parent / "exhibit_values.json", {k: v[k] for k in old})
    print("Macro differences", df.changed.sum(), flush=True)
    if test:
        print(df[df.changed].to_string(index=False))
        for file in tab.glob("*.tex"):
            if file.stem.endswith("macros"):
                continue
            ref = (OLD / file.name).read_text(encoding="utf8").strip().splitlines()
            got = file.read_text(encoding="utf8").strip().splitlines()
            require(ref == got, file.name)
        require(not df.changed.any(), "Check macro differences")
    else:
        shutil.copyfile(tab / "macro_changes.csv", HERE / "macros_old_new.csv")


def build(root, test):
    tab = root / "tables"
    tab.mkdir(exist_ok=True)
    source = PANEL if test else HERE
    if not test:
        g = csv(HERE / "monthly/GLD_3pp.csv")
        g.assign(year=g.date.str[:4].astype(int)).to_csv(source / "gld_dependence.csv", index=False)
    fits_dir = BASE if test else root
    data = core.read(fits_dir / "fits.json")
    hist = csv(fits_dir / "historical.csv")
    six = core.read(OLD_FREE / "fits.json" if test else OUT / "unrestricted_quadratic.json")["fits"]
    both = {}
    for stage, arr in (("old", core.read(OLD_FREE / "fits.json")["fits"]), ("new", six)):
        rows, both[stage] = speeds(arr)
        rows.to_csv(root / ("speeds_" + stage + ".csv"), index=False)
    print("Speeds", both["new"], flush=True)
    free.write(root / "speed_counts.json", both)
    s = screen(source)
    s.to_csv(root / "screen.csv", index=False)
    with (
        patch.multiple(e, HERE=root, TAB=tab, FIG=root / "figures", FITS=fits_dir / "fits.json"),
        patch.dict(ex.LIMIT_NAMES, EXTRA),
        patch.object(e.free, "BASE", fits_dir),
    ):
        frame = ex.load_fits(fits_dir)
        detail, histcounts = e.limits(hist, data["fits"])
        e.medians(data)
        rows = e.free.comparisons(data["fits"], data["unrestricted"])
        cost = pd.DataFrame(rows)
        cost.to_csv(root / "heston_feller_cost.csv", index=False)
        assets = write_panel(tab, data, cost)
        print(assets.round(4).to_string(), flush=True)
        write_fragments(tab, frame, s, rows)
        v = values(frame, s, cost, hist, detail, histcounts, both["new"], fits_dir, source)
        macros(tab, v, test)
    if not test:
        for path in [
            BASE / "stationary_summary.csv",
            OLD / "filter_estimates.tex",
            *(BASE / "figures").glob("*"),
            *(BASE / "histories").rglob("history.json"),
        ]:
            if path.is_file():
                dest = root / path.relative_to(BASE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        require(
            not (
                {p.name for p in OLD.glob("*")} - {p.name for p in tab.glob("*")} - {"mc_rows.tex"}
            ),
            "Missing outputs",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    if parser.parse_args().baseline:
        with TemporaryDirectory(dir=HERE) as tmp:
            build(Path(tmp), True)
    else:
        build(OUT, False)
