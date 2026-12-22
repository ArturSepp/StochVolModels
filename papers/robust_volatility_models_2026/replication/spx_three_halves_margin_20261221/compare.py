"""Verify native drift coordinates and compare option fits to all three level experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import fit
from .fit import (
    HERE,
    BASE,
    OLD,
    REPO,
    NAME,
    core,
    h,
    hf,
    legacy,
    read,
    write,
    check,
    previous,
    location,
    MAIN,
    TEST,
)
from .historical_check import CAPS, key, cap_name, read_frame

LABELS = [cap_name(c) for c in CAPS] + [key(TEST), key(MAIN)]
METRICS = previous.METRICS


def round_trip():
    """Check both inverse maps, the moment identity and the martingale inequality."""
    count = 0
    for margin in (MAIN, TEST):
        for a in (5.1, 5.8):
            upper = a / 0.01**2
            d = dict(
                physical=dict(kappa=a),
                margin=margin,
                bounds=[[0.025, 0, -0.98, 0.4], [0.8, upper, 0.8, 65.0]],
            )
            for rho in (-0.98, 0.0, 0.8):
                for nu in (0.4, 12.0, 65.0):
                    for share in (0.0, 0.01, 0.5, 1.0):
                        y = np.array([0.19, share * upper, rho, nu])
                        x = fit.decode(d, y)
                        p = fit.parameters(NAME, d["physical"], x)
                        m = fit.metrics(a, p.c, nu)
                        check(
                            p.c + 0.5 * nu**2 >= rho * nu - 1e-12
                            and m["alpha"] >= 2 + margin - 1e-12,
                            "Constraints",
                        )
                        L = m["implied_level"]
                        actual = core.parameters(NAME, d["physical"], [0.19, L, rho, nu])
                        np.testing.assert_allclose(actual.c, p.c, rtol=1e-12)
                        projected = fit.option_starts(d, [[0.19, L, rho, nu]])[0]
                        np.testing.assert_allclose(projected, y, rtol=1e-12, atol=1e-10)
                        np.testing.assert_allclose(
                            m["second_moment"], m["rms"] ** 2 * a / p.c, rtol=1e-10
                        )
                        count += 1
    return count


def verify_hashes(record):
    r = read(record)
    for name, sha in (r["inputs"] | r["outputs"]).items():
        check(core.digest(REPO / name) == sha, name)
    return r


def option_row(case, r, before, margin):
    label = r["market"]
    s = core.surface(h.design.HERE, label)
    scores = previous.metrics(s, r)
    params = r["parameters"]
    a, c, rho, nu = params["a"], params["c"], params["rho"], params["volvol"]
    stat = fit.metrics(a, c, nu)
    np.testing.assert_allclose(
        [stat["rms"], stat["second_moment"]],
        [r["stationary_rms_vol"], r["moments"][1]],
        atol=0,
        rtol=1e-9,
    )
    iv = np.asarray(r["iv"])
    reference = 100 * abs(iv - np.array(r["reference_iv"])).max()
    grid = 100 * abs(iv - np.array(r["iv_finer"])).max()
    np.testing.assert_allclose(
        [reference, grid], [r["reference_gap_pp"], r["grid_gap_pp"]], rtol=0, atol=1e-12
    )
    check(
        max(reference, grid) < h.design.TOL
        and r["shape"]
        and r["method"] == "Analytical"
        and r["status"] == "validated",
        label,
    )
    runs = r["attempts"][-1]["runs"]
    check(len(runs) == 2 and all(i["success"] for i in runs), label)
    if margin:
        check(params == vars(fit.parameters(NAME, r["physical"], r["x"])), label)
        for run in runs:
            for vec in [run["initial"], run["x"]]:
                check(vec[1] >= fit.lower_c(vec[3], margin, vec[2]) - 1.0e-10, label)
        check(stat["alpha"] >= 2 + margin - 1e-12 and c + 0.5 * nu**2 - rho * nu >= -1.0e-12, case)
    mid = s.selected.mid_iv.to_numpy()
    w = s.selected.weight.to_numpy()
    ref_rmse = np.sqrt(np.sum(w * (100 * (np.array(r["reference_iv"]) - mid)) ** 2))
    return dict(
        case=case,
        market=label,
        date=r["date"],
        quotes=len(iv),
        a=a,
        c=c,
        nu=nu,
        rho=rho,
        sigma0=np.sqrt(params["v0"]),
        **stat,
        margin=margin,
        moment_bind=bool(margin and stat["alpha"] - 2 - margin <= 1e-7),
        rho_floor="rho.lower" in r["active_limits"],
        martingale_slack=c + 0.5 * nu**2 - rho * nu,
        active_limits=", ".join(r["active_limits"]),
        **dict(zip(METRICS, scores, strict=True)),
        **{"delta_" + f: r[f] - before[f] for f in METRICS},
        analytical_rmse_pp=ref_rmse,
        max_iv_change_pp=100 * max(abs(iv - np.asarray(before["iv"]))),
        raw_inside=r["inside"],
        grid_gap_pp=grid,
        reference_gap_pp=reference,
        start_gap=abs(runs[0]["loss"] - runs[1]["loss"]),
        seconds=r["wall_s"],
    )


def run_local():
    nt = round_trip()
    print("Coordinate checks", nt, flush=True)
    fit.run_local(fit.Locals.VERIFY)
    rec = verify_hashes(HERE / "history_checks.json")
    saved = verify_hashes(HERE / "fit_record.json")
    old = read(BASE / "fits.json")["fits"]
    markets = legacy.cases()
    baseline = read_frame(OLD / "model_summary.csv")
    histories = read_frame(HERE / "history_comparison.csv")
    outputs = []
    all_scores = []
    summary = []
    for scenario in LABELS:
        margin = {key(TEST): TEST, key(MAIN): MAIN}.get(scenario, 0.0)
        if margin:
            tested = {
                label + "/" + NAME: read(location(margin, label, "options")) for label in markets
            }
        else:
            cap = CAPS[LABELS.index(scenario)]
            tested = old if cap == 0.75 else read(legacy.folder(cap) / "fits.json")["fits"]
        combined = old | tested
        for label, case in markets.items():
            k = label + "/" + NAME
            r = tested[k]
            if margin:
                path = location(margin, label, "history")
                fit.validate(r, margin, read(path), core.digest(path), old[k])
            row = option_row(scenario, r, old[k], margin)
            hist = histories[(histories.market == label) & (histories.case == scenario)]
            check(
                len(hist) == 1 and hist.iloc[0].a == row["a"] and r["date"] == case["date"], label
            )
            outputs.append(row)
        panel = pd.DataFrame(
            [
                dict(
                    case=scenario,
                    **{f: r[f] for f in ["asset", "market", "date", "model", *METRICS]},
                )
                for r in combined.values()
            ]
        )
        check(len(panel) == 266 and panel.groupby("market").size().eq(7).all(), "Seven per date")
        for f in METRICS:
            panel["rank_" + f] = (
                panel.groupby("market")[f]
                .rank(method="min", ascending=f != "coverage_pct")
                .astype(int)
            )
        panel["rank_six"] = (
            panel[panel.model != "Gaussian"].groupby("market").rmse_pp.rank(method="min")
        )
        all_scores.append(panel)
        for scope, data in [("SPX", panel[panel.asset == "SPX"]), ("All", panel)]:
            for m, part in data.groupby("model"):
                summary.append(
                    dict(
                        scope=scope,
                        model=m,
                        case=scenario,
                        n=len(part),
                        **{f: part[f].mean() for f in METRICS},
                        mean_rank=part.rank_rmse_pp.mean(),
                        wins=int((part.rank_rmse_pp == 1).sum()),
                        wins_six=int((part.rank_six == 1).sum()) if m != "Gaussian" else None,
                    )
                )
    panel = pd.concat(all_scores)
    results = pd.DataFrame(summary)
    results["model_rank"] = (
        results.groupby(["case", "scope"]).rmse_pp.rank(method="min").astype(int)
    )
    for cap in CAPS:
        cols = ["scope", "model", *METRICS, "model_rank", "wins", "wins_six", "mean_rank"]

        def ordered(frame):
            return frame[cols].sort_values(cols[:2]).reset_index(drop=True)

        pd.testing.assert_frame_equal(
            ordered(results[results.case == cap_name(cap)]),
            ordered(baseline[baseline.cap == cap]),
            atol=1e-12,
            rtol=1e-12,
        )
    options = pd.DataFrame(outputs)
    cols = ["case", "market", "rank_six", *["rank_" + f for f in METRICS]]
    opts = options.merge(
        panel[(panel.asset == "SPX") & (panel.model == NAME)][cols],
        on=["case", "market"],
        validate="one_to_one",
    )
    check(len(opts) == 45 and opts.groupby("case").quotes.sum().eq(735).all(), "Option count")
    # Summaries computed with the identical per-expiry vega rule for all five designs.
    by_date = opts.pivot(index="market", columns="case", values="rmse_pp")[LABELS]
    print(by_date.round(6).to_string())
    print(results[results.model == NAME].round(6).to_string(index=False))
    print(opts.groupby("case")[["moment_bind", "rho_floor", "raw_inside"]].sum())
    print(opts.groupby("case")[["start_gap", "grid_gap_pp", "reference_gap_pp"]].max())
    artifacts = {"options.csv": opts, "model_summary.csv": results, "rankings.csv": panel}
    for name, frame in artifacts.items():
        frame.to_csv(HERE / name, index=False)
    record = dict(
        checks=nt,
        inputs=saved["inputs"]
        | saved["outputs"]
        | rec["inputs"]
        | rec["outputs"]
        | hf.digests([Path(__file__), HERE / "history_checks.json", HERE / "fit_record.json"]),
        outputs=hf.digests([HERE / n for n in artifacts]),
    )
    write(HERE / "comparison_record.json", record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test", action="store_true")
    if cli.parse_args().test:
        print(round_trip(), "coordinate checks passed")
    else:
        run_local()
