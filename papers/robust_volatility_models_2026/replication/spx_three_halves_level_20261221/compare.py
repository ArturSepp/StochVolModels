"""Recompute the scores, substitute only the nine affected 3/2 fits, and check the rankings."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from ..warmup_21_20261221 import compare as previous
from .fit import (
    HERE,
    BASE,
    REPO,
    NAME,
    cal,
    h,
    check,
    core,
    folder,
    hf,
    input_set,
    output,
    read,
    write,
    cases,
)
from .profile import CAPS


def csv(name):
    return pd.read_csv(HERE / name, float_precision="round_trip")


def validate_history():
    history = csv("history_comparison.csv")
    native = csv("direct_c.csv")
    legacy = csv("initialisation.csv")
    profile = csv("profile.csv")
    check(len(history) == len(legacy) == 27 and len(native) == 9, "History roster")
    check(history.groupby("market").size().eq(3).all(), "Markets")
    np.testing.assert_allclose(history.cap, history.level, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        history.log_gain,
        history["return"] + history.rv_given_return + history.vix_given_both,
        atol=1e-9,
    )
    check(history.replay_max_error.max() < 2e-9, "Projection mismatch")
    check(
        np.allclose(history.c_Q, 1e-6) and history.fixed_initial_score_change.abs().max() < 1e-7,
        "Prior or map",
    )
    check(
        (native[["c", "second_c", "q_excess"]] == 0).all().all()
        and (native[["dc", "dcq"]] < 0).all().all(),
        "Endpoint",
    )
    check(
        (legacy[["common_prior_full_fit_c", "common_prior_full_fit_c_2"]] == 0).all().all(),
        "Startup diagnostic",
    )
    check((native.gain_over_5 > 0).all() and (native.gain_over_5 < 0.1).all(), "Tail limit")
    for market, g in profile.groupby("market"):
        check(g.level.is_monotonic_increasing and g.gain.diff().dropna().min() > 0, market)
    high = history[history.cap > 0.75]
    check(
        (high.vix_given_both > high.log_gain).all()
        and (high[["return", "rv_given_return", "other_gain"]] < 0).all().all(),
        "Channel decomposition",
    )
    for cap in CAPS[1:]:
        for label, c in cases().items():
            r = read(output(cap, c))
            row = history[(history.market == label) & (history.cap == cap)].iloc[0]
            np.testing.assert_allclose(
                [row.a, row.c, row.nu, row.rho, row.score],
                [
                    r["speed"],
                    r["parameters"]["c"],
                    r["parameters"]["nu"],
                    r["parameters"]["rho"],
                    r["mean_score"],
                ],
                rtol=0,
                atol=1e-13,
            )
    return history, native, legacy


def verification():
    signed = {}
    for path in [
        HERE / "profile_record.json",
        HERE / "prior_record.json",
        *(folder(c) / "record.json" for c in CAPS[1:]),
    ]:
        r = read(path)
        for key, digest in (r["inputs"] | r["outputs"]).items():
            check(core.digest(REPO / key) == digest, key)
            signed[key] = digest
        signed.update(hf.digests([path]))
    return signed


def option_row(cap, label, r, old, history, sha, baseline):
    key = label + "/" + NAME
    cal.confirm(r, "fits", key, baseline, history, sha)
    surface = core.surface(h.design.HERE, label)
    scores = previous.metrics(surface, r)
    check(r["method"] == "Analytical" and r["status"] == "validated" and r["shape"], key)
    check(
        r["bounds"] == old["bounds"] and r["quotes"] == old["quotes"] and r["date"] == old["date"],
        key,
    )
    iv = np.asarray(r["iv"])
    ref = 100 * abs(iv - np.asarray(r["reference_iv"])).max()
    fine = 100 * abs(iv - np.asarray(r["iv_finer"])).max()
    np.testing.assert_allclose(
        [r["reference_gap_pp"], r["grid_gap_pp"]], [ref, fine], atol=1e-11, rtol=0
    )
    check(max(ref, fine) < h.design.TOL, key)
    runs = r["attempts"][-1]["runs"]
    check(len(runs) == 2 and all(v["success"] for v in runs), key)
    p = r["parameters"]
    bound = r["bounds"][1][1]
    check(bound == 5 and p["c"] > 0, key)
    return dict(
        market=label,
        date=r["date"],
        cap=cap,
        quotes=len(iv),
        a=p["a"],
        c=p["c"],
        nu=p["volvol"],
        rho=p["rho"],
        sigma0=np.sqrt(p["v0"]),
        option_L=np.sqrt(p["a"] / p["c"]),
        q_rms=r["stationary_rms_vol"],
        active_limits=", ".join(r["active_limits"]),
        level_cap="target_vol.upper" in r["active_limits"],
        rho_floor="rho.lower" in r["active_limits"],
        **dict(zip(previous.METRICS, scores, strict=True)),
        **{"delta_" + f: r[f] - old[f] for f in previous.METRICS},
        max_iv_change_pp=100 * abs(iv - np.asarray(old["iv"])).max(),
        raw_inside=r["inside"],
        reference_gap_pp=ref,
        grid_gap_pp=fine,
        seconds=r["wall_s"],
        start_gap=abs(runs[0]["loss"] - runs[1]["loss"]),
    )


def run_local():
    hashes = verification()
    history, native, legacy = validate_history()
    jobs, _ = input_set()
    old = read(BASE / "fits.json")["fits"]
    opts = []
    summaries = []
    ranks = []
    for cap in CAPS:
        tested = old if cap == 0.75 else read(folder(cap) / "fits.json")["fits"]
        if cap != 0.75:
            check(set(tested) == set(jobs), "Replacement subset")
        merged = old | tested
        for label, c in cases().items():
            key = label + "/" + NAME
            b, history0, sha = jobs[key]
            if cap != 0.75:
                p = output(cap, c)
                history0, sha = read(p), core.digest(p)
            opts.append(option_row(cap, label, tested[key], old[key], history0, sha, b))
        rows = pd.DataFrame(
            [
                {k: r[k] for k in ("asset", "date", "market", "model", *previous.METRICS)}
                for r in merged.values()
            ]
        )
        for f in previous.METRICS:
            rows["rank_" + f] = (
                rows.groupby("market")[f]
                .rank(method="min", ascending=f != "coverage_pct")
                .astype(int)
            )
        rows["rank_six"] = (
            rows[rows.model != "Gaussian"].groupby("market").rmse_pp.rank(method="min")
        )
        rows["cap"] = cap
        ranks.append(rows)
        for scope, g in [("SPX", rows[rows.asset == "SPX"]), ("All", rows)]:
            for model, subset in g.groupby("model"):
                summaries.append(
                    dict(
                        scope=scope,
                        model=model,
                        cap=cap,
                        n=len(subset),
                        **{f: subset[f].mean() for f in previous.METRICS},
                        mean_rank=subset.rank_rmse_pp.mean(),
                        wins=int((subset.rank_rmse_pp == 1).sum()),
                        wins_six=int((subset.rank_six == 1).sum()) if model != "Gaussian" else None,
                    )
                )
    opt = pd.DataFrame(opts)
    rankings = pd.concat(ranks)
    for f in ["rank_rmse_pp", "rank_relative_pct", "rank_coverage_pct", "rank_six"]:
        opt = opt.merge(
            rankings[rankings.model == NAME][["market", "cap", f]],
            on=["market", "cap"],
            validate="one_to_one",
        )
    check(len(opt) == 27 and len(rankings) == 798, "Ranks")
    summary = pd.DataFrame(summaries)
    summary["model_rank"] = summary.groupby(["scope", "cap"]).rmse_pp.rank(method="min").astype(int)
    totals = opt[opt.cap == 0.75].groupby("market").quotes.sum()
    for df in [history, native, legacy]:
        check(set(df.market) == set(totals.index), "Alignment")
    print("Contracts", int(totals.sum()))
    print(summary[summary.model == NAME].round(7).to_string(index=False))
    print(opt.groupby("cap")[["level_cap", "rho_floor", "raw_inside"]].sum())
    print(opt.pivot(index="market", columns="cap", values="rmse_pp").round(6))
    print(opt.pivot(index="market", columns="cap", values="rank_rmse_pp"))
    out = {"options.csv": opt, "rankings.csv": rankings, "model_summary.csv": summary}
    for name, frame in out.items():
        frame.to_csv(HERE / name, index=False)
    write(
        HERE / "comparison_record.json",
        dict(
            inputs=hashes | hf.digests([Path(__file__), Path(previous.__file__)]),
            outputs=hf.digests([HERE / name for name in out]),
        ),
    )


if __name__ == "__main__":
    run_local()
