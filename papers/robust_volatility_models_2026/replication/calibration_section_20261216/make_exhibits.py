"""Rebuild the equal-strike US exhibits from eight fixed vectors. No optimiser is called."""

from __future__ import annotations

import argparse
import hashlib
import re
from concurrent.futures import ProcessPoolExecutor
from enum import Enum, auto
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import expm

from stochvolmodels.pricers.chebyshev_pricer import _operator

from ..calibration_chebyshev_fixed_kappa_20261216 import benchmarks as proto
from ..calibration_seven_chebyshev_20261216 import fit as base, verify as ref

pilot = base.pilot
HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "calibration_section_20261030"
PREMIUM = HERE.parent / "spx_physical_pricing_20261124/quote_fits.csv"
M = base.LABELS
Q = "LogSV (Chebyshev)"
H = "Heston"
REC = dict[str, Any]
TOL = 0.005


def quotes() -> pd.DataFrame:
    """Reconcile all identifiers before scoring. Retain only the specified curves."""
    a = pd.read_csv(base.HERE / "quotes.csv", float_precision="round_trip")
    b = pd.read_csv(proto.HERE / "quote_results.csv", float_precision="round_trip")
    keys = ["market", "contract"]
    attrs = keys + [
        "expiry",
        "ttm",
        "strike",
        "forward_price",
        "discount",
        "optiontype",
        "bid_iv",
        "ask_iv",
        "mid_iv",
    ]
    pd.testing.assert_frame_equal(
        a[attrs].sort_values(keys, ignore_index=True),
        b[attrs].sort_values(keys, ignore_index=True),
        check_exact=True,
    )
    q = a.merge(b[keys + ["heston_iv"]], on=keys, validate="one_to_one")
    assert len(q) == 393 and set(q.market) == set(M)
    sp = pd.read_csv(PREMIUM, float_precision="round_trip")[["contract", "premium_only_iv"]]
    q = q.merge(sp, on="contract", how="left", validate="one_to_one")
    original = sp.set_index("contract").premium_only_iv
    sx = q[q.market == "SPXW"]
    assert len(sx) == len(sp) == q.premium_only_iv.count() == 103
    np.testing.assert_array_equal(sx.premium_only_iv, original.loc[sx.contract])
    assert (sx.premium_only_iv > 0).all()
    return q


def inputs(market: str) -> tuple:
    s, _ = base.load(market)
    files = [
        base.path(market, "Quadratic"),
        proto.output(market, "heston"),
        proto.output(market, "chebyshev"),
        base.path(market, H),
    ]
    records = [pilot.read(f) for f in files]
    for r in records:
        assert r["status"] in ("completed", "validated")
        assert r["market"] == market and r["date"] == s.case.date
        assert s.hist == r["physical"] and s.hashes == r["input_hashes"]
    assert all(s.chain.forwards == 1.0) and len(s.groups) == 4
    return s, *records, files


def tables(q: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    joint, expiry, params = [], [], []
    for m in M:
        s, log, hes, alt_log, alt_hes, _ = inputs(m)
        z = q[q.market == m]
        np.testing.assert_array_equal(pd.concat(s.groups).contract, z.contract)
        np.testing.assert_allclose(s.mid, z.mid_iv, rtol=0, atol=1e-14)
        np.testing.assert_allclose(s.weights, z.weight, rtol=0, atol=1e-15)
        for name, r, alt, col in [
            (H, hes, alt_hes, "heston_iv"),
            (Q, log, alt_log, "Quadratic_iv"),
        ]:
            iv = pilot.flat(r["final"]["ivols"])
            np.testing.assert_allclose(iv, z[col], rtol=0, atol=1e-14)
            score = pilot.score(s, iv)
            np.testing.assert_allclose(
                score["rmse_pp"], r["final"]["rmse_pp"], rtol=0, atol=1e-12
            )
            for i, g in enumerate(s.groups):
                np.testing.assert_allclose(
                    z.loc[z.contract.isin(g.contract), "weight"],
                    0.25 / len(g),
                    rtol=0,
                    atol=1e-14,
                )
                expiry.append(
                    dict(
                        market=m,
                        model=name,
                        expiry=s.chain.ids[i],
                        days=365 * s.chain.ttms[i],
                        quotes=len(g),
                        iv_rmse_pp=score["per_slice_rmse_pp"][i],
                        within_bidask_percent=score["per_slice_inside_percent"][i],
                    )
                )
            joint.append(
                dict(
                    market=m,
                    model=name,
                    quotes=len(iv),
                    iv_rmse_pp=score["rmse_pp"],
                    shortest_iv_rmse_pp=score["per_slice_rmse_pp"][0],
                    within_bidask_percent=score["within_bidask_percent"],
                    optimizer_seconds=r["optimizer_s" if name == Q else "optimizer_seconds"],
                    fitted_parameters=4,
                )
            )
            native = r["parameters"]
            names = (
                ("sigma0", "theta", "beta", "volvol")
                if name == Q
                else ("v0", "theta", "rho", "volvol")
            )
            fixed = ("kappa1", "kappa2") if name == Q else ("kappa",)
            assert all(native[k] == alt["parameters"][k] == s.hist[k] for k in fixed)
            prototype, package = (alt, r) if name == Q else (r, alt)
            gaps = {
                k: 100
                * abs(package["parameters"][k] - prototype["parameters"][k])
                / abs(prototype["parameters"][k])
                for k in names
            }
            slope = (
                native["kappa1"] + native["kappa2"] * native["theta"]
                if name == Q
                else native["kappa"]
            )
            params.append(
                dict(
                    market=m,
                    model=name,
                    date=s.case.date,
                    **{k: native[k] for k in (*fixed, *names)},
                    beta_P=s.hist["beta"],
                    epsilon_P=s.hist["epsilon"],
                    correlation=native["beta"] / np.hypot(native["beta"], native["volvol"])
                    if name == Q
                    else native["rho"],
                    margin=native["kappa2"] - max(native["beta"], 0) if name == Q else None,
                    half_life_days=365 * np.log(2) / slope,
                    active=", ".join(r["active"] if name == Q else r["active_bounds"]) or "none",
                    package_rmse_pp=package["final"]["rmse_pp"],
                    prototype_rmse_pp=prototype["final"]["rmse_pp"],
                    rmse_gap_pp=abs(alt["final"]["rmse_pp"] - score["rmse_pp"]),
                    worst_parameter=max(gaps, key=gaps.get),
                    max_parameter_gap_pct=max(gaps.values()),
                    **{k + "_gap_pct": v for k, v in gaps.items()},
                )
            )
    return tuple(pd.DataFrame(x) for x in (joint, expiry, params))


def projection(p: Any, grid: REC, times: np.ndarray) -> REC:
    """Compare raw (unguarded) eigenvector projection and direct matrix exponential."""
    op, cross, var, row = _operator(p, grid["degree"], grid["width"], 0.0)
    diag = np.diag_indices(len(var))
    phi, _ = base.nodes(44)
    assert len(phi) == 352 and len(times) == 4
    gaps = np.full((len(phi), len(times)), np.nan)
    for i, z in enumerate(phi):
        a = op - z * cross
        a[diag] += 0.5 * z * (1 + z) * var
        direct = np.array([row @ expm(t * a).sum(axis=1) for t in times])
        try:
            ev, u = np.linalg.eig(a)
            coeff = (row @ u) * np.linalg.solve(u, np.ones(len(var)))
            raw = (np.exp(np.outer(times, ev)) * coeff).sum(axis=1)
            gaps[i] = abs(raw - direct)
        except np.linalg.LinAlgError:
            continue
    bad = ~np.isfinite(gaps)
    worst = np.unravel_index(np.argmax(np.where(bad, -1, gaps)), gaps.shape)
    return dict(
        projections=gaps.size,
        nonfinite_projections=bad.sum(),
        nonfinite_frequencies=bad.any(axis=1).sum(),
        transform_max_gap=gaps[worst],
        worst_frequency=phi[worst[0]].imag,
        worst_days=365 * times[worst[1]],
    )


def expansion(s: Any, p: Any, iv: np.ndarray) -> REC:
    c = s.chain
    settings = pilot.fourier_settings(c)
    failure = ""
    # The chain carries one ODE state through successive maturities. If the
    # integration stops, recover the longest complete prefix with the full
    # chain's frozen nodes. Never reset the state at an intermediate expiry.
    for count in range(len(c.ttms), 0, -1):
        prefix = c if count == len(c.ttms) else c.get_slices_as_chain(c, list(c.ids[:count]))
        try:
            px = pilot.PRICER.price_chain(
                option_chain=prefix,
                params=p,
                expansion_order=pilot.ExpansionOrder.SECOND,
                **settings,
            )
            c = prefix
            break
        except FloatingPointError as exc:
            if "coefficient integration failed" not in str(exc):
                raise
            failure = str(exc)
    else:
        return dict(
            expansion_unpriced=iv.size,
            expansion_completed_expiries=0,
            expansion_ode_error=failure,
            expansion_invalid_premiums=0,
            expansion_failed_iv=0,
            expansion_valid=0,
            expansion_above_005_pp=0,
            expansion_max_gap_pp=np.nan,
            expansion_max_phi=settings["max_phi"],
            expansion_vol_scaler=settings["vol_scaler"],
        )
    ok = []
    for k, kind, d, a in zip(c.strikes_ttms, c.optiontypes_ttms, c.discfactors, px, strict=True):
        call = kind == "C"
        lo = d * np.maximum(np.where(call, 1 - k, k - 1), 0.0)
        hi = d * np.where(call, 1.0, k)
        ok.append(np.isfinite(a) & (a > lo) & (a < hi))
    premium = pilot.flat(ok)
    # Check bounds first. Invert the full chain with the same library and mask
    # invalid premiums unconditionally, including any finite sentinel IV.
    calc = pilot.expansion(c, p, settings)
    valid = premium & np.isfinite(calc) & (calc > 0)
    np.testing.assert_allclose(pilot.invert(c, px)[valid], calc[valid], rtol=0, atol=1e-12)
    gaps = 100 * abs(calc[valid] - iv[: valid.size][valid])
    return dict(
        expansion_unpriced=iv.size - valid.size,
        expansion_completed_expiries=count,
        expansion_ode_error=failure or "none",
        expansion_invalid_premiums=(~premium).sum(),
        expansion_failed_iv=(premium & ~valid).sum(),
        expansion_valid=valid.sum(),
        expansion_above_005_pp=(gaps > 0.05).sum(),
        expansion_max_gap_pp=gaps.max() if gaps.size else np.nan,
        expansion_max_phi=settings["max_phi"],
        expansion_vol_scaler=settings["vol_scaler"],
    )


def price_iv(s: Any, px: list) -> np.ndarray:
    base.check_shape(s, px)
    return base.invert(s.chain, px)


def gap(a: np.ndarray, b: np.ndarray) -> float:
    return float(100 * np.max(abs(a - b)))


def package_iv(s: Any, p: Any, grid: Any) -> np.ndarray:
    pricer = base.ChebyshevPricer(grid=grid, spatial_tol=None)
    return price_iv(s, pricer.price_chain(s.chain, p))


def numerical(m: str) -> REC:
    s, r, h, _, _, files = inputs(m)
    p = base.params(s, "Quadratic", r["x"])
    assert all(getattr(p, k) == v for k, v in r["parameters"].items())
    coarse, final = [r[key]["grid"] for key in ("check", "final")]
    a, b = [package_iv(s, p, base.ChebyshevGrid(**grid)) for grid in (coarse, final)]
    replay = max(gap(a, pilot.flat(r["check"]["ivols"])), gap(b, pilot.flat(r["final"]["ivols"])))
    c = ref.price(s, p, "Quadratic", (900, 144))
    f = ref.price(s, p, "Quadratic", (1800, 288))
    pde = price_iv(s, [(4 * y - x) / 3 for x, y in zip(c, f, strict=True)])
    hp = base.HestonParams(**h["parameters"])
    hv = pilot.flat(h["final"]["ivols"])
    check = pilot.validate_heston(s, hp)
    h_replay = gap(price_iv(s, check["prices"]), hv)
    hi = [package_iv(s, hp, base.grid_for(hp, H, n, w)) for n, w in [(96, 1.0), (128, 1.15)]]
    ha = price_iv(s, ref.price(s, hp, H))
    extra = expansion(s, p, b)
    print(m, "grids", gap(a, b), "PDE", gap(pde, b), "Heston", gap(hv, ha), extra, flush=True)
    return dict(
        market=m,
        quotes=b.size,
        check_degree=coarse["degree"],
        check_width=coarse["width"],
        final_degree=final["degree"],
        final_width=final["width"],
        replay_gap_pp=replay,
        grid_gap_pp=gap(a, b),
        pde_gap_pp=gap(pde, b),
        heston_replay_gap_pp=h_replay,
        heston_initial_gap_pp=check["max_gap_fit_pp"],
        heston_analytic_gap_pp=gap(hv, ha),
        heston_collocation_gap_pp=max(gap(v, hv) for v in hi),
        heston_grid_gap_pp=gap(*hi),
        **extra,
        **projection(p, final, s.chain.ttms),
        input_sha256=hashlib.sha256(b"".join(x.read_bytes() for x in files)).hexdigest(),
    )


def plot(q: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained")
    for ax, (t, g) in zip(axes.flat, q[q.market == "SPXW"].groupby("ttm"), strict=True):
        g = g.sort_values("strike")
        x = 100 * np.log(g.strike / g.forward_price)
        ax.fill_between(
            x, 100 * g.bid_iv, 100 * g.ask_iv, color="#b9c3cb", alpha=0.55, label="Bid–ask"
        )
        ax.plot(x, 100 * g.mid_iv, "o", color="#253340", ms=2.7, label="Market midpoint")
        ax.plot(x, 100 * g.heston_iv, color="#7b3fa0", ls="--", lw=1.7, label="Heston")
        ax.plot(x, 100 * g.Quadratic_iv, color="#266ba2", lw=1.8, label=Q)
        ax.plot(
            x,
            100 * g.premium_only_iv,
            color="#ad5924",
            lw=1.8,
            label="LogSV, historical loadings, one premium",
        )
        day = pd.Timestamp(g.expiry.iloc[0]).strftime("%d %b")
        ax.set_title(f"{day} ({365 * t:.0f} days)", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Log-moneyness (%)")
    fig.supylabel("Black implied volatility (%)")
    fig.savefig(HERE / "spxw_smiles.png", dpi=180)
    plt.close(fig)


def stale(
    joint: pd.DataFrame, expiry: pd.DataFrame, params: pd.DataFrame, checks: pd.DataFrame
) -> str:
    """Map old sentences and macro definitions to numerical evidence, without editing TeX."""
    src = (OLD / "calibration_section.tex").read_text(encoding="utf8").splitlines()
    assert "sec:oca-calibration" in "\n".join(src) and "eq:oca-calibration-objective" in src[54]
    jm = joint.set_index(["market", "model"])
    em = expiry.pivot(index=["market", "expiry", "days"], columns="model", values="iv_rmse_pp")
    delta = em[H] - em[Q]
    best = delta.idxmax()
    pp = params.set_index(["market", "model"])
    t = pp.loc[("TLT+", Q), :]
    h = pp.loc[("TLT+", H), :]
    ratio = jm.optimizer_seconds.unstack()
    ratio = ratio[Q] / ratio[H]
    lives = params.groupby("model").half_life_days
    sp = expiry[expiry.market == "SPXW"]

    def pair(model: str) -> str:
        return ", ".join(f"{x:.4f}" for x in sp[sp.model == model].iv_rmse_pp)

    macro = dict(
        fitRatioMax=ratio.max(),
        fitRatioMin=ratio.min(),
        halfLifeLogSVMin=lives.min()[Q],
        halfLifeLogSVMax=lives.max()[Q],
        halfLifeHestonMin=lives.min()[H],
        halfLifeHestonMax=lives.max()[H],
        surfaceCount=len(joint) // 2,
        improvedSlices=(delta > 0).sum(),
        totalSlices=len(delta),
        positiveBeta=t.beta,
        positiveKappaTwo=t.kappa2,
        positiveMargin=t.margin,
        positiveHestonRho=h.rho,
    )
    cmp = "comparison_table.csv"
    exp = "maturity_comparison.csv"
    par = "fitted_parameters.csv"
    num = "numerical_checks.csv"
    lines = [
        "# Section 7.5 claim inventory · 16 December 2026",
        "",
        "Line numbers refer to [the October section](../calibration_section_20261030/calibration_section.tex). "
        "Each entry preserves the original wording with whitespace joined. Numbers are IV points unless "
        "marked otherwise. The two anchors and the equal-strike objective are unchanged.",
        "",
    ]
    tick = chr(96)

    def item(
        lo: int, hi: int, old: str, new: str, evidence: str, begin: str = "", end: str = ""
    ) -> None:
        sentence = " ".join(src[lo - 1 : hi])
        if begin:
            sentence = sentence[sentence.index(begin) :]
        if end:
            sentence = sentence[: sentence.index(end) + len(end)]
        lines.extend(
            [
                f"### Lines {lo}–{hi}",
                "",
                tick + sentence + tick,
                "",
                f"- Former value or claim — {old}",
                f"- Current evidence — {new}",
                f"- Source — {evidence}",
                "",
            ]
        )

    item(
        58,
        59,
        "5 and 6 fitted",
        "4 each, historical speeds fixed",
        cmp + " / fitted_parameters",
        "Heston has",
        "maturities.",
    )
    item(
        60,
        63,
        "Fitted margin ≥ 0.05",
        f"Fixed κ₂, derived margin κ₂ − max(β, 0). Minimum observed {params.margin.min():.5f}.",
        par + " / kappa2, beta, margin",
        "For LogSV",
        "numerical buffer.",
    )
    item(
        66,
        69,
        "Finite-difference PDE objective",
        "Chebyshev collocation objective, PDE benchmark",
        num + " / grid_gap_pp, pde_gap_pp",
        "LogSV is calibrated",
    )
    item(
        86,
        87,
        "Uniform mesh and time stepping",
        "Chebyshev state grid and matrix exponential",
        num + " / final_degree, final_width, transform_max_gap",
        end="time stepping.",
    )
    item(
        87,
        89,
        "Two coarse starts, 1,601 × 1,024",
        "Two starts, SPXW start A retried, "
        "degree 80 refinement, adaptive prices at degree 128 and width 5.175",
        "calibration_seven_chebyshev_20261216/*_quadratic.json / runs, final.grid",
        "Two coarse-grid",
        "time steps.",
    )
    for i, r in enumerate(joint.itertuples()):
        label = "LogSV" if r.model == Q else H
        suffix = r.market.replace("+", "positive")
        macro["rmse" + label + suffix] = r.iv_rmse_pp
        macro["inside" + label + suffix] = r.within_bidask_percent
        item(
            98 + i * 2,
            98 + i * 2,
            "All figures in quoted row",
            f"{r.market}, {r.model}, {r.iv_rmse_pp:.5f}, {r.shortest_iv_rmse_pp:.5f}, "
            f"{r.within_bidask_percent:.3f}%, {r.optimizer_seconds:.5f} s",
            cmp + " / iv_rmse_pp, shortest_iv_rmse_pp, within_bidask_percent, optimizer_seconds",
        )
    item(
        115,
        116,
        "One extra parameter",
        "Lower on 4/4, same number of parameters",
        cmp + " / iv_rmse_pp, fitted_parameters",
        "LogSV lowers",
        "parameter.",
    )
    item(
        119,
        122,
        "PDE start and refinement times",
        "Two transform starts versus package runs including retries and refinement. "
        "Stored wall times, different protocols.",
        cmp + " / optimizer_seconds, from *_heston.json / optimizer_seconds "
        "and *_quadratic.json / optimizer_s",
        "Heston times",
        "and validation.",
    )
    for i, r in enumerate(joint.itertuples()):
        g = expiry[(expiry.market == r.market) & (expiry.model == r.model)]
        values = ", ".join(f"{x:.5f}" for x in g.iv_rmse_pp)
        coverage = ", ".join(f"{x:.2f}%" for x in g.within_bidask_percent)
        item(
            132 + 2 * i,
            132 + 2 * i,
            "Four RMSEs and four coverage percentages",
            f"{r.market}, {r.model} — {values} / {coverage}",
            exp + " / iv_rmse_pp, within_bidask_percent",
        )
    wins = f"{(delta > 0).sum()} of {len(delta)}, largest {best[0]} {best[2]:.2f} days ({delta.max():.5f})"
    item(
        149,
        150,
        "15 of 16, largest at SPXW 12 days",
        wins,
        exp + " / iv_rmse_pp, days",
        "LogSV improves",
        "SPXW slice.",
    )
    item(
        157,
        157,
        "October plot",
        "calibration_section_20261216/spxw_smiles.png",
        "spxw_smiles.png",
    )
    item(
        158,
        158,
        "Blue curve on fine PDE grid",
        "Chebyshev LogSV. One-premium series unchanged.",
        "calibration_seven_chebyshev_20261216/quotes.csv / Quadratic_iv, "
        "calibration_chebyshev_fixed_kappa_20261216/quote_results.csv / heston_iv, "
        "spx_physical_pricing_20261124/quote_fits.csv / premium_only_iv",
        "The dashed curve",
        "all four maturities.",
    )
    item(
        163,
        164,
        "0.66, 0.46 against 1.13, 0.62",
        f"SPXW LogSV {pair(Q)} against Heston {pair(H)}",
        exp + " / iv_rmse_pp",
        "On SPXW",
        "differ by less.",
    )
    losses = ", ".join(f"{x[0]} {x[2]:.1f} days" for x in delta[delta <= 0].index)
    item(
        164,
        165,
        "Broad gains, 15 of 16",
        wins + ". Heston lower at " + losses,
        exp + " / iv_rmse_pp, days",
        "On GLD",
    )
    item(
        166,
        169,
        "7.4–10.0 and 8.4–10.4 days, speeds at ceilings",
        f"LogSV {lives.min()[Q]:.2f}–{lives.max()[Q]:.2f}, Heston "
        f"{lives.min()[H]:.2f}–{lives.max()[H]:.2f} days. Speeds fixed. TLT and TLT+ LogSV "
        "and TLT+ Heston at target floor.",
        par + " / half_life_days, active",
        end="Heston fits.",
    )
    item(
        169,
        170,
        "Short slice shaped by calibrated mean reversion",
        "Fixed speeds. LogSV slope also depends on fitted theta.",
        par + " / kappa, kappa1, kappa2, theta",
        "Both models",
        "12-day slice.",
    )
    item(
        170,
        171,
        "Snapshot drift parameters",
        "Historical speeds, fitted target",
        par + " / kappa, kappa1, kappa2, theta",
        "The drift",
    )
    item(
        175,
        177,
        "PDE domain 6–8, Fourier 96/2400",
        "No corresponding check. "
        "Two collocation grids, PDE meshes (900,144) and (1800,288), 352 frequencies × 4 maturities.",
        num + " / check_degree, final_degree, pde_gap_pp, projections",
    )
    item(
        178,
        179,
        "0.00074 pp and 0.150% of spread",
        f"Grid max {checks.grid_gap_pp.max():.4g} pp, PDE max {checks.pde_gap_pp.max():.4g} pp. "
        "No corresponding check in premium spreads.",
        num + " / grid_gap_pp, pde_gap_pp",
        end="premium spread.",
    )
    item(
        179,
        181,
        "Monte Carlo 3.50 and 6/393",
        "No corresponding check at these vectors.",
        num + " / deterministic checks only",
        "Independent conditional",
        "standard errors.",
    )
    item(
        181,
        182,
        "Four scrambles",
        "No corresponding check.",
        num + " / no Monte Carlo run",
        "Four scrambles",
    )
    item(
        186,
        187,
        "806–2,367 times",
        f"{ratio.min():.2f}–{ratio.max():.2f} times for Chebyshev versus transform",
        cmp + " / optimizer_seconds",
        end=r"\ref{tab:oca-fits}).",
    )
    item(
        189,
        191,
        "Expansion speed and smile-scale errors",
        "No corresponding check of speed. "
        f"{checks.expansion_above_005_pp.sum()} of {checks.expansion_valid.sum()} valid gaps above 0.05 pp, "
        f"max {checks.expansion_max_gap_pp.max():.4f} pp, "
        f"{checks.expansion_invalid_premiums.sum()} invalid premiums, {checks.expansion_failed_iv.sum()} failed IVs, "
        f"{checks.expansion_unpriced.sum()} unavailable after ODE failure.",
        num + " / expansion_*",
        end="smile residuals.",
    )
    item(
        191,
        192,
        "PDE objective and displayed prices",
        "Collocation, independent PDE check",
        num + " / replay_gap_pp, pde_gap_pp",
        "We therefore",
    )
    item(
        193,
        194,
        "1.433, 31.018, 29.585, 0.196",
        f"{t.beta:.6f}, {t.kappa2:.6f}, {t.margin:.6f}, {h.rho:.6f}",
        par + " / beta, kappa2, margin, rho",
    )
    item(
        195,
        196,
        "Imposed margin slack",
        "Positive dependence and strict inequality still hold. "
        "Margin derived from fixed κ₂, both level floors active.",
        par + " / margin, active",
        end=r"$C=\beta$.",
    )
    lines.extend(
        [
            "## Macro values",
            "",
            "Definitions in [the old macro file](../calibration_section_20261030/calibration_macros.tex). "
            "Counts retained for reconciliation.",
            "",
            "| Line | Original definition | Current value | Evidence |",
            "|---:|---|---:|---|",
        ]
    )
    found = set()
    for no, line in enumerate(
        (OLD / "calibration_macros.tex").read_text(encoding="utf8").splitlines(), 1
    ):
        match = re.search(r"\\newcommand\{\\(\w+)\}", line)
        if not match:
            continue
        k = match.group(1)
        found.add(k)
        source = (
            par + " / half_life_days or beta, kappa2, margin, rho"
            if k.startswith(("positive", "halfLife"))
            else (
                exp + " / iv_rmse_pp"
                if k.endswith("Slices")
                else cmp + " / iv_rmse_pp, within_bidask_percent, optimizer_seconds"
            )
        )
        lines.append(f"| {no} | {tick}{line}{tick} | {macro[k]:.8g} | {source} |")
    assert found == set(macro)
    return "\n".join(lines) + "\n"


class Locals(Enum):
    RUN = auto()
    CHECK = auto()


def run_local(local: Locals = Locals.CHECK, workers: int = 2) -> None:
    """Both modes rebuild all numerical comparisons. Check mode makes no writes."""
    write = local == Locals.RUN
    q = quotes()
    joint, expiry, params = tables(q)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = pd.DataFrame(pool.map(numerical, M))
    if write:
        plot(q)
    checks["png_sha256"] = pilot.digest(HERE / "spxw_smiles.png")
    for key, frame, size in [
        ("comparison_table", joint, 8),
        ("maturity_comparison", expiry, 32),
        ("fitted_parameters", params, 8),
        ("numerical_checks", checks, 4),
    ]:
        path = HERE / (key + ".csv")
        assert len(frame) == size
        if size in (8, 32) and key != "fitted_parameters":
            assert list(frame) == list(pd.read_csv(OLD / path.name))
        if write:
            frame.to_csv(path, index=False)
        pd.testing.assert_frame_equal(
            pd.read_csv(path, float_precision="round_trip"),
            frame,
            check_dtype=False,
            atol=1e-11,
            rtol=1e-10,
        )
    audit = stale(joint, expiry, params, checks)
    path = HERE / "stale_claims.md"
    if write:
        path.write_text(audit, encoding="utf8")
    assert path.read_text(encoding="utf8") == audit
    assert (
        checks.expansion_unpriced
        + checks.expansion_valid
        + checks.expansion_failed_iv
        + checks.expansion_invalid_premiums
        == checks.quotes
    ).all()
    assert checks.quotes.sum() == 393 and checks.projections.sum() == 5632
    assert checks.nonfinite_projections.sum() == 0
    print("C3", params.groupby("model")[["rmse_gap_pp", "max_parameter_gap_pct"]].max())
    assert (params.rmse_gap_pp <= 1e-4).all() and (params.max_parameter_gap_pct <= 0.1).all()
    print("C4", checks.pde_gap_pp.max())
    assert (checks.pde_gap_pp < TOL).all()
    scores = joint.pivot(index="market", columns="model", values="iv_rmse_pp")
    print("C5", (scores[Q] < scores[H]).sum())
    assert (scores[Q] < scores[H]).all() and (joint.fitted_parameters == 4).all()
    gaps = checks[[k for k in checks if k.endswith("_gap_pp") and not k.startswith("expansion")]]
    assert (gaps < TOL).all().all() and (
        checks[["replay_gap_pp", "heston_replay_gap_pp"]] <= 1e-8
    ).all().all()
    print("K5", gaps.max(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", dest="stage", action="store_const", const=Locals.RUN)
    mode.add_argument("--check", dest="stage", action="store_const", const=Locals.CHECK)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    run_local(local=args.stage, workers=args.workers)
