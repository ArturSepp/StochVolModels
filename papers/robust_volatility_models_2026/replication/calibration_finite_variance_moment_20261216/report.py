"""Check stationary moments and prices, then compare the constrained fits to the baseline."""

from enum import Enum, auto

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import gammaln

from ..calibration_seven_chebyshev_20261216.exhibits import TITLE, comparable, table
from .fit import ACTIVE, MAIN, SENS, HERE, TOL, base, output


def law_moments(p, name):
    """Independent stationary-law check for E[V] and E[V²]."""
    if name in ("GARCH", "Linear", "ThreeHalves"):
        if name == "GARCH":
            ratio = 2*p.kappa/p.volvol**2
            shape, scale, power = 1+ratio, p.theta*ratio, 1
        elif name == "Linear":
            ratio = 2*p.kappa1/(p.beta**2+p.volvol**2)
            shape, scale, power = 1+ratio, p.theta*ratio, 2
        else:
            shape, scale, power = 2+2*p.c/p.volvol**2, 2*p.a/p.volvol**2, 1
        if shape <= 2*power:
            return None
        return [np.exp(j*np.log(scale)+gammaln(shape-j)-gammaln(shape))
                for j in (power, 2*power)]
    if name == "Quadratic":
        v = p.beta**2+p.volvol**2

        def integral(j):
            def weight(u):
                x = np.exp(u)
                drift = -p.kappa1*p.theta/x+(p.kappa2*p.theta-p.kappa1)*u-p.kappa2*x
                return np.exp((j-1)*u+2*drift/v)

            return quad(weight, -40., 40., epsabs=1e-12, epsrel=1e-11, limit=300)[0]

        norm = integral(0)
        return [integral(j)/norm for j in (2, 4)]
    if name == "Heston":
        scale = p.volvol**2/(2*p.kappa)
        shape = p.theta/scale
        return [np.exp(j*np.log(scale)+gammaln(shape+j)-gammaln(shape)) for j in (1, 2)]
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    level = p.m if name == "ExpOU" else p.theta
    state = level+nodes*p.volvol/np.sqrt(p.kappa)
    vol = np.exp(state) if name == "ExpOU" else state
    return [np.dot(weights, vol**j)/np.sqrt(np.pi) for j in (2, 4)]


def checked(s, name, margin):
    label = s.case.label
    r = base.pilot.read(output(label, name, margin))
    assert r["status"] == "validated", (label, name, margin, r["status"])
    assert r["input_hashes"] == s.hashes and r["physical"] == s.hist
    assert r["baseline_sha256"] == base.pilot.digest(base.path(label, name))
    p = base.params(s, name, r["x"])
    independent = law_moments(p, name)
    assert independent is not None
    np.testing.assert_allclose(independent, [r["mean_variance"], r["second_moment"]],
                               atol=1e-14, rtol=1e-8)
    assert r["runs"][-1]["success"] and r["margin"] == margin
    if name in ACTIVE:
        assert r["usage"] <= 1-margin+1e-12
        if margin == MAIN:
            assert sum(v["success"] for v in r["runs"][:-1]) >= 2
    px = [np.asarray(a) for a in r["final"]["prices"]]
    base.check_shape(s, px)
    iv = base.invert(s.chain, px)
    np.testing.assert_allclose(iv, base.pilot.flat(r["final"]["ivols"]), atol=1e-11, rtol=0)
    np.testing.assert_allclose(base.pilot.score(s, iv)["rmse_pp"], r["final"]["rmse_pp"])
    assert max(r[k] for k in ("max_grid_pp", "max_optimizer_pp", "max_independent_pp")) < TOL
    return r


def collect():
    scores, parms, diagnostic, expiries, stages, quotes = [], [], [], [], [], []
    for label in base.LABELS:
        s, _ = base.load(label)
        q = pd.concat(s.groups, ignore_index=True)[[
            "contract", "expiry", "ttm", "strike", "forward_price", "discount",
            "optiontype", "bid_iv", "ask_iv",
        ]].copy()
        q.insert(0, "market", label)
        q["mid_iv"], q["weight"] = s.mid, s.weights
        for name in base.MODELS:
            meta = dict(market=label, date=s.case.date, model=TITLE[name])
            old = base.pilot.read(base.path(label, name))
            before = old["final"]
            old_moments = law_moments(base.params(s, name, old["x"]), name)
            assert (old_moments is None) == (name in ACTIVE)
            r = checked(s, name, MAIN)
            after = r["final"]
            new_iv = base.pilot.flat(after["ivols"])
            q[name+"_old_iv"] = base.pilot.flat(before["ivols"])
            q[name+"_iv"] = new_iv
            q[name+"_price_per_forward"] = base.pilot.flat(after["prices"])
            q[name+"_reference_iv"] = base.pilot.flat(r["reference"]["ivols"])
            records = [r]
            if name in ACTIVE:
                records.append(checked(s, name, SENS))
                q[name+"_one_pct_iv"] = base.pilot.flat(records[-1]["final"]["ivols"])
            scores.append(dict(
                **meta, quote_count=len(new_iv), baseline_finite=old_moments is not None,
                baseline_pp=before["rmse_pp"], rmse_pp=after["rmse_pp"],
                delta_pp=after["rmse_pp"]-before["rmse_pp"],
                one_pct_pp=records[-1]["final"]["rmse_pp"],
                baseline_inside=before["inside_count"], inside=after["inside_count"],
                previous_s=old["optimizer_s"], optimizer_s=r["optimizer_s"], cpu_s=r["cpu_s"],
                calls=r["calls"], mode="two starts" if name in ACTIVE else "restart",
                check_s=r["check_s"], reference_s=r["ref_s"], active=", ".join(r["active"]),
            ))
            for i, g in enumerate(s.groups):
                expiries.append(dict(**meta, expiry=g.expiry.iloc[0], days=365*s.chain.ttms[i],
                                     quotes=len(g), baseline_pp=before["per_slice_rmse_pp"][i],
                                     rmse_pp=after["per_slice_rmse_pp"][i],
                                     within_pct=after["per_slice_inside_percent"][i]))
            for block in records:
                margin = block["margin"]
                raw = {k: v for k, v in block["parameters"].items() if k != "H"}
                prev = {"old_"+k: v for k, v in old["parameters"].items() if k != "H"}
                parms.append(dict(**meta, margin=margin, **raw, **comparable(name, block["x"]),
                                  **prev, active=", ".join(block["active"])))
                diagnostic.append(dict(
                    **meta, margin=margin, baseline_usage=block["baseline_usage"],
                    usage=block["usage"], stationary_mean=block["mean_variance"],
                    second_moment=block["second_moment"], moment_ratio=block["moment_ratio"],
                    solver_pp=block["runs"][-1]["rmse_pp"], rmse_pp=block["final"]["rmse_pp"],
                    reference=block["reference_method"], ref_pp=block["reference"]["rmse_pp"],
                    max_grid_pp=block["max_grid_pp"], max_optimizer_pp=block["max_optimizer_pp"],
                    max_ref_pp=block["max_independent_pp"], optimizer_s=block["optimizer_s"],
                ))
                for run in block["runs"]:
                    stages.append(dict(**meta, margin=margin, **run))
        quotes.append(q)
    quotes = pd.concat(quotes, ignore_index=True)
    assert len(quotes) == 393 and len(scores) == 28 and len(expiries) == 112
    for file, data in (("comparison", scores), ("parameters", parms), ("checks", diagnostic),
                       ("maturities", expiries), ("stages", stages), ("quotes", quotes)):
        pd.DataFrame(data).to_csv(HERE/(file+".csv"), index=False)
    return tuple(pd.DataFrame(a) for a in (scores, parms, diagnostic, expiries))


def draw(scores, matrix, means):
    """Pair the all-model comparison with a before-and-after view of the affected fits."""
    fig = plt.figure(figsize=(13.6, 6.0), facecolor="white")
    ax = fig.add_axes([.16, .15, .385, .63])
    change = fig.add_axes([.68, .15, .285, .63])
    fig.text(.032, .936, "Requiring a finite second moment of variance", fontsize=19,
             fontweight="bold", color="#18334c")
    fig.text(.032, .878, "393 contracts    /    16 expiries    /    "
             "Black implied volatility RMSE in percentage points", fontsize=11, color="#466177")
    fig.text(.032, .821, "Constrained fits", fontsize=12, fontweight="bold", color="#18334c")
    ax.set(xlim=(-.5, 4.5), ylim=(6.5, -.5))
    ax.set_yticks(range(7), matrix.index, fontsize=10.5)
    ax.set_xticks(range(5), list(matrix.columns)+["Mean"], fontsize=10.5, fontweight="bold")
    ax.xaxis.tick_top()
    full = matrix.assign(Mean=means)
    for i, row in enumerate(full.values):
        for j, val in enumerate(row):
            win = val == full.min().iloc[j]
            bg = "#007568" if win else ("#eff4f8" if i%2 == 0 else "#f8fafc")
            ax.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1, facecolor=bg, edgecolor="white"))
            ax.text(j, i, f"{val:.3f}", color="white" if win else "#1d354a", ha="center",
                    va="center", fontsize=10.5, weight="bold" if (win or j == 4) else "normal")
    subset = pd.concat([scores[scores.model == TITLE[n]].set_index("market").loc[
        list(base.LABELS)].reset_index() for n in ACTIVE], ignore_index=True)
    y = np.arange(len(subset)) + np.repeat([0., .6], 4)
    change.set(xlim=(0, 3.03), ylim=(8.3, -.7))
    change.set_yticks(y, [("GARCH" if row.model == TITLE["GARCH"] else "Linear")
                          + "   " + row.market for row in subset.itertuples()], fontsize=9.8)
    change.hlines(y, subset.baseline_pp, subset.rmse_pp, color="#9babb6", lw=2)
    change.scatter(subset.baseline_pp, y, s=39, color="#486b89", label="Previous", zorder=3)
    change.scatter(subset.rmse_pp, y, s=47, color="#bc502e", label="Constrained", zorder=3)
    change.legend(ncols=2, loc="lower center", bbox_to_anchor=(.5, 1.), frameon=False,
                  fontsize=10)
    change.grid(axis="x", alpha=.16)
    for a in (ax, change):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
    fig.text(.032, .046, "Teal marks each column minimum. Each surface gives equal "
             "weight to its four expiries. The main constraint uses a 0.01% margin.",
             fontsize=10, color="#40576d")
    fig.savefig(HERE/"comparison.png", dpi=160)
    plt.close(fig)


def report(scores, parms, diagnostic, expiries):
    assert len(parms) == 36
    models = scores.pivot(index="model", columns="market", values="rmse_pp")[list(base.LABELS)]
    means = models.mean(axis=1).sort_values()
    matrix = models.loc[means.index]
    draw(scores, matrix, means)
    leaders = expiries.loc[expiries.groupby(["market", "expiry"]).rmse_pp.idxmin()]
    wins = leaders.model.value_counts()
    subset = scores[~scores.baseline_finite]
    checks = diagnostic[diagnostic.margin == MAIN]
    rows = []
    for model, row in matrix.iterrows():
        g = scores[scores.model == model]
        rows.append([model, *[f"{x:.4f}" for x in row], f"{means[model]:.4f}",
                     f"{g.baseline_pp.mean():.4f}", f"{g.inside.sum()}/393", wins.get(model, 0)])
    lines = [
        "# Finite stationary variance moments and option calibration", "",
        "Quadratic LogSV has the lowest average pricing error and wins both SPXW and "
        "the positive-skew TLT+ snapshot. Signed Gaussian volatility leads on GLD and "
        "exponential OU leads on TLT. Both advantages over quadratic LogSV are under "
        "0.006 implied volatility percentage points. GARCH diffusion previously led on "
        "three surfaces. All four GARCH and all four linear LogSV fits required new "
        "constraints.", "",
        "![Comparison of all models and changes in the affected fits](comparison.png)", "",
        "## Pricing results", "",
        "Black implied volatility root mean square error (RMSE) in percentage points. Each "
        "of the four expiries per market has equal weight, split equally between quotes. "
        "The two mean columns are arithmetic averages over the four surfaces. Wins refer "
        "to the 16 separate expiries. Coverage counts quotes with model IV between bid "
        "and ask inclusive. These are in-sample comparisons on 393 contracts.", "",
    ]
    lines += table(rows, ["Model", *matrix.columns, "Mean", "Old mean", "Coverage", "Wins"])
    lines += ["## Constraint and economic size", "",
              "Let $V$ be instantaneous variance under the pricing measure. The condition "
              "is $E[V^2]<\\infty$ under its invariant law. When the state is volatility "
              "this requires a finite fourth moment of the volatility loading. "
              "For the two models with binding constraints, the inverse-gamma shape "
              "must strictly exceed the required order.", "",
              "- GARCH diffusion has variance state $V$, shape $1+2\\kappa/\\nu^2$ "
              "and requires $\\nu^2<2\\kappa$.",
              "- Linear LogSV has volatility state $\\sigma$, shape "
              "$1+2\\kappa/(\\beta^2+\\varepsilon^2)$ and requires "
              "$3(\\beta^2+\\varepsilon^2)<2\\kappa$.",
              "- Heston, signed Gaussian and exponential OU have all positive variance "
              "moments here. Quadratic LogSV has positive historical drift coefficients "
              "and a generalised inverse Gaussian volatility law. The 3/2 variance "
              "has inverse-gamma shape $2+2c/\\nu^2>2$ because $c>0$.", "",
              "The optimiser restricts the left side of each binding inequality to "
              "at most 0.9999 times the right side. A separate fit uses 0.99. "
              "The strict mathematical boundary excludes equality. The numerical cap "
              "keeps each fitted parameter vector strictly inside the admissible region.", "",
              "### Sensitivity to the interior margin", ""]
    rows = []
    for r in subset.itertuples():
        rows.append([r.market, r.model, f"{r.baseline_pp:.5f}", f"{r.rmse_pp:.5f}",
                     f"{r.delta_pp:+.5f}", f"{r.one_pct_pp:.5f}", f"{r.optimizer_s:.1f}"])
    lines += table(rows, ["Surface", "Model", "Old", "0.01%", "Change", "1%", "Fit s"])
    lines += ["Every affected fit reaches its numerical moment boundary. The dimensionless "
              "ratio $E[V^2]/E[V]^2$ is about 10,000 for GARCH and 20,000 for linear "
              "LogSV. Even a finite second moment can be very large. The 1% margin "
              "reduces those ratios to about 100 and 197. Detailed moments and validation "
              "statistics appear in [checks.csv](checks.csv).", ""]
    delta = (subset.one_pct_pp-subset.rmse_pp).max()
    lines += [f"Moving from the 0.01% to the 1% margin raises RMSE by at most {delta:.5f} "
              "percentage points across the eight affected fits. All four surface "
              "winners stay the same.", "",
              "### Size of the stationary moments", "",
              "Each cell reports stationary root mean square volatility "
              "$\\sqrt{E[V]}$ in annual percent, followed by the unitless ratio "
              "$E[V^2]/E[V]^2$. The ratio equals one plus the squared coefficient "
              "of variation of variance. Reading both together separates a small "
              "mean from a large absolute second moment.", ""]
    data = checks.set_index(["model", "market"])
    rows = []
    for model in matrix.index:
        row = [model]
        for label in base.LABELS:
            obs = data.loc[(model, label), :]
            row.append(f"{100*np.sqrt(obs.stationary_mean):.2f}% / {obs.moment_ratio:,.2f}")
        rows.append(row)
    lines += table(rows, ["Model", *matrix.columns])
    lines += ["Quadratic LogSV reaches its 1% target volatility floor on TLT and TLT+. "
              "The fitted stationary root mean square volatilities are only 1.43% and "
              "1.69%. The large ratios reflect low mean variance in both cases. "
              "An accurate fit over these expiries can coexist with an implausibly low "
              "long-run level. These are pricing-measure quantities. They should be "
              "assessed separately from historical volatility forecasts.", "",
              "### Parameter changes", "",
              "Entries show old → new. Initial and target levels are annual volatility "
              "decimals. For GARCH they are the square roots of initial and target variance. "
              "Loading is ν for GARCH and total volatility diffusion "
              "$\\sqrt{\\beta^2+\\varepsilon^2}$ for linear LogSV. The correlation for "
              "linear LogSV is β divided by that total. The [native parameters](parameters.csv) "
              "include both loadings separately.", ""]
    rows = []
    for label in base.LABELS:
        for name in ACTIVE:
            r = base.pilot.read(output(label, name))
            a, b = (comparable(name, item) for item in (r["baseline_x"], r["x"]))

            def pair(i):
                return f"{a[i]:z.4f} → {b[i]:z.4f}"

            scale = 2 if name == "GARCH" else 1
            rows.append([label, TITLE[name], pair("initial_vol"), pair("target_vol"),
                         pair("initial_rho"), f"{a['relative_volvol']*scale:.4f} → "
                         f"{b['relative_volvol']*scale:.4f}"])
    lines += table(rows, ["Market", "Model", "Initial", "Target", "ρ", "Loading"])
    lines += ["## Computation and checks", "",
              "The baseline is the [seven-model study](../calibration_seven_chebyshev_20261216/"
              "README.md). The three July 2026 surfaces use 15 July. TLT+ is the TLT "
              "surface of 2 August 2024. Quotes, discounting, drift specifications, "
              "martingale restrictions and historical parameters are unchanged. "
              "The two historical quadratic coefficients stay fixed for quadratic LogSV. "
              "Other models retain the previous local speed "
              "$\\kappa=\\kappa_1+\\kappa_2\\theta_P$, including $a$ for 3/2.", "",
              "GARCH and linear LogSV were calibrated from two feasible starts and refined "
              "with the Chebyshev pricer. The sensitivity runs start from those fits. "
              "The other 20 problems have the same feasible set as before and were "
              "reoptimised from the old solutions. Their mean absolute RMSE change was "
              f"{scores[scores.baseline_finite].delta_pp.abs().mean():.2g} pp. "
              "Optimiser seconds include all numerical refinements in each main run. "
              "They exclude external verification and sensitivity fits. Parallel load and "
              "different starts affect runtimes, so these are execution records.", "",
              "Two far SPXW calls with strikes 8,200 and 8,600 have extremely small premiums "
              "under constrained GARCH. To avoid cancellation, the final least-squares stage "
              "and checks use damped call inversion on bounded log-variance intervals. "
              "Damping orders 105, 110 and 135 use half-widths 2.5, 2.9 and 3.7. "
              "A separate direct tridiagonal solver uses order 95 and half-width 4. "
              "These finite-domain checks make no claim about a high-order moment of "
              "the unbounded stock price. No quote was dropped or price clipped.", "",
              "All 28 main fits and eight sensitivity fits pass the price and grid checks. "
              "Independent checks use analytical solutions for Heston, Gaussian and 3/2, "
              "and a finite-difference PDE for the other models. The maximum absolute "
              f"independent IV difference was {checks.max_ref_pp.max():.5g} pp in the main "
              f"fits and {diagnostic.max_ref_pp.max():.5g} pp including sensitivities, "
              f"below the {TOL} pp tolerance. Each stationary moment was recomputed "
              "from the invariant distribution.", "",
              "## Reproduction", "",
              "Run from the repository root with the same frozen inputs and environment "
              "as the baseline study. This study writes to its own directory. Use "
              "`fit --redo` to repeat the full search in place. The check step also "
              "runs the final SPXW refinements.", "",
              "```powershell",
              "$py = 'C:\\Python\\StochVolModels312\\Scripts\\python.exe'",
              "$env:PYTHONPATH = (Resolve-Path src).Path",
              "$env:PYTHONDONTWRITEBYTECODE = '1'",
              "$env:OPENBLAS_NUM_THREADS = '1'",
              "$env:OMP_NUM_THREADS = '1'",
              "$env:MKL_NUM_THREADS = '1'",
              "$env:MPLBACKEND = 'Agg'",
              "$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'review_calfit_numba'",
              "$env:MPLCONFIGDIR = Join-Path $env:TEMP 'review_calfit_mpl'",
              "$study = 'papers.robust_volatility_models_2026.replication.' + "
              "'calibration_finite_variance_moment_20261216'",
              "& $py -B -m \"$study.fit\" --workers 9",
              "& $py -B -m \"$study.fit\" --check --workers 9",
              "& $py -B -m \"$study.report\"",
              "```", "",
              "Files include the [comparison](comparison.csv), [parameter estimates]"
              "(parameters.csv), [moment checks](checks.csv), [per-expiry errors]"
              "(maturities.csv), [optimiser stages](stages.csv) and [all quotes](quotes.csv).", ""]
    (HERE/"README.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:20]))


class Locals(Enum):
    REPORT = auto()


def run_local(local: Locals = Locals.REPORT):
    if local != Locals.REPORT:
        raise ValueError(local)
    report(*collect())
    files = [*HERE.glob("*.py"), *base.HERE.glob("*.py")]
    base.save(HERE/"metadata.json", dict(environment=base.pilot.environment(),
                                         hashes={f.relative_to(HERE.parent).as_posix():
                                                 base.pilot.digest(f) for f in files}))


if __name__ == '__main__':
    run_local(local=Locals.REPORT)
