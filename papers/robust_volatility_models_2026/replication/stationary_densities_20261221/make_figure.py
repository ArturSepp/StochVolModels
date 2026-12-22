"""Stationary log-volatility laws under the physical filter estimates.

Run from the repository root with src on PYTHONPATH. All paths are relative to
this replication package. The only market inputs are the 24 frozen histories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from importlib.metadata import version
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats
from scipy.integrate import quad
from scipy.special import gammaln, kve, logsumexp, roots_legendre

from ..filter_estimates_table_20261220 import make_table as source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPT = Path(__file__).resolve()
REPORT = HERE / "REPORT.md"
SUMMARY = HERE / "tables/stationary_summary.csv"
FIGURE = HERE / "figures/stationary_log_vol_densities"
RECORD = HERE / "run_record.json"
MODELS = {key: (name, terms) for name, key, terms in source.SPECIFICATIONS if key != "Gaussian"}
EXAMPLES = dict(source.EXAMPLES)
LEVELS = (0.001, 0.05, 0.5, 0.95, 0.999)
# Match calibration_grid_report_20261219.make_exhibits.SMILE_MODELS and
# own_speed_exhibits_20261220.results for Heston, quadratic LogSV and the legend.
STYLES = {
    "Heston": ("#6B6B6B", "--", 1.1),
    "ExpOU": ("#B35806", (0, (4, 1.4, 1, 1.4)), 1.2),
    "Linear": ("#00776C", (0, (5.5, 1.6)), 1.2),
    "Quadratic": ("#1F4E9A", "-", 1.6),
    "GARCH": ("#824993", ":", 1.5),
    "ThreeHalves": ("#BC4353", (0, (2.5, 1.5)), 1.2),
}
FIELDS = (
    "theta",
    "m",
    "kappa",
    "kappa1",
    "kappa2",
    "a",
    "c",
    "nu",
    "rho",
    "beta",
    "epsilon",
    "v",
    "A",
    "B",
    "C",
)


class Locals(Enum):
    FIGURE = "figure"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def printed_cells() -> dict:
    """Parse both side-by-side blocks of the actual TeX table, including its precision."""
    lines = source.OUTPUT.read_text(encoding="utf8").splitlines()
    header = lines[1].split(r"\\")[0].split(" & ")
    if header[2:6] != list(EXAMPLES) or header[8:12] != list(EXAMPLES):
        raise ValueError("Unexpected filter table header")
    result = {}
    for start in (0, 6):
        name = ""
        for line in lines[2:-1]:
            cells = [s.strip().strip("$") for s in line.removesuffix(r"\\").split("&")]
            label, symbol, *values = cells[start : start + 6]
            name = label or name
            if symbol:
                for asset, value in zip(EXAMPLES, values, strict=True):
                    key = asset, name, symbol
                    if key in result:
                        raise ValueError(f"Duplicate printed estimate {key}")
                    result[key] = value
    return result


def load_estimates():
    printed = printed_cells()
    archived = json.loads(source.RECORD.read_bytes())
    hashes, records = {}, []
    if digest(source.OUTPUT) != archived["output"]["tables/filter_estimates.tex"]:
        raise ValueError("The printed estimates have changed since the table was generated")
    for asset, folder in EXAMPLES.items():
        case, date = folder.split("/")
        for key, (name, terms) in MODELS.items():
            path = source.SOURCE / folder / key / "history.json"
            raw = path.read_bytes()
            record = json.loads(raw)
            rel = path.relative_to(ROOT).as_posix()
            hashes[rel] = hashlib.sha256(raw).hexdigest()
            if hashes[rel] != archived["inputs"][rel]:
                raise ValueError(f"Filter input changed since tab:filter-estimates: {rel}")
            if (record["case"], record["date"], record["model"]) != (case, date, key) or record[
                "end"
            ] >= date:
                raise ValueError(f"Invalid identity or sample end in {rel}")
            params = {
                k: float(record["parameters"][k]) for k in FIELDS if k in record["parameters"]
            }
            for symbol, field in terms:
                cell = printed[asset, name, symbol]
                digits = len(cell.partition(".")[2])
                if f"{params[field]:.{digits}f}" != cell:
                    raise ValueError(
                        f"K3 failed for {asset} {name} {field}: {params[field]} vs {cell}"
                    )
            if key in ("Linear", "Quadratic"):
                np.testing.assert_allclose(
                    params["v"],
                    math.hypot(params["beta"], params["epsilon"]),
                    rtol=1e-12,
                    atol=1e-14,
                )
            if key == "Quadratic":
                k, h, t = params["kappa1"], params["kappa2"], params["theta"]
                np.testing.assert_allclose(
                    [params["A"], params["B"], params["C"]],
                    [k * t, h * t - k, h],
                    rtol=1e-12,
                    atol=1e-14,
                )
            records.append(
                dict(
                    asset=asset,
                    date=date,
                    sample_start=record["start"],
                    sample_end=record["end"],
                    model=key,
                    specification=name,
                    k3_cells=len(terms),
                    **params,
                )
            )
    if len(hashes) != 24 or sum(r["k3_cells"] for r in records) != 100:
        raise ValueError("Expected 24 different inputs and 100 physical estimate cells")
    return records, hashes


@dataclass(frozen=True)
class Law:
    """For native state X = sigma**power, evaluate the density of u = log(sigma)."""

    family: str
    power: int
    log_constant: float
    mode_u: float
    eta: float | None = None
    q: float | None = None
    b: float | None = None
    mean: float | None = None
    sd: float | None = None

    def density(self, u):
        """Log-state densities in eq:loggig and the scorecard, including d log X / du."""
        if self.family == "Normal":
            exponent = self.log_constant - 0.5 * ((u - self.mean) / self.sd) ** 2
        else:
            w = self.power * u
            exponent = self.log_constant + self.eta * w
            # Infinite-interval quadrature visits tails where a negative
            # exponential term is -infinity and the density rounds to zero.
            with np.errstate(over="ignore"):
                if self.q is not None:
                    exponent = exponent - self.q * np.exp(-w)
                if self.b is not None:
                    exponent = exponent - self.b * np.exp(w)
        return self.power * np.exp(exponent)

    def quantiles(self) -> np.ndarray:
        """Return annual volatility quantiles in decimal units."""
        if self.family == "Normal":
            return np.exp(stats.norm.ppf(LEVELS, loc=self.mean, scale=self.sd))
        if self.family == "GIG":
            native = stats.geninvgauss.ppf(
                LEVELS, self.eta, 2 * math.sqrt(self.q * self.b), scale=math.sqrt(self.q / self.b)
            )
        elif self.family == "Gamma":
            native = stats.gamma.ppf(LEVELS, self.eta, scale=1 / self.b)
        else:
            native = stats.invgamma.ppf(LEVELS, -self.eta, scale=self.q)
        return native ** (1 / self.power)

    def finite(self, order: int) -> bool:
        """The order-th variance moment requires the native power 2*order/power."""
        return self.family != "Inverse gamma" or -self.eta > 2 * order / self.power


def stationary(p: dict) -> Law:
    """Construct the physical law using eq:gig-parameters, eq:gig and eq:loggig."""
    model = p["model"]
    if any(not math.isfinite(p[k]) for k in FIELDS if k in p):
        raise ValueError("Non-finite physical parameter")
    if p.get("v", p.get("nu")) <= 0:
        raise ValueError("Non-positive diffusion loading")
    if model == "ExpOU":
        if p["kappa"] <= 0:
            raise ValueError("OU mean reversion must be positive")
        sd = p["nu"] / math.sqrt(2 * p["kappa"])
        return Law("Normal", 1, -math.log(sd * math.sqrt(2 * math.pi)), p["m"], mean=p["m"], sd=sd)
    if model == "Quadratic":
        # Checked stochvolmodels.__all__, models.logsv, LogSvParams and
        # models.one_factor.stationary_moments. None exports a stationary GIG PDF.
        # logsv_pricer.logsv_pdfs and fitters.logsv_smile.calc_logsv_pdf
        # describe finite horizons. Use the normalizer in eq:loggig here.
        scale = 2 / p["v"] ** 2
        q, b, eta = scale * p["A"], scale * p["C"], scale * p["B"] - 1
        if not (q > 0 and b > 0 and math.isfinite(eta)):
            raise ValueError(f"GIG requires positive q and b, got {q}, {b}, {eta}")
        z = 2 * math.sqrt(q * b)
        log_c = eta / 2 * (math.log(b) - math.log(q)) - math.log(2) - math.log(kve(eta, z)) + z
        mode = math.asinh(eta / z) + 0.5 * math.log(q / b)
        return Law("GIG", 1, log_c, mode, eta, q, b)
    if model == "Heston":
        b = 2 * p["kappa"] / p["nu"] ** 2
        eta = p["theta"] * b
        if not (eta > 0 and b > 0):
            raise ValueError(f"Gamma requires positive shape and rate, got {eta}, {b}")
        return Law("Gamma", 2, eta * math.log(b) - gammaln(eta), math.log(eta / b) / 2, eta, b=b)
    if model == "ThreeHalves":
        q = 2 * p["a"] / p["nu"] ** 2
        eta = -2 - 2 * p["c"] / p["nu"] ** 2
    elif model in ("Linear", "GARCH"):
        scale = 2 * p["kappa"] / p["v" if model == "Linear" else "nu"] ** 2
        q, eta = scale * p["theta"], -1 - scale
    else:
        raise KeyError(model)
    if not (eta < 0 and q > 0):
        raise ValueError(f"Inverse gamma requires eta < 0 and q > 0, got {eta}, {q}")
    power = 1 if model == "Linear" else 2
    return Law(
        "Inverse gamma",
        power,
        -eta * math.log(q) - gammaln(-eta),
        math.log(q / -eta) / power,
        eta,
        q,
    )


def native_sde(p: dict):
    """Return drift, squared diffusion, d log X/du and an integration anchor in X.

    This reference uses only the native SDE, not the distribution parameters.
    The two LogSV loadings enter separately. Quadratic drift is factored.
    """
    model = p["model"]
    if model in ("Quadratic", "Linear"):
        k1, k2 = (p["kappa1"], p["kappa2"]) if model == "Quadratic" else (p["kappa"], 0.0)

        def mu(x):
            return (k1 + k2 * x) * (p["theta"] - x)

        def diffusion2(x):
            return (p["beta"] * x) ** 2 + (p["epsilon"] * x) ** 2

        return mu, diffusion2, 1, p["theta"]
    nu2 = p["nu"] ** 2
    if model == "ExpOU":
        # Ito correction for X=sigma, not log sigma.
        def drift(x):
            return x * (p["kappa"] * (p["m"] - np.log(x)) + nu2 / 2)

        return drift, lambda x: nu2 * x**2, 1, math.exp(p["m"])
    if model == "ThreeHalves":
        return lambda x: x * (p["a"] - p["c"] * x), lambda x: nu2 * x**3, 2, p["a"] / p["c"]
    if model in ("GARCH", "Heston"):
        exponent = 1 if model == "Heston" else 2
        return lambda x: p["kappa"] * (p["theta"] - x), lambda x: nu2 * x**exponent, 2, p["theta"]
    raise KeyError(model)


def speed_reference(p: dict, u: np.ndarray, span: int = 96, order: int = 24) -> np.ndarray:
    """Integrate the speed measure twice in X, then transform by dX/du.

    Dyadic positive intervals resolve the origin and the far tail. Accumulating
    the inner integral outwards from the middle avoids subtracting two large
    antiderivatives. Neither quadrature uses the closed-form parameters.
    """
    mu, variance, power, anchor = native_sde(p)
    edges = anchor * np.exp2(np.arange(-span, span + 1, dtype=float))
    nodes, weights = roots_legendre(order)
    fractions = (nodes + 1) / 2

    def primitive(left, right):
        width = right - left
        x = left[:, None] + width[:, None] * fractions
        return width * ((mu(x) / variance(x)) @ weights)  # 2 in 2 mu/s^2 cancels dx factor 1/2

    area = primitive(edges[:-1], edges[1:])
    base = np.r_[-np.cumsum(area[:span][::-1])[::-1], 0.0, np.cumsum(area[span:])]

    def log_speed(x):
        i = np.searchsorted(edges, x, side="right") - 1
        if np.min(i) < 0 or np.max(i) >= len(area):
            raise ValueError("Comparison grid outside native integration domain")
        return base[i] + primitive(edges[i], x) - np.log(variance(x))

    widths = np.diff(edges)
    native_x = edges[:-1, None] + widths[:, None] * fractions
    native_weights = widths[:, None] * weights / 2
    log_mass = logsumexp(log_speed(native_x.ravel()) + np.log(native_weights.ravel()))
    x = np.exp(power * u)
    return power * x * np.exp(log_speed(x) - log_mass)


def verify(p: dict, law: Law) -> dict:
    """Validate mass, quantiles and peak-scaled native speed density errors."""
    mode = law.mode_u

    def integrate(left, right):
        return quad(law.density, left, right, epsabs=2e-12, epsrel=2e-12, limit=200)[0]

    mass_error = abs(integrate(-np.inf, mode) + integrate(mode, np.inf) - 1)
    quantiles = law.quantiles()
    if not np.isfinite(quantiles).all() or not np.all(np.diff(quantiles) > 0):
        raise ArithmeticError("Unordered quantiles")
    cdf_error = max(
        abs(integrate(-np.inf, math.log(x)) - a) for x, a in zip(quantiles, LEVELS, strict=True)
    )
    u = np.unique(np.r_[np.linspace(-10.0, 6.0, 8193), mode, np.log(quantiles)])
    closed = law.density(u)
    ref = speed_reference(p, u)
    coarse = speed_reference(p, u, span=72, order=16)
    peak = law.density(mode)
    gap = np.abs(closed - ref)
    k2 = np.max(gap) / peak
    stability = np.max(abs(coarse - ref)) / peak
    if not (mass_error < 1e-8 and k2 < 1e-6 and stability < 1e-6 and cdf_error < 1e-8):
        raise ArithmeticError(
            f"{p['asset']} {p['model']}: mass={mass_error}, speed={k2}, "
            f"refinement={stability}, quantiles={cdf_error}"
        )
    return dict(
        **p,
        native_state="sigma" if law.power == 1 else "V",
        family=law.family,
        eta=law.eta,
        q=law.q,
        b=law.b,
        log_sigma_sd=law.sd,
        **dict(
            zip(
                ("p001_pct", "p05_pct", "median_pct", "p95_pct", "p999_pct"),
                100 * quantiles,
                strict=True,
            )
        ),
        finite_E_V=law.finite(1),
        finite_E_V2=law.finite(2),
        k1_mass_error=mass_error,
        k2_max_abs=float(np.max(gap)),
        k2_peak_relative=float(k2),
        k2_refinement=float(stability),
        cdf_max_error=cdf_error,
        k4_domain="pass",
    )


def panel_title(asset: str) -> str:
    date = datetime.fromisoformat(EXAMPLES[asset].split("/")[1])
    return f"{asset} {date.day} {date:%b %Y}"


def plot(rows: list[dict], laws: dict) -> dict:
    """Four physical log-volatility density panels at the 160 mm manuscript width."""
    limits = {}
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 400,
        "savefig.bbox": None,
    }
    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(160 / 25.4, 5.15))
        fig.subplots_adjust(
            left=0.092, right=0.972, top=0.944, bottom=0.205, wspace=0.21, hspace=0.37
        )
        handles = {}
        for ax, asset in zip(axes.flat, EXAMPLES, strict=True):
            sample = [r for r in rows if r["asset"] == asset]
            lo = max(1.0, min(r["p001_pct"] for r in sample))
            hi = min(500.0, max(r["p999_pct"] for r in sample))
            limits[asset] = [lo, hi]
            u = np.linspace(math.log(lo / 100), math.log(hi / 100), 1601)
            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            ax.set_title(panel_title(asset), pad=5)
            candidates = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 500]
            ticks = []
            for value in candidates:
                if lo <= value <= hi and (
                    not ticks or math.log(value / ticks[-1]) > 0.092 * math.log(hi / lo)
                ):
                    ticks.append(value)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", which="minor", length=0)
            ax.grid(axis="y", lw=0.4, color="#E2E4E7")
            ax.set_axisbelow(True)
            for r in sample:
                key = r["model"]
                color, dash, width = STYLES[key]
                (line,) = ax.plot(
                    100 * np.exp(u),
                    laws[asset, key].density(u),
                    color=color,
                    ls=dash,
                    lw=width,
                    label=r["specification"],
                    zorder=4 if key == "Quadratic" else 2,
                )
                handles[key] = line
            ax.set_ylim(bottom=0)
        fig.supylabel(r"Density per unit of $\log \sigma$", x=0.009, y=0.57, fontsize=9)
        fig.supxlabel(r"Annual volatility $\sigma$ (%), logarithmic scale", fontsize=9, y=0.113)
        # Matplotlib fills the legend down each column. Read rows left to right.
        ordered = [handles[k] for k in MODELS if k in handles]
        n = (len(ordered) + 1) // 2
        legend = [line for col in range(n) for line in ordered[col::n]]
        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=n,
            columnspacing=1.4,
            handlelength=2.8,
            fontsize=7.5,
            bbox_to_anchor=(0.52, 0.001),
        )
        FIGURE.parent.mkdir(exist_ok=True)
        fig.savefig(FIGURE.with_suffix(".png"))
        fig.savefig(
            FIGURE.with_suffix(".pdf"),
            metadata={
                "CreationDate": None,
                "ModDate": None,
                "Title": "Stationary log volatility at the physical filter estimates",
            },
        )
        plt.close(fig)
    return limits


def write_report(rows, excluded, limits):
    worst1 = max(rows, key=lambda r: r["k1_mass_error"])
    worst2 = max(rows, key=lambda r: r["k2_peak_relative"])
    finite1 = sum(r["finite_E_V"] for r in rows)
    finite2 = sum(r["finite_E_V2"] for r in rows)
    btc = [r for r in rows if r["asset"] == "BTC"]
    low = min(btc, key=lambda r: r["p95_pct"])
    high = max(btc, key=lambda r: r["p95_pct"])
    near = [r for r in rows if r["model"] == "GARCH" and 2 < -r["eta"] < 2.001]
    boundary = ""
    if near:
        names = ", ".join(r["asset"] for r in near)
        boundary = (
            f"For the GARCH diffusion ({names}), the inverse-Gamma shape is "
            f"{-near[0]['eta']:.5f} to five decimal places. The second moment of variance "
            "exists only for shape strictly above 2. Rounding before the test could change "
            "the classification. The result concerns the fitted laws and can be sensitive "
            "to small changes in the estimates."
        )
    intro = rf"""# Stationary log volatility at the historical filter estimates

Artur Sepp and Parviz Rakhmonov · *What Is a Robust Stochastic Volatility Model?*

## Draft caption

**Draft — Similar BTC medians conceal different upper tails.** The six models put median annual BTC volatility between {min(r["median_pct"] for r in btc):.1f}% and {max(r["median_pct"] for r in btc):.1f}%. The 95th percentile ranges from {low["p95_pct"]:.1f}% for {low["specification"]} to {high["p95_pct"]:.1f}% for the {high["specification"]}. The curves show the stationary density of log volatility under the physical measure at the historical estimates in the filter table. The horizontal axis shows annual volatility in percent on a logarithmic scale. Each panel spans the outer 0.1% and 99.9% quantiles across its six laws, subject to limits of 1% and 500%. Signed Gaussian volatility is omitted because its state can be negative.

![Six stationary densities of log volatility for SPXW, GLD, TLT and BTC](figures/stationary_log_vol_densities.png)

[Vector figure](figures/stationary_log_vol_densities.pdf) · [Full-precision estimates, quantiles and checks](tables/stationary_summary.csv) · [Run record](run_record.json)

## Numerical checks

| Check | Result |
|---|---|
| K1 · Unit mass | {len(rows)} passed. Largest absolute error {worst1["k1_mass_error"]:.3e} for {worst1["asset"]} {worst1["specification"]} (limit 1e-8). |
| K2 · Independent speed density | {len(rows)} passed. Largest absolute difference relative to the corresponding peak {worst2["k2_peak_relative"]:.3e} for {worst2["asset"]} {worst2["specification"]} (limit 1e-6). |
| K3 · Printed estimates | All 100 physical entries across 24 records matched the printed decimals. The 24 record hashes and the table hash also matched the archived manifest. |
| K4 · Parameter domains | {len(rows)} valid, {len(excluded)} excluded. |

K1 uses adaptive quadrature on the real line, split at the density mode. The largest absolute CDF residual across all five quantiles was {max(r["cdf_max_error"] for r in rows):.3e}.

For K2 the native state $X$ is volatility or variance. With drift $\mu$ and diffusion coefficient $s$, the independent calculation integrates

$$
h(x)=s(x)^{{-2}}\exp\left(\int_{{x_*}}^x\frac{{2\mu(z)}}{{s(z)^2}}\,dz\right),
\qquad f_U(u)=\frac{{r e^{{ru}}h(e^{{ru}})}}{{\int_0^\infty h(x)\,dx}}.
$$

Here $X=\sigma^r$ with $r=1$ or $2$. The calculation uses the factored quadratic drift, both LogSV diffusion loadings and the Itô drift for exponential OU in volatility. Both numerical integrations use 24-point Gauss–Legendre rules in the native state on 192 intervals between successive powers of two around a positive reference level. The comparison uses 8,193 points on $-10\le u\le 6$, the mode and five quantiles. Repeating with 16 nodes and 144 intervals changed the result by at most {max(r["k2_refinement"] for r in rows):.3e} of peak density. The display limits do not enter the normalisation.

## Physical distributions

Of {len(rows)} laws, {finite1} have finite mean variance and {finite2} have finite second moment of variance. The tests use unrounded estimates. For inverse-Gamma shape $-\eta$ the condition for $E[V^j]$ is $-\eta>2j/r$. The positive-parameter GIG, Gamma and lognormal laws have both moments.

{boundary}

The quantiles are annual percentages. A dash means the coefficient does not enter the law. For the normal law the CSV gives the log mean and standard deviation. The last two columns indicate whether the corresponding moment is finite.

| Example | Specification | $\eta$ | $q$ | $b$ | 5% | Median | 95% | $E[V]$ | $E[V^2]$ |
|---|---|---:|---:|---:|---:|---:|---:|:---:|:---:|"""

    def value(x):
        return "—" if x is None else f"{x:.5f}"

    lines = [intro]
    for r in rows:
        lines.append(
            f"| {r['asset']} | {r['specification']} | {value(r['eta'])} | {value(r['q'])} | "
            f"{value(r['b'])} | {r['p05_pct']:.2f} | {r['median_pct']:.2f} | {r['p95_pct']:.2f} | "
            f"{'Yes' if r['finite_E_V'] else 'No'} | {'Yes' if r['finite_E_V2'] else 'No'} |"
        )
    lines += [
        "",
        *excluded,
        "## Samples and plotted limits",
        "",
        "| Example | First session | Last session | Range (%) |",
        "|---|---|---|---:|",
    ]
    for asset, (lo, hi) in limits.items():
        p = next(r for r in rows if r["asset"] == asset)
        lines.append(
            f"| {panel_title(asset)} | {p['sample_start']} | {p['sample_end']} | {lo:.3f}–{hi:.3f} |"
        )
    lines += [
        "",
        "## Reproduction",
        "",
        "Run from the repository root with the StochVolModels Python environment active. "
        "The script reads the original physical parameters and performs no estimation.",
        "",
        "~~~powershell",
        "$env:PYTHONPATH = (Resolve-Path src).Path",
        "python -B -m " + __package__ + ".make_figure",
        "~~~",
        "",
        "The [producer](make_figure.py) follows the [manuscript](../../paper/robust_volatility_models.tex) "
        "scorecard and the equations labelled `eq:gig-parameters`, `eq:gig` and `eq:loggig`. "
        "The [printed estimates](../filter_estimates_table_20261220/tables/filter_estimates.tex) "
        "are used only for validation. The records come from `historical_filter_all_models_20261220`. "
        "SVM exposes stationary moments through `models.one_factor.stationary_moments`. "
        "No stationary LogSV density or GIG evaluator was found among the package exports. "
        "The producer computes the logarithmic normalisers with SciPy’s scaled Bessel function "
        "and log Gamma function.",
    ]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


def run_local(local: Locals = Locals.FIGURE) -> None:
    if local != Locals.FIGURE:
        raise ValueError(local)
    estimates, inputs = load_estimates()
    rows, laws, excluded = [], {}, []
    for p in estimates:
        try:
            law = stationary(p)
        except ValueError as error:
            excluded.append(f"- Excluded {p['asset']} {p['specification']} under K4. {error}")
            continue
        laws[p["asset"], p["model"]] = law
        rows.append(verify(p, law))
    if any(not any(r["asset"] == asset for r in rows) for asset in EXAMPLES):
        raise ValueError(f"Cannot draw an empty panel. {excluded}")
    SUMMARY.parent.mkdir(exist_ok=True)
    identifiers = [
        "asset",
        "date",
        "sample_start",
        "sample_end",
        "model",
        "specification",
        "native_state",
        "family",
    ]
    header = list(dict.fromkeys([*identifiers, *FIELDS, *(k for row in rows for k in row)]))
    with SUMMARY.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    limits = plot(rows, laws)
    write_report(rows, excluded, limits)
    outputs = [SUMMARY, FIGURE.with_suffix(".png"), FIGURE.with_suffix(".pdf"), REPORT]
    record = dict(
        script=digest(SCRIPT),
        producer=SCRIPT.name,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        command="python -B -m " + __package__ + ".make_figure",
        versions={
            "python": platform.python_version(),
            **{
                key: version(key)
                for key in ("numpy", "scipy", "matplotlib", "pillow", "stochvolmodels")
            },
        },
        inputs=inputs,
        references={
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in (source.OUTPUT, source.RECORD, Path(source.__file__))
        },
        outputs={p.relative_to(HERE).as_posix(): digest(p) for p in outputs},
        measure="physical",
        quantile_levels=list(LEVELS),
        axis_limits_pct=limits,
        checks=dict(
            n=len(rows),
            K1_max_mass_error=max(r["k1_mass_error"] for r in rows),
            K2_max_peak_relative=max(r["k2_peak_relative"] for r in rows),
            K3_matching_cells=sum(p["k3_cells"] for p in estimates),
            K4_excluded=excluded,
        ),
    )
    RECORD.write_text(
        json.dumps(record, allow_nan=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(record["checks"], indent=2))
    print("Figure, summary and report written to", HERE)


if __name__ == "__main__":
    run_local(local=Locals.FIGURE)
