"""Replay frozen vega fits and optimise the relative IV loss (W1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from enum import Enum, auto
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..calibration_vega_20261216 import study as st

base, finite, pilot = st.base, st.finite, st.pilot
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = st.HERE / "fits.json"
PIN = "42319ee15c2c57adc61cde4ede9373cc01c2a69b044bb9d52484fd2da20b4078"
K1 = HERE / "replay.json"
KEYS = [f"{m}/{n}" for m, n in st.tasks() if n != st.ALT]
SCORES = ("rmse_pp", "relative_pct", "coverage_pct")
REC = dict[str, Any]
FITS = HERE / "relative_fits.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance() -> REC:
    """Identify local solver and research inputs, including files outside the commit."""
    files = [
        ARCHIVE,
        *st.FILES.values(),
        finite.HERE / "quotes.csv",
        finite.HERE / "comparison.csv",
        st.HERE / "study.py",
        base.HERE / "fit.py",
        base.HERE / "verify.py",
        base.HERE / "exhibits.py",
        finite.HERE / "fit.py",
        finite.HERE / "wing.py",
        finite.HERE / "report.py",
        Path(pilot.__file__),
        HERE.parent / "calibration_chebyshev_fixed_kappa_20261216" / "benchmarks.py",
    ]
    files.extend(finite.output(m, n) for m in base.LABELS for n in st.MODELS)
    files.extend(
        REPO / "src/stochvolmodels" / file
        for file in (
            "models/one_factor.py",
            "pricers/chebyshev_pricer.py",
            "utils/_fourier_quadrature.py",
            "tests/_chebyshev_references.py",
            "data/option_chain.py",
        )
    )
    return {f.relative_to(REPO).as_posix(): digest(f) for f in files}


@lru_cache(maxsize=1)
def archive() -> REC:
    assert digest(ARCHIVE) == PIN
    records = pilot.read(ARCHIVE)["fits"]
    assert len(KEYS) == 42 and set(records) == {*KEYS, "BTC Mar/Heston original"}
    assert abs(records["BTC Mar/Heston"]["bounds"][1][0] - 0.64) < 1e-14
    return {key: records[key] for key in KEYS}


def saved(path: Path, record: REC) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(record, indent=2, default=pilot.october.serial, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def surface(rec: REC) -> Any:
    s, _ = st.load(rec["market"])
    assert s.hashes == rec["source"] and s.hist == rec["physical"]
    assert len(s.groups) == 4 and rec["status"] == "validated"
    assert np.all(s.weights > 0)
    np.testing.assert_allclose(
        [s.weights[g.index].sum() for g in s.groups], 0.25, rtol=0, atol=1e-14
    )
    return s


def is_wing(market: str, name: str) -> bool:
    return market == "SPXW" and name in ("GARCH", "Linear", "ThreeHalves")


def replay_one(key: str) -> REC:
    b = archive()[key]
    s = surface(b)
    name = b["model"]
    p = base.params(s, name, b["x"])
    n, width = b["grids"][-1]
    px = base.ChebyshevPricer(grid=base.ChebyshevGrid(n, width), spatial_tol=None).price_chain(
        s.chain, p
    )
    if is_wing(b["market"], name):
        st.tail_prices(s.chain, p, name, px, "final")
    base.check_shape(s, px)
    iv = base.invert(s.chain, px)
    actual = st.score(s, iv)
    delta = {k: abs(actual[k] - b[k]) for k in SCORES}
    bad = np.where(abs(iv - b["iv"]) > 1e-10)[0]
    quotes = pd.concat(s.groups, ignore_index=True)
    independent = st.independent(s, pilot.flat(px), iv)
    return dict(
        key=key,
        gap=delta,
        scores=actual,
        max_quote_pp=100 * np.max(abs(iv - b["iv"])),
        first_mismatch=quotes.contract.iloc[bad[0]] if bad.size else None,
        independent_max=max(abs(independent[i] - actual[k]) for i, k in enumerate(SCORES)),
        ok=bool(
            max(delta.values()) <= 1e-8
            and np.allclose(
                independent, [*(actual[k] for k in SCORES), actual["inside"]], rtol=0, atol=1e-6
            )
        ),
    )


def require_replay() -> None:
    report = pilot.read(K1)
    assert report["inputs"] == provenance() and report["environment"] == pilot.environment()
    assert set(report["rows"]) == set(KEYS)
    assert all(r["ok"] and max(r["gap"].values()) <= 1e-8 for r in report["rows"].values())
    assert sum(r["scores"]["quotes"] for r in report["rows"].values()) == 3563


def replay(workers: int) -> None:
    out = dict(environment=pilot.environment(), inputs=provenance(), rows={})
    assert sum(archive()[f"{m}/Heston"]["quotes"] for m in st.MARKETS) == 509
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(replay_one, k): k for k in KEYS}
        for job in as_completed(jobs):
            k = jobs[job]
            out["rows"][k] = r = job.result()
            saved(K1, out)
            print("K1", len(out["rows"]), k, max(r["gap"].values()), flush=True)
            if not r["ok"]:
                for todo in jobs:
                    todo.cancel()
                raise ArithmeticError(r)
    require_replay()
    print("K1 passed", flush=True)


def build_job(key: str, **kw: Any) -> REC:
    """One record can change the objective, one interval or the two LogSV loadings."""
    return dict(key=key, label=kw.pop("label", key), **kw)


def limits(
    fields: list[str], x: np.ndarray, bounds: np.ndarray, usage: float | None
) -> list[str]:
    lo, hi = bounds
    tags = [
        k + suffix
        for k, a, b in zip(fields, (x - lo) / (hi - lo), (hi - x) / (hi - lo), strict=True)
        for suffix, distance in ((" min", a), (" max", b))
        if distance < 1e-4
    ]
    if usage is not None and 1 - finite.MAIN - usage < 1e-6:
        tags.append("moment")
    return tags


def settings(s: Any, old: REC, job: REC) -> tuple:
    """Override only the requested free coordinates in the constrained search box."""
    name = old["model"]
    fields = st.load(old["market"])[1][name]["fields"]
    box = np.array(old["bounds"], dtype=float)
    assert sorted(limits(fields, np.array(old["x"]), box, old["usage"])) == sorted(old["active"])
    y = finite.encode(name, old["x"])
    search = np.array(
        finite.domain(s, name, finite.MAIN) if name in (*finite.ACTIVE, "ExpOU") else box,
        dtype=float,
    )
    if "move" in job:
        j, side, bound = job["move"]
        box[side, j] = search[side, j] = bound
    free = np.ones(4, dtype=bool)
    if "epsilon" in job:
        assert name == "Quadratic"
        y[2] *= job["epsilon"] / y[3]
        y[3] = job["epsilon"]
        free[3] = False
        if "beta" in job:
            y[2] = job["beta"]
            free[2] = False
    assert np.all(y >= search[0] - 1e-12) and np.all(y <= search[1] + 1e-12)
    return fields, box, search, y, free


def run_stage(
    s: Any,
    name: str,
    y: np.ndarray,
    free: np.ndarray,
    search: np.ndarray,
    grid: tuple,
    cls: Any,
    rel: bool,
    polish: bool,
) -> REC:
    """Use the same loss in the main, transformed-coordinate and wing objectives."""
    n, order, width = grid
    obj = cls(s, name, n, order, width)
    if rel:
        obj.scale = 100 * np.sqrt(s.weights) / s.mid
    start = perf_counter()
    x0 = finite.decode(name, y)

    def residual(z: np.ndarray) -> np.ndarray:
        full = y.copy()
        full[free] = z
        x = finite.decode(name, full)
        if name in finite.ACTIVE:
            p = base.params(s, name, x)
            assert finite.usage(p, name) <= 1 - finite.MAIN + 1e-12
        rejected = obj.rejected
        value = obj(x)
        if obj.rejected > rejected:
            assert np.all(value == 1000.0)
        return value

    res = least_squares(
        fun=residual,
        x0=np.clip(y[free], *search[:, free]),
        bounds=tuple(search[:, free]),
        max_nfev=65 if polish else 66,
        **base.SOLVER,
    )
    y[free] = res.x
    x = finite.decode(name, y)
    norm = np.linalg.norm(res.fun)
    run = dict(
        stage="polish" if polish else "search",
        x0=x0,
        x=x,
        success=bool(res.success and norm < 100),
        degree=n,
        order=order,
        width=width,
        message=res.message,
        calls=obj.calls,
        rejected=obj.rejected,
        nfev=res.nfev,
        loss=norm,
        wall_s=perf_counter() - start,
        objective=cls.__name__,
    )
    if run["success"]:
        score = st.score(s, obj.evaluate(x))
        np.testing.assert_allclose(
            norm, score["relative_pct" if rel else "rmse_pp"], rtol=0, atol=1e-9
        )
        run.update(rmse_pp=score["rmse_pp"], relative_pct=score["relative_pct"])
    return run


def grids_for(s: Any, old: REC, p: Any, retry: int, last: REC) -> list[tuple[int, float]]:
    name = old["model"]
    if retry:
        return [
            (last["degree"] + inc, last["width"] * factor)
            for inc, factor in [(16, 1.05), (40, 1.23)]
        ]
    if last["width"] is not None:
        return old["grids"]
    return [(n, base.grid_for(p, name, n, f).width) for n, f in [(100, 1.05), (128, 1.23)]]


def law_moments(p: Any, name: str) -> list[float]:
    """Independent density integration. Scale at the mode for small GIG normalisers."""
    if name != "Quadratic":
        return st.law_moments(p, name)
    from scipy.integrate import quad

    v = p.beta**2 + p.volvol**2
    a, c = 2 * p.kappa1 * p.theta / v, 2 * p.kappa2 / v
    h = 2 * (p.kappa2 * p.theta - p.kappa1) / v - 1
    mode = np.arcsinh(h / (2 * np.sqrt(a * c))) + 0.5 * np.log(a / c)

    def integral(j: int) -> float:
        def scaled(u: float) -> float:
            return np.exp(
                (h + j) * u - a * np.exp(-mode) * np.expm1(-u) - c * np.exp(mode) * np.expm1(u)
            )

        return quad(
            scaled,
            -40.0 - mode,
            40.0 - mode,
            points=[-1.0, 0.0, 1.0],
            epsabs=1e-12,
            epsrel=1e-11,
            limit=300,
        )[0]

    norm = integral(0)
    return [np.exp(j * mode) * integral(j) / norm for j in (2, 4)]


def refit(job: REC) -> REC:
    """Make one attempt and, only on failure, one finer attempt. Retain both."""
    old = archive()[job["key"]]
    s = surface(old)
    name, market = old["model"], old["market"]
    fields, box, search, initial, free = settings(s, old, job)
    rel = job.get("relative", False)
    wing = is_wing(market, name)
    prior = old["runs"][-1]
    n, order, width = prior["degree"], prior["order"], prior["width"]
    stages = [finite.WingObjective if wing and name == "GARCH" else base.Objective]
    if wing and name != "GARCH":
        stages.append(st.TailObjective)
    attempts = []
    runs = []
    y = initial.copy()
    for retry in (0, 1):
        if retry:
            p = base.params(s, name, finite.decode(name, y))
            width = 1.1 * (width or base.grid_for(p, name, n).width)
            n += 16
        attempt = dict(retry=retry, degree=n, width=width, start=len(runs))
        attempts.append(attempt)
        try:
            for j, cls in enumerate(stages):
                run = run_stage(
                    s=s,
                    name=name,
                    y=y,
                    free=free,
                    search=search,
                    grid=(n, order, width),
                    cls=cls,
                    rel=rel,
                    polish=bool(j),
                )
                runs.append(run)
                if cls is base.Objective and len(stages) > 1 and run["calls"] == run["rejected"]:
                    # The ordinary contour can reject the archived far call at the
                    # start and every perturbation. Retain the start for the
                    # scheduled wing stage. No wing price has yet been tested.
                    attempt["prepass_rejected"] = True
                    y = initial.copy()
                    continue
                if not run["success"]:
                    raise ArithmeticError(run["message"])
            x = run["x"]
            p = base.params(s, name, x)
            base.factor_width(p)
            usage = finite.usage(p, name)
            assert usage is None or usage <= 1 - finite.MAIN + 1e-12
            assert np.all(x >= box[0] - 1e-12) and np.all(x <= box[1] + 1e-12)
            mean, second = finite.moments(p, name)
            assert np.isfinite(second) and second >= mean * mean > 0
            np.testing.assert_allclose(
                law_moments(p, name), [mean, second], rtol=1e-8, atol=1e-13
            )
            grids = grids_for(s, old, p, retry, run)
            test = st.verify(s=s, name=name, x=x, last=run, grids=grids, wing=wing)
            attempt.update({k: v for k, v in test.items() if k.endswith("gap_pp")})
            if test["max_gap_pp"] >= finite.TOL:
                raise ArithmeticError("IV gap at or above 0.005 pp")
            return dict(
                status="validated",
                market=market,
                model=name,
                date=old["date"],
                key=old["key"],
                x=x,
                old_x=old["x"],
                job=job,
                fields=fields,
                baseline={
                    k: old[k] for k in (*SCORES, "quotes", "inside", "unweighted_coverage_pct")
                },
                active=limits(fields, x, box, usage),
                parameters={k: v for k, v in asdict(p).items() if v is not None},
                physical=s.hist,
                bounds=box,
                usage=usage,
                mean_variance=mean,
                second_moment=second,
                attempts=attempts,
                runs=runs,
                source=s.hashes,
                fallback=False,
                **test,
            )
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            attempt.update(error=str(exc), trace=traceback.format_exc(limit=3))
            if not runs or not runs[-1]["success"]:
                y = initial.copy()
    return {
        **old,
        "job": job,
        "status": "archived_fallback",
        "old_x": old["x"],
        "fields": fields,
        "attempts": attempts,
        "runs": runs,
        "fallback": True,
        "attempted_bounds": box,
        "baseline": {k: old[k] for k in SCORES},
    }


def execute(jobs: list[REC], path: Path, workers: int) -> None:
    """Checkpoint completed tasks in the study directory, with input and code checks."""
    require_replay()
    source = {"relative.py": digest(Path(__file__))}
    if path != FITS:
        file = "bounds.py" if "relaxed" in path.name else "loadings.py"
        source[file] = digest(HERE / file)
    meta = dict(
        environment=pilot.environment(),
        inputs=provenance(),
        code=source,
        main_margin=finite.MAIN,
        solver=base.SOLVER,
        weighting="Market Black vega per expiry, four equal expiries",
        objective="relative_pct" if path == FITS else "rmse_pp",
    )
    out = pilot.read(path) if path.exists() else dict(**meta, fits={})
    assert all(out[k] == v for k, v in meta.items())
    fits = out["fits"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(refit, j): j["label"] for j in jobs if j["label"] not in fits}
        for future in as_completed(futures):
            label = futures[future]
            try:
                fits[label] = r = future.result()
            except Exception:
                print("Unfinished job", label, flush=True)
                raise
            saved(path, out)
            print(
                len(fits),
                label,
                r["status"],
                r["relative_pct"],
                r["rmse_pp"],
                "gap",
                r["max_gap_pp"],
                "attempts",
                len(r["attempts"]),
                flush=True,
            )
    assert set(fits) == {j["label"] for j in jobs}


def checked(path: Path, jobs: list[REC]) -> REC:
    require_replay()
    out = pilot.read(path)
    assert out["inputs"] == provenance()
    assert all(digest(HERE / k) == v for k, v in out["code"].items())
    assert set(out["fits"]) == {j["label"] for j in jobs}
    for job in jobs:
        r = out["fits"][job["label"]]
        old = archive()[job["key"]]
        assert r["job"] == job and r["physical"] == old["physical"]
        assert r["old_x"] == old["x"] and len(r["attempts"]) <= 2
        s = surface(old)
        if r["fallback"]:
            assert r["x"] == old["x"] and len(r["attempts"]) == 2
        else:
            assert r["status"] == "validated" and r["runs"][-1]["success"]
            _, box, _, _, _ = settings(s, old, job)
            np.testing.assert_array_equal(box, r["bounds"])
            if "epsilon" in job:
                assert r["x"][3] == job["epsilon"]
                if "beta" in job:
                    assert r["x"][2] == job["beta"]
        assert r["max_gap_pp"] < finite.TOL
        if r["fallback"]:
            assert r["iv"] == old["iv"] and r["prices"] == old["prices"]
            assert r["max_gap_pp"] == old["max_gap_pp"]
            print(
                "FALLBACK",
                job["label"],
                r["attempts"][-1]["error"],
                "attempt gaps",
                [a.get("max_gap_pp") for a in r["attempts"]],
                "retained gap",
                old["max_gap_pp"],
            )
        p = base.params(s, r["model"], r["x"])
        base.factor_width(p)
        u = finite.usage(p, r["model"])
        assert u is None or u <= 1 - finite.MAIN + 1e-12
        np.testing.assert_allclose(
            law_moments(p, r["model"]),
            [r["mean_variance"], r["second_moment"]],
            rtol=1e-8,
            atol=1e-13,
        )
        score = st.score(s, np.asarray(r["iv"]))
        np.testing.assert_allclose(
            [score[k] for k in SCORES], [r[k] for k in SCORES], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            st.independent(s, r["prices"], r["iv"]),
            [*(r[k] for k in SCORES), r["inside"]],
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            100 * np.max(abs(np.array(r["iv"]) - r["reference_iv"])),
            r["reference_gap_pp"],
            atol=1e-10,
            rtol=0,
        )
    return out["fits"]


def row(b: REC, r: REC) -> REC:
    values = dict(
        surface=b["market"],
        date=b["date"],
        model=st.TITLE[b["model"]],
        fallback=r.get("fallback", False),
        max_gap_pp=r["max_gap_pp"],
        attempts=len(r.get("attempts", [])),
    )
    fields = st.load(b["market"])[1][b["model"]]["fields"]
    for prefix, rec in (("old_", b), ("new_", r)):
        values.update({prefix + k: rec[k] for k in SCORES})
        values[prefix + "active"] = ", ".join(rec["active"])
        values.update({prefix + k: v for k, v in zip(fields, rec["x"], strict=True)})
    return values


def table(df: pd.DataFrame, filename: str, check: bool) -> None:
    path = HERE / filename
    if not check:
        df.to_csv(path, index=False)
    pd.testing.assert_frame_equal(
        pd.read_csv(path).fillna(""), df.fillna(""), check_dtype=False, atol=1e-10, rtol=1e-12
    )


def report(check: bool) -> None:
    rows = []
    fits = checked(FITS, relative_jobs())
    for key in KEYS:
        rec = row(archive()[key], fits[key])
        rec["K2_eligible"] = not rec["fallback"]
        rec["K2_relative"] = rec["new_relative_pct"] <= rec["old_relative_pct"] + 1e-5
        rec["K2_absolute"] = rec["new_rmse_pp"] >= rec["old_rmse_pp"] - 1e-5
        if rec["fallback"]:
            rec["K2_relative"] = rec["K2_absolute"] = None
        rows.append(rec)
    frame = pd.DataFrame(rows)
    grouping = frame.groupby("model")
    means = grouping[
        ["old_rmse_pp", "new_relative_pct", "old_coverage_pct", "new_coverage_pct"]
    ].mean()
    for metric in ("old_rmse_pp", "new_relative_pct"):
        means[metric + "_rank"] = means[metric].rank(method="min").astype(int)
    means["fallback_count"] = grouping.fallback.sum()
    means = means.sort_values("new_relative_pct").reset_index()
    table(frame, "relative_surface_metrics.csv", check)
    table(means, "ranking_by_optimised_score.csv", check)
    print(means.to_string(index=False))
    for m in st.MARKETS:
        sl = frame[frame.surface == m].set_index("model")
        print(
            m,
            *(
                sl.loc["Quadratic LogSV", k] - sl.loc["Heston", k]
                for k in ("old_rmse_pp", "new_relative_pct")
            ),
        )
    wanted = {"Heston", "Signed Gaussian", "Quadratic LogSV"}
    for col in ("old_rmse_pp", "new_relative_pct"):
        order = means.sort_values(col).model.tolist()
        print("C1", col, order, "top three", set(order[:3]) == wanted)
    print(
        "K2",
        len(frame) - int(frame.fallback.sum()),
        "new fits,",
        int(frame.fallback.sum()),
        "archived fallbacks excluded",
    )
    issues = frame[frame.K2_eligible & ~(frame.K2_relative.eq(True) & frame.K2_absolute.eq(True))]
    if not issues.empty:
        print(issues.to_string(index=False))
        raise ArithmeticError("K2 exceptions above")
    if frame.fallback.any():
        print("K5 retained vectors validated. Relative ranking includes flagged archived rows.")


def relative_jobs() -> list[REC]:
    return [build_job(k, relative=True) for k in KEYS]


class Locals(Enum):
    REPLAY = auto()
    RUN = auto()
    CHECK = auto()


def parse(replay_allowed: bool = False) -> tuple[Locals, int]:
    cli = argparse.ArgumentParser()
    options = cli.add_mutually_exclusive_group(required=True)
    if replay_allowed:
        options.add_argument("--replay", dest="stage", action="store_const", const=Locals.REPLAY)
    options.add_argument("--run", dest="stage", action="store_const", const=Locals.RUN)
    options.add_argument("--check", dest="stage", action="store_const", const=Locals.CHECK)
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    return args.stage, args.workers


def run_local(local: Locals = Locals.CHECK, workers: int = 10) -> None:
    if local == Locals.REPLAY:
        replay(workers)
    else:
        if local == Locals.RUN:
            execute(relative_jobs(), FITS, workers)
        report(local == Locals.CHECK)


if __name__ == "__main__":
    run_local(*parse(replay_allowed=True))
