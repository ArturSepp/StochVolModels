"""Test start-up sensitivity and identify the source of the VIX gain without changing the panel."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd

from . import profile
from .fit import HERE, NAME, check, h, hf, read, write, core, coordinate, cases
from .profile import DT, WARM, native, path, histories, optimise


def loss_components(o, r, arrays, dates):
    """Daily differences at the higher historical level, using actual one-step VIX predictions."""
    frame = pd.DataFrame(index=dates[WARM:])
    frame.index.name = "session"
    frame["previous_vix"] = 100 * np.exp(arrays[2][WARM - 1 : -1])
    frame["vix"] = 100 * np.exp(arrays[2][WARM:])
    for name, rec in [("base", o), ("test", r)]:
        p = rec["parameters"]
        states = path(native(rec), coordinate(rec)[0], arrays)
        y = states[WARM - 1 : -1, 0, None] + np.sqrt(states[WARM - 1 : -1, 1, None]) * hf.Z
        z = arrays[0][WARM:, None]
        rv = arrays[1][WARM:, None]
        variance = np.exp(y)
        mu = y + (p["a"] - (p["c"] + 0.5 * p["nu"] ** 2) * variance) * DT + p["nu"] * p["rho"] * z
        lr = np.log(hf.W) - 0.5 * (y + z * z / (DT * variance))
        lr -= np.where(
            np.isfinite(rv),
            0.5 * ((rv - np.log(DT) - y - p["log_RV_offset"]) / p["log_RV_noise"]) ** 2,
            0.0,
        )
        wt = np.exp(lr - lr.max(axis=1, keepdims=True))
        wt /= wt.sum(axis=1, keepdims=True)
        m = (wt * mu).sum(axis=1, keepdims=True)
        v = (wt * ((mu - m) ** 2 + DT * p["nu"] ** 2 * (1 - p["rho"] ** 2) * variance)).sum(
            axis=1, keepdims=True
        )
        mapped = np.interp(m + np.sqrt(v) * hf.Z, *hf.three_halves_map(p, 301))
        prediction = (hf.W * mapped).sum(axis=1)
        vy = p["log_VIX_noise"] ** 2 + (hf.W * (mapped - prediction[:, None]) ** 2).sum(axis=1)
        err = arrays[2][WARM:] - prediction
        ll = -0.5 * (np.log(2 * np.pi * vy) + (err**2) / vy)
        np.testing.assert_allclose(ll, states[WARM:, 4], atol=1e-9, rtol=0)
        frame[name + "_pred"] = 100 * np.exp(prediction)
        frame[name + "_innovation"] = err
        frame[name + "_log_variance"] = vy
        frame[name + "_vix_score"] = ll
        frame[name + "_score"] = states[WARM:, 2:].sum(axis=1)
    frame["vix_gain"] = frame.test_vix_score - frame.base_vix_score
    frame["total_gain"] = frame.test_score - frame.base_score
    frame["change_pred"] = frame.test_pred - frame.base_pred
    frame["vix_gain_mean_only"] = (
        -0.5 * (frame.test_innovation**2 - frame.base_innovation**2) / frame.base_log_variance
    )
    return frame


def one(row):
    label, case, sample = row
    _, full, median, _, dates = sample
    arrays = tuple(a[:-1] for a in full)
    old_file = h.old.output(case, NAME)
    hist = histories(case)
    first = hist[0.75]
    check(core.digest(old_file) == first["baseline_sha256"], "Pre-warm archive")
    before = read(old_file)
    old = path(native(before), coordinate(before)[0], arrays)[:, 2:].sum(axis=1)
    np.testing.assert_allclose(old.mean(), before["mean_score"], atol=1e-10, rtol=0)
    reference = path(native(before), median, arrays)[:, 2:].sum(axis=1)
    # The 21-session filter estimate remains the comparator. Score every observation
    # only here to test what happens when the prior is held independent of c.
    fit = optimise([native(before), native(hist[5.0])], first, arrays, median)
    out = []
    for cap, r in hist.items():
        current = path(native(r), coordinate(r)[0], arrays)[:, 2:].sum(axis=1)
        common = path(native(r), median, arrays)[:, 2:].sum(axis=1)
        diff = current - old
        np.testing.assert_allclose(current[:WARM].sum(), r["warmup_score_sum"], atol=1e-9, rtol=0)
        out.append(
            dict(
                market=label,
                cap=cap,
                legacy_level=coordinate(before)[0],
                legacy_c=before["parameters"]["c"],
                day_one=diff[0],
                first21=diff[:WARM].sum(),
                after21=diff[WARM:].sum(),
                total=diff.sum(),
                common_prior_total_gain=(common - reference).sum(),
                common_prior_day_one=common[0] - reference[0],
                common_prior_full_fit_c=fit[0]["native"][0],
                common_prior_full_fit_c_2=fit[1]["native"][0],
                common_prior_full_fit_a=fit[0]["native"][1],
            )
        )
    return out, fit


def run_local():
    markets = cases()
    samples = h.old.samples(markets)
    frame = loss_components(
        *[histories(markets["SPXW"])[cap] for cap in (0.75, 2.5)],
        tuple(a[:-1] for a in samples["SPXW"][1]),
        samples["SPXW"][-1],
    )
    frame.to_csv(HERE / "spxw_innovations.csv")
    for threshold, group in frame.groupby(frame.previous_vix >= 30):
        print(
            "Previous VIX 30 or more",
            threshold,
            len(group),
            "means",
            group[["change_pred", "base_innovation", "test_innovation"]].mean().to_dict(),
            "scores",
            group[["total_gain", "vix_gain", "vix_gain_mean_only"]].sum().to_dict(),
            flush=True,
        )
    items = [(label, case, samples[label]) for label, case in markets.items()]
    with patch.object(profile, "WARM", 0), ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, items))
    df = pd.DataFrame([r for rows, _ in results for r in rows])
    print(df[df.cap == 2.5].round(5).to_string(index=False))
    df.to_csv(HERE / "initialisation.csv", index=False)
    write(HERE / "common_prior_runs.json", {rows[0]["market"]: fit for rows, fit in results})
    write(
        HERE / "prior_record.json",
        dict(
            inputs=hf.digests(
                [
                    Path(__file__),
                    Path(profile.__file__),
                    HERE / "profile_record.json",
                    *[h.old.output(c, NAME) for c in markets.values()],
                ]
            ),
            outputs=hf.digests(
                [
                    HERE / name
                    for name in (
                        "common_prior_runs.json",
                        "spxw_innovations.csv",
                        "initialisation.csv",
                    )
                ]
            ),
        ),
    )


if __name__ == "__main__":
    run_local()
