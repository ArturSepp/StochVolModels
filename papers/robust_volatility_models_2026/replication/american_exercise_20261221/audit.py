"""Independently check the accepted W1 controls, calibration records and free-speed experiment."""

from __future__ import annotations
import argparse
from unittest.mock import patch
import numpy as np
import pandas as pd
from .calibrate import (
    BASE,
    OLD_FREE,
    HERE,
    OUT,
    FUNDS,
    WORK,
    core,
    study,
    dc,
    spx,
    free,
    require,
    signature,
    SECTIONS,
    SIX,
)
from .exhibits import csv, PANEL


def controls():
    z = csv(HERE / "skews.csv")
    s = csv(HERE / "spots.csv")
    fail = s.loc[~s.K2]
    require(
        fail.market.tolist() == ["TLT 2023-12-29"]
        and s.median_vs_close_pct.abs().max() <= 0.3
        and abs(fail.range_pct.iloc[0] - 0.214223) < 1.0e-6,
        "Unexpected K2 exception",
    )
    k3 = csv(HERE / "k3_diagnostics.csv")
    test = k3.loc[k3.date.eq("2024-03-28") & k3.expiry.eq("2024-04-26")].iloc[0]
    require(round(test.spx_fd, 3) == round(test.spx_crr, 3) == 2.817, "K3 triangulation")
    which = z.market.eq("GLD 2024-03-28") & z.new_expiry.eq("2024-04-26")
    require(which.sum() == 1 and z.loc[which, "control_pp"].item() == 2.37, "Original control")
    z["accepted_control_pp"] = z.control_pp.mask(which, 2.817)
    z["accepted_gap_pp"] = z.new_skew_pp - z.accepted_control_pp
    z["accepted_residual_pp"] = z.spx_old_grid_mid_pp - z.accepted_control_pp
    z["accepted_within_03"] = (
        z.accepted_gap_pp.abs().le(0.3).astype("boolean").mask(z.asset.ne("GLD"))
    )
    z["control_note"] = np.select(
        [which, z.accepted_gap_pp.abs().gt(0.3), z.asset.eq("GLD")],
        ["verified SPX rate control", "strike reselection", "as submitted"],
        default="",
    )
    require(
        z.accepted_within_03.sum() == 34
        and set(z.loc[z.accepted_gap_pp.abs().gt(0.3), "date"]) == {"2022-06-30", "2023-03-31"},
        "K3 exceptions",
    )
    require(z.accepted_residual_pp.abs().max() <= 0.3, "Unexplained residual")
    s["accepted_exception"] = ~s.K2
    s["decision"] = np.where(s.K2, "pass", "accepted by author")
    for file, data in (("skews", z), ("spots", s)):
        original = HERE / (file + ".csv")
        archived = HERE / (file + "_w1.csv")
        if not archived.exists():
            archived.write_bytes(original.read_bytes())
        data.to_csv(original, index=False)
        raw = csv(archived)
        pd.testing.assert_frame_equal(raw, csv(original)[raw.columns], check_exact=True)
    print(
        "Confirmed TLT exception and verified GLD control. 34 in tolerance plus two strike changes.",
        flush=True,
    )


def same_score(s, r):
    iv = np.asarray(r["iv"])
    reference = np.asarray(r["reference_iv"])
    require(
        np.isfinite(iv).all()
        and (iv > 0).all()
        and np.isfinite(reference).all()
        and (reference > 0).all(),
        "IV",
    )
    scores = study.score(s, iv)
    for key, val in scores.items():
        np.testing.assert_allclose(val, r[key], atol=1e-9, rtol=0, err_msg=key)
    err = float(100 * np.max(abs(iv - reference)))
    require(abs(err - r["reference_gap_pp"]) < 1e-10 and err <= 0.005, r["market"])
    return err


def regular(s, sec, r, prior):
    key = r["market"] + "/" + r["model"]
    require(r["status"] == "validated" and r.get("shape", True), key)
    require(
        r["history_end"] < r["date"]
        and r["panel_history_sha256"]
        == core.digest(dc.historical(r["asset"], r["date"], r["model"])),
        key,
    )
    for attr in (
        "bounds",
        "physical",
        "anchor",
        "impose_feller",
        "own_speed",
        "history_parameters",
        "panel_history_sha256",
    ):
        require(r[attr] == prior[attr], (key, attr))
    require(r["method"] == ("Analytical" if r["model"] in study.independent.EXACT else "PDE"), key)
    if r["model"] == "Heston":
        require(bool(r["impose_feller"]) == (sec == "fits"), key)
    if r["model"] == dc.NAME:
        dc.validate3(r)
        with (
            patch.object(core, "parameters", spx.parameters),
            patch.object(core, "fields", lambda _: spx.Q_FIELDS),
        ):
            chk = study.restrictions(r, np.array(r["x"]))
        require(r["stationary"]["alpha"] >= 2.01 - 1e-12 and r["margin"] == 0.01, key)
    else:
        chk = study.restrictions(r, np.array(r["x"]))
    require(chk["parameters"] == r["parameters"], key)
    attempts = r["attempts"]
    require(
        len(attempts[-1]["runs"]) == 2
        and attempts[-1]["runs"][attempts[-1]["winner"] - 1]["success"],
        key,
    )
    np.testing.assert_allclose(
        [a["initial"] for a in attempts[0]["runs"]],
        [a["initial"] for a in prior["attempts"][0]["runs"]],
        atol=1e-11,
        rtol=1e-11,
    )
    require(r["order"] in (44, 52) and attempts[0]["order"] == 44, key)
    gap = float(100 * np.max(abs(np.array(r["iv"]) - r["iv_finer"])))
    require(abs(gap - r["grid_gap_pp"]) < 1e-10 and gap <= 0.005, key)
    return gap, True, len(attempts)


def validate(test=False):
    directory = BASE if test else OUT
    source = PANEL if test else HERE
    base = core.read(BASE / "fits.json")
    before = core.read(OLD_FREE / "fits.json")["fits"]
    data = core.read(directory / "fits.json")
    six = before if test else core.read(OUT / "unrestricted_quadratic.json")["fits"]
    require(
        core.digest(BASE / "historical.csv") == core.digest(directory / "historical.csv"),
        "Historical estimates",
    )
    require(
        data["solver"] == base["solver"] == core.SOLVER
        and study.CAP == 0.9999
        and data["margin"] == study.MARGIN == 0.0001,
        "Settings",
    )
    if not test:
        require(data["inputs"] == signature() == core.read(WORK / "source.json"), "Inputs changed")
    design = core.read(source / "design.json")
    rows = []
    for sec, n in zip((*SECTIONS, SIX), (266, 38, 19, 38), strict=True):
        group = six if sec == SIX else data[sec]
        orig = before if sec == SIX else base[sec]
        require(len(group) == n and set(group) == set(orig), sec)
        for key, r in group.items():
            m = r["market"]
            try:
                new = m in FUNDS and not test
                if not new:
                    require(orig[key] == r, key)
                s = core.surface(source, m)
                require(
                    len(s.selected) == r["quotes"] == sum(design[m]["counts"])
                    and s.selected.delta.abs().min() > 0.05
                    and s.selected.weight.min() > 0,
                    key,
                )
                np.testing.assert_allclose(
                    s.selected.groupby("ttm").weight.sum(), 0.25, atol=1.0e-13, rtol=0
                )
                ref = same_score(s, r)
                if sec == SIX:
                    fixed = data["fits"][key]
                    prior = dict(base["fits"][key], quotes=r["quotes"])
                    with patch.object(study, "HERE", source):
                        free.validate(prior, r)
                    np.testing.assert_allclose(
                        r["fixed_x"], free.extend(fixed, fixed["x"]), atol=1.0e-11, rtol=0.0
                    )
                    require(
                        r["shape"]
                        and r["m_C"] >= -1e-11
                        and r["x"][3] - max(r["x"][4], 0) >= free.MARGIN - 1e-11
                        and r["fixed_rmse_pp"] == fixed["rmse_pp"]
                        and len(r["runs"]) == 2,
                        key,
                    )
                    if new:
                        require(r["contracts"] == s.selected.contract.astype(str).tolist(), key)
                    gap, converged, attempts = None, r["converged"], 1
                else:
                    if new:
                        require(
                            r["skew_class"] == design[m]["skew_class"]
                            and r["skew_pp"] == design[m]["skew_pp"],
                            key,
                        )
                    gap, converged, attempts = regular(s, sec, r, orig[key])
                rows.append(
                    dict(
                        section=sec,
                        market=m,
                        asset=r["asset"],
                        model=r["model"],
                        date=r["date"],
                        recalibrated=new,
                        contracts=r["quotes"],
                        old_rmse_pp=orig[key]["rmse_pp"],
                        rmse_pp=r["rmse_pp"],
                        delta_pp=r["rmse_pp"] - orig[key]["rmse_pp"],
                        reference_gap_pp=ref,
                        grid_gap_pp=gap,
                        converged=converged,
                        attempts=attempts,
                        limits=" ".join(r["active_limits"] or []),
                    )
                )
            except Exception:
                print("Inspect", sec, key, flush=True)
                raise
    frame = pd.DataFrame(rows)
    summary = frame.groupby(["section", "recalibrated"]).agg(
        fits=("market", "size"),
        contracts=("contracts", "sum"),
        max_gap=("reference_gap_pp", "max"),
        max_grid=("grid_gap_pp", "max"),
        converged=("converged", "sum"),
    )
    print(summary.to_string(), flush=True)
    if not test:
        require(frame.recalibrated.sum() == 181 and len(frame) == 361, "Counts")
        frame.to_csv(OUT / "validation_summary.csv", index=False)
        summary.to_csv(OUT / "validation_by_group.csv")
        signed = dc.sim.hashes(
            [
                OUT / "fits.json",
                OUT / "historical.csv",
                OUT / "unrestricted_quadratic.json",
                OUT / "validation_summary.csv",
                OUT / "validation_by_group.csv",
            ]
        )
        free.write(
            OUT / "panel_record.json",
            dict(
                inputs=signature(),
                outputs=signed,
                passed=True,
                max_gap=frame.reference_gap_pp.max(),
                converged=int(frame.converged.sum()),
                cases=len(frame),
            ),
        )
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.controls:
        controls()
    else:
        validate(args.baseline)
