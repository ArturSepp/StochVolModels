"""W2. Classify archived constraints and isolate one box relaxation per fit."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import relative as rel
from .relative import HERE, REC, Locals, st

FITS = HERE / "relaxed_fits.json"
MOVES = {
    ("ThreeHalves", "rho max"): (0.8, 0.98),
    ("ThreeHalves", "target_vol max"): (1.0, 5.0),
    ("Heston", "volvol max"): (5.0, 10.0),
    ("ExpOU", "volvol min"): (0.2, 0.05),
}


def category(name: str, limit: str) -> str:
    if limit == "moment":
        return "moment"
    if (name == "Linear" and limit == "beta max") or (
        name in ("ExpOU", "GARCH") and limit == "rho max"
    ):
        return "martingale"
    if limit == "rho min":
        return "correlation"
    return "box"


def classify() -> tuple[pd.DataFrame, list[REC]]:
    rows, jobs = [], []
    for key, b in rel.archive().items():
        name, market = b["model"], b["market"]
        fields = st.load(market)[1][name]["fields"]
        for limit in b["active"]:
            kind = category(name, limit)
            rec = {"surface": market, "model": st.TITLE[name], "limit": limit, "class": kind}
            if limit == "moment":
                rec.update(value=b["usage"], boundary=1 - rel.finite.MAIN)
            else:
                field, side = limit.split()
                j, ix = fields.index(field), int(side == "max")
                bound = b["bounds"][ix][j]
                rec.update(value=b["x"][j], boundary=bound)
                if kind == "box":
                    start, new = (
                        (0.01, 0.001)
                        if limit in ("target_vol min", "theta min")
                        else MOVES[name, limit]
                    )
                    assert bound == start
                    jobs.append(rel.build_job(key, move=[j, ix, new], limit=limit))
                    rec["relaxed_boundary"] = new
                else:
                    assert bound == (0.0 if kind == "martingale" else -0.98)
            rows.append(rec)
    assert len({j["key"] for j in jobs}) == len(jobs)
    return pd.DataFrame(rows), jobs


def report(check: bool, limits: pd.DataFrame, jobs: list[REC]) -> None:
    old = rel.archive()
    updates = rel.checked(FITS, jobs)
    changes = {j["key"]: j for j in jobs}
    records = []
    for key, b in old.items():
        r = updates.get(key, b)
        change = changes.get(key)
        moved = change["limit"] if change else ""
        again = bool(change and not r.get("fallback") and moved in r["active"])
        rec = rel.row(b, r)
        for prefix, fit in (("old_", b), ("new_", r)):
            rms = np.sqrt(fit["mean_variance"])
            if fit["model"] == "ThreeHalves":
                params = fit["parameters"]
                np.testing.assert_allclose(
                    rms,
                    np.sqrt(params["a"] / (params["c"] + 0.5 * params["volvol"] ** 2)),
                    rtol=1e-12,
                )
            rec[prefix + "stationary_rms_vol"] = rms
        scores = {m: old[f"{b['market']}/{m}"]["rmse_pp"] for m in st.MODELS}
        old_rank = 1 + sum(v < b["rmse_pp"] for v in scores.values())
        scores[b["model"]] = r["rmse_pp"]
        rank = 1 + sum(v < r["rmse_pp"] for v in scores.values())
        diff = r["rmse_pp"] - b["rmse_pp"]
        rec.update(
            relaxed=bool(change),
            limit=moved,
            new_limit=change["move"][2] if change else None,
            delta_pp=diff,
            old_rank=old_rank,
            isolated_rank=rank,
            moved_limit_active=again if change and not rec["fallback"] else None,
            interior=not r["active"] if not rec["fallback"] else None,
            material=(abs(diff) > 0.01 or rank != old_rank) if not rec["fallback"] else None,
            K3_eligible=bool(change) and not rec["fallback"],
            K3=diff <= 1e-5 if change and not rec["fallback"] else None,
        )
        records.append(rec)
    df = pd.DataFrame(records)
    df["joint_rank"] = df.groupby("surface").new_rmse_pp.rank(method="min").astype(int)
    mean = df.groupby("model")[["old_rmse_pp", "new_rmse_pp"]].mean()
    for prefix in ("old", "new"):
        mean[prefix + "_rank"] = mean[prefix + "_rmse_pp"].rank(method="min").astype(int)
    mean["fallback_count"] = df.groupby("model").fallback.sum()
    mean = mean.sort_values("new_rmse_pp").reset_index()
    rel.table(limits, "active_limits.csv", check)
    rel.table(df, "relaxation_table.csv", check)
    rel.table(mean, "ranking_relaxed.csv", check)
    print(
        limits["class"].value_counts(),
        "affected fits",
        sum(bool(v["active"]) for v in old.values()),
    )
    print(
        df.loc[
            df.relaxed,
            [
                "surface",
                "model",
                "delta_pp",
                "old_rank",
                "isolated_rank",
                "new_active",
                "K3",
                "fallback",
            ],
        ].to_string(index=False)
    )
    print(mean.to_string(index=False))
    assert len(limits) == 37 and len(jobs) == 15 and len(df) == 42
    print("K3 eligible", df.K3_eligible.sum(), "of", len(jobs))
    if df.fallback.any():
        print(
            "Incomplete sensitivity. Retained archived rows",
            df.loc[df.fallback, ["surface", "model", "limit"]].to_string(index=False),
        )
    if not df.loc[df.K3_eligible, "K3"].all():
        raise ArithmeticError("K3 exceptions above")


def run_local(local: Locals = Locals.CHECK, workers: int = 10) -> None:
    rel.require_replay()
    limits, jobs = classify()
    if local == Locals.RUN:
        rel.execute(jobs, FITS, workers)
    report(local == Locals.CHECK, limits, jobs)


if __name__ == "__main__":
    run_local(*rel.parse())
