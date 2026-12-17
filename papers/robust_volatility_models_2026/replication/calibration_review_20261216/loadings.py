"""W3. Profile the two quadratic LogSV diffusion loadings at fixed historical speeds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import relative as rel
from .relative import HERE, REC, Locals, st

FITS = HERE / "profile_fits.json"
MULTIPLIERS = (1.0, 1.5, 2.0, 3.0)


def jobs() -> list[REC]:
    records = []
    for m in st.MARKETS:
        key = m + "/Quadratic"
        h = rel.archive()[key]["physical"]
        for mult in MULTIPLIERS:
            records.append(
                rel.build_job(
                    key,
                    label=f"{m}/{mult:g}",
                    multiplier=mult,
                    epsilon=mult * h["epsilon"],
                )
            )
        records.append(
            rel.build_job(
                key,
                label=m + "/both",
                multiplier=1.0,
                beta=h["beta"],
                epsilon=h["epsilon"],
            )
        )
    return records


def compare(b: REC) -> REC:
    h, p = b["physical"], b["parameters"]
    return dict(
        surface=b["market"],
        date=b["date"],
        beta_P=h["beta"],
        epsilon_P=h["epsilon"],
        beta_fit=p["beta"],
        volvol_fit=p["volvol"],
        beta_ratio=p["beta"] / h["beta"] if h["beta"] else None,
        epsilon_ratio=p["volvol"] / h["epsilon"],
        correlation_P=h["beta"] / np.hypot(h["beta"], h["epsilon"]),
        correlation_fit=p["beta"] / np.hypot(p["beta"], p["volvol"]),
        sign_flip=h["beta"] * p["beta"] < 0,
        small_beta_denominator=abs(h["beta"]) < 0.05,
    )


def point(b: REC, r: REC, kind: str, multiplier: float) -> REC:
    s = rel.surface(b)
    rec = dict(
        surface=b["market"],
        date=b["date"],
        point=kind,
        m=multiplier,
        fallback=r.get("fallback", False),
        max_gap_pp=r["max_gap_pp"],
        attempts=len(r.get("attempts", [])),
        active=", ".join(r["active"]),
    )
    rec.update({k: r["parameters"][k] for k in ("sigma0", "theta", "beta", "volvol")})
    rec.update({k: r[k] for k in rel.SCORES})
    rec["delta_pp"] = r["rmse_pp"] - b["rmse_pp"]
    rec["delta_pct"] = 100 * rec["delta_pp"] / b["rmse_pp"]
    mse = []
    for i, g in enumerate(s.groups, start=1):
        j = g.index.to_numpy()
        mse.append(1e4 * np.average((np.array(r["iv"])[j] - s.mid[j]) ** 2, weights=s.weights[j]))
        rec[f"expiry_{i}_days"] = 365 * s.chain.ttms[i - 1]
        rec[f"expiry_{i}_pp"] = np.sqrt(mse[-1])
    np.testing.assert_allclose(np.mean(mse), r["rmse_pp"] ** 2, rtol=0, atol=1e-11)
    rec["K4_free"] = rec["delta_pp"] >= -1e-5
    rec["status"] = r["status"] if kind != "free" else "archived_free"
    if rec["fallback"]:
        # Keep the validated free vector only in the JSON. It is not a profile point.
        rec["retained_free_rmse_pp"] = r["rmse_pp"]
        rec["retained_free_gap_pp"] = rec["max_gap_pp"]
        rec["failure"] = " / ".join(a["error"] for a in r["attempts"])
        for field in (
            "sigma0",
            "theta",
            "beta",
            "volvol",
            *rel.SCORES,
            "delta_pp",
            "delta_pct",
            "max_gap_pp",
            *(f"expiry_{i}_pp" for i in range(1, 5)),
        ):
            rec[field] = np.nan
        rec["active"] = ""
        rec["K4_free"] = None
    return rec


def plot(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink = "#153448"
    colors = [ink, "#086F66", "#BA5625", "#6659A0", "#357DA1"]
    keys = ["rmse_pp", *(f"expiry_{i}_pp" for i in range(1, 5))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(
        left=0.068, right=0.979, top=0.811, bottom=0.169, wspace=0.22, hspace=0.46
    )
    for ax, market in zip(axes.flat, st.MARKETS, strict=True):
        g = df[df.surface == market]
        free = g[g.point == "free"].iloc[0]
        both = g[g.point == "historical"].iloc[0]
        prof = g[g.point == "fixed epsilon"].sort_values("m")
        ax.set_title(
            market + "    " + free.date,
            loc="left",
            fontsize=12,
            pad=9,
            color=ink,
            fontweight="bold",
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE6EB", lw=0.8)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#BFCCD2")
        ax.tick_params(colors="#37556A", length=0, pad=6)
        ax.set_xticks([1, 1.5, 2, 3] + ([4] if free.m > 3.75 else []))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.axvline(free.m, color="#ACBFC6", ls="--", lw=1)
        for i, (key, color) in enumerate(zip(keys, colors, strict=True)):
            ax.plot(
                prof.m,
                prof[key].mask(prof.fallback),
                color=color,
                lw=2.6 if not i else 1.5,
                marker="o",
                ms=5 if not i else 3.7,
                zorder=6 if not i else 3,
            )
            ax.scatter(
                [free.m],
                [free[key]],
                marker="D",
                color=color,
                edgecolor="white",
                s=70 if not i else 40,
                linewidth=0.8,
                zorder=8 if not i else 7,
            )
            if not both.fallback:
                ax.scatter(
                    [1.0],
                    [both[key]],
                    marker="x",
                    color=color,
                    linewidth=1.7,
                    s=66 if not i else 35,
                    zorder=9,
                )
        ax.margins(x=0.08, y=0.12)
        ax.set_ylim(bottom=0)
        missing = prof.loc[prof.fallback, "m"].tolist()
        if missing:
            ax.text(
                0.49,
                0.77,
                "Failed validation at\n" + "m = " + ", ".join(f"{m:g}" for m in missing),
                transform=ax.transAxes,
                va="center",
                ha="center",
                color="#6C4132",
                fontsize=10,
                linespacing=1.45,
                bbox=dict(facecolor="#FFF4EF", edgecolor="none", pad=5),
            )
        ax.text(
            0.99,
            1.028,
            f"Free m = {free.m:.2f}",
            transform=ax.transAxes,
            va="bottom",
            ha="right",
            color="#37556A",
            fontsize=10,
        )
    fig.text(
        0.043,
        0.936,
        "Quadratic LogSV    /    Cost of restricting the diffusion loadings",
        color=ink,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.044,
        0.89,
        "Vega-weighted IV RMSE in volatility points. Each slice has unit weight "
        "when scored separately. Expiries run from shortest to longest.",
        color=ink,
        fontsize=12,
    )
    handles = [
        Line2D([], [], color=c, marker="o", lw=2, label=l)
        for c, l in zip(
            colors, ["Joint", "Expiry 1", "Expiry 2", "Expiry 3", "Expiry 4"], strict=True
        )
    ]
    handles.extend(
        [
            Line2D([], [], ls="", marker="D", color=ink, label="Free fit"),
            Line2D([], [], ls="", marker="x", color=ink, markersize=9, label="Both historical"),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.05),
        ncol=7,
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.5,
        0.109,
        "Orthogonal loading as a multiple of its historical estimate",
        ha="center",
        color=ink,
        fontsize=12,
    )
    fig.text(
        0.5,
        0.026,
        "Circles re-fit leverage at fixed multiples. Diamonds mark the archived "
        "fit. Crosses fix both loadings. The vertical scales vary by surface.",
        ha="center",
        color="#37556A",
        fontsize=10.5,
    )
    fig.savefig(HERE / "loading_profile.png", dpi=165)
    plt.close(fig)


def report(check: bool) -> None:
    fits = rel.checked(FITS, jobs())
    records, pairs = [], []
    failed = False
    for market in st.MARKETS:
        b = rel.archive()[market + "/Quadratic"]
        pairs.append(compare(b))
        free = point(b, b, "free", pairs[-1]["epsilon_ratio"])
        both = point(b, fits[market + "/both"], "historical", 1.0)
        prof = [point(b, fits[f"{market}/{m:g}"], "fixed epsilon", m) for m in MULTIPLIERS]
        both["K4_both"] = (
            None
            if both["fallback"] or prof[0]["fallback"]
            else both["rmse_pp"] >= prof[0]["rmse_pp"]
        )
        records.extend([free, *prof, both])
        passing = [v["m"] for v in prof if v["delta_pct"] <= 10 and not v["fallback"]]
        diffs = [prof[0][f"expiry_{i}_pp"] - free[f"expiry_{i}_pp"] for i in range(1, 5)]
        print(
            market,
            "Q4",
            min(passing, default=None),
            "Q5",
            (None if prof[0]["fallback"] else np.argmax(diffs) + 1),
            max(diffs),
            "Q6",
            [v["theta"] for v in [free, *prof, both]],
            "Q7",
            both["delta_pp"],
            both["delta_pct"],
            "both check",
            both["K4_both"],
        )
        failed |= both["K4_both"] is False
    df = pd.DataFrame(records)
    assert len(df) == 36 and len(pairs) == 6
    rel.table(pd.DataFrame(pairs), "loadings.csv", check)
    rel.table(df, "loading_profile.csv", check)
    if not check:
        plot(df)
    assert (HERE / "loading_profile.png").stat().st_size > 10000
    assert df.loc[df.fallback, "rmse_pp"].isna().all()
    assert df.loc[~df.fallback, "rmse_pp"].notna().all()
    assert df.loc[df.fallback, "K4_free"].isna().all()
    print(
        "K4 available tests vs free",
        len(df.loc[(df.point != "free") & ~df.fallback]),
        "both vs m=1",
        df.K4_both.count(),
    )
    if df.fallback.any():
        print(
            "K4 incomplete. Missing constrained fits",
            df.loc[df.fallback, ["surface", "m", "point", "failure"]].to_string(index=False),
        )
    if failed or not df.loc[~df.fallback, "K4_free"].all():
        print(df.loc[df.K4_free.eq(False)].to_string(index=False))
        raise ArithmeticError("K4 inequality exceptions above")


def run_local(local: Locals = Locals.CHECK, workers: int = 10) -> None:
    if local == Locals.RUN:
        rel.execute(jobs(), FITS, workers)
    report(local == Locals.CHECK)


if __name__ == "__main__":
    run_local(*rel.parse())
