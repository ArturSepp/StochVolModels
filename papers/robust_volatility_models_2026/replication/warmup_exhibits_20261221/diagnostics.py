"""Checks on the individual quotes and captions, independent of the formatted table rows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import simulation as sim
from .tables import BASE, HERE, OLD, PRIOR, check, csv, read, res, text

NAMES = dict(
    Heston="Heston",
    Gaussian="Signed Gaussian",
    ExpOU="Exponential OU",
    Linear="Linear LogSV",
    Quadratic="Quadratic LogSV",
    GARCH="GARCH diffusion",
    ThreeHalves="3/2",
)
Q = "Quadratic"
G = "Gaussian"
SOURCES = {
    "models": "monte_carlo/models.csv",
    "quotes": "monte_carlo/quotes.csv",
    "repeat": "monte_carlo/reruns.csv",
    "selection": "monte_carlo/results.json",
    "examples": "tables/examples_scores.tex",
    "parameters": "tables/example_parameter_rows.tex",
}
SEEDS = (sim.SIM.seed, sim.SIM.seed + 1)


def mc_check(root):
    folder = root / "monte_carlo"
    q = csv(folder / "quotes.csv")
    m = csv(folder / "models.csv").set_index("model").loc[list(NAMES)]
    s = csv(folder / "surfaces.csv")
    r = csv(folder / "reruns.csv")
    sel = read(folder / "results.json")
    check(
        len(q) == 18655
        and len(s) == 266
        and (m.quotes == 2665).all()
        and (m.price_rmse_bp < m.rms_se_bp).all(),
        "MC panel dimensions and price errors",
    )
    check(not q.duplicated(["market", "model", "contract"]).any(), "Repeated contract in a fit")
    check(((q.mc_price - q.cheb_price).abs() > 3 * q.mc_se).equals(q.outside_3se), "Coarse flags")
    check(q.groupby("model").outside_3se.sum().eq(m.outside_3se).all(), "MC model flags")
    flags = q.loc[q.outside_3se]
    keys = set(flags.market + "/" + flags.model)
    check(
        set(zip(r.key, r.seed)) == {(key, seed) for key in keys for seed in SEEDS}
        and len(r) == 2 * len(keys),
        "Refinements",
    )
    if root == HERE:
        check(keys == set(read(sim.STAMP)["flagged"]), "Case list")
    failures = []
    for row in r.itertuples():
        quote = csv(folder / (row.key.replace("/", "_") + f"_{row.seed}.csv"))
        original = q.loc[(q.market + "/" + q.model) == row.key].reset_index(drop=True)
        cols = [
            "market",
            "contract",
            "model",
            "ttm",
            "strike",
            "weight",
            "delta",
            "cheb_price",
            "cheb_iv",
        ]
        pd.testing.assert_frame_equal(original[cols], quote[cols], check_exact=True)
        check(len(quote) == row.contracts and (quote.mc_se > 0).all(), row.key)
        z = (quote.mc_price - quote.cheb_price) / quote.mc_se
        check(
            (z.abs() > 3).equals(quote.outside_3se) and int((z.abs() > 3).sum()) == row.outside,
            row.key,
        )
        np.testing.assert_allclose(z.abs().max(), row.max_abs_z, atol=1e-11, rtol=1e-11)
        for idx in z.index[z.abs() > 3]:
            failures.append(
                dict(key=row.key, contract=quote.contract[idx], seed=row.seed, z=float(z[idx]))
            )
    pivot = {}
    for method, col in [("chebyshev", "cheb_fit_pp"), ("mc", "mc_fit_pp")]:
        fit = s.pivot(index="market", columns="model", values=col)[list(NAMES)]
        check(fit.shape == (38, 7) and np.isfinite(fit).all().all(), "Missing model scores")
        for field, frame in [("first_seven", fit), ("first_six", fit.drop(columns=G))]:
            counts = (
                frame.idxmin(axis=1).value_counts().reindex(frame.columns, fill_value=0).to_dict()
            )
            check(counts == sel[method][field], method + " " + field)
        check(int((fit[Q] < fit.Heston).sum()) == sel[method]["quadratic_below_heston"], method)
        check(
            fit.mean().nsmallest(2).index.tolist() == sel[method]["two_lowest_mean"] == [Q, G],
            method,
        )
        pivot[method] = fit
    winners = pd.DataFrame({method: f.idxmin(axis=1) for method, f in pivot.items()})
    agree = winners.chebyshev == winners.mc
    check(int(agree.sum()) == sel["same_winner"], "MC vs Chebyshev")
    stats = dict(
        iv_range_pp=[float(m.iv_rmse_pp.min()), float(m.iv_rmse_pp.max())],
        comparisons=len(q),
        outside=len(flags),
        flags_by_asset=flags.groupby(["model", "asset"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=NAMES, columns=["SPX", "GLD", "TLT", "BTC"], fill_value=0)
        .to_dict(orient="index"),
        reruns=r.to_dict("records"),
        failures=failures,
        agreements=winners.index[agree].tolist(),
        winners=winners.to_dict(orient="index"),
        selection={k: sel[k] for k in pivot},
        coarse=flags.groupby(["market", "model"])
        .size()
        .rename("outside")
        .reset_index()
        .to_dict("records"),
    )
    return q, stats


def smile(q, fits):
    """Check the plotted endpoints in IV points and the 11-day trough at observed strikes."""
    edges = []
    days = (q.ttm * 365).round().astype(int)
    for day in [65, 93]:
        g = q[(q.market == "SPXW") & (q.model == "Heston") & (days == day)].sort_values("strike")
        for label, i in [("left", 0), ("right", -1)]:
            row = g.iloc[i]
            edges.append(
                dict(
                    days=day,
                    wing=label,
                    contract=row.contract,
                    k=float(row.strike / row.forward_price),
                    gap_pp=float(100 * (row.cheb_iv - row.mid_iv)),
                    outside_pp=float(
                        100 * (row.cheb_iv - np.clip(row.cheb_iv, row.bid_iv, row.ask_iv))
                    ),
                )
            )
    btc = q[(q.market == "BTC Mar") & (days == 11)]
    metrics = {}
    for model, g in btc.groupby("model"):
        g = g.sort_values("strike")
        x = (g.strike / g.forward_price).to_numpy()
        w = g.weight.to_numpy()
        mid = 100 * g.mid_iv.to_numpy()

        def curve(y):
            i = int(y.argmin())
            j = int(abs(x - 1).argmin())
            chord = np.interp(x[j], x[[0, -1]], y[[0, -1]])
            return dict(
                trough_k=float(x[i]),
                trough_is_interior=0 < i < len(y) - 1,
                left_drop_pp=float(y[0] - y[i]),
                end_chord_gap_pp=float(chord - y[j]),
                rmse_pp=float(np.sqrt(np.average((y - mid) ** 2, weights=w))),
            )

        metrics[model] = curve(100 * g.cheb_iv.to_numpy())
        metrics["Quotes"] = curve(mid)
    tlt = fits["TLT+/Quadratic"]
    return dict(
        spx=edges,
        btc=metrics,
        tlt_theta=tlt["parameters"]["theta"],
        floor="theta.lower" in tlt["active_limits"],
    )


def panel(src, q, stats):
    data = read(src / "fits.json")
    fits = data["fits"]
    for (market, model), frame in q.groupby(["market", "model"]):
        fit = fits[market + "/" + model]
        np.testing.assert_array_equal(frame.cheb_iv, fit["iv"])
        np.testing.assert_array_equal(frame.cheb_price, fit["prices"])
        np.testing.assert_allclose(
            np.sqrt(np.sum(frame.weight * (100 * (frame.cheb_iv - frame.mid_iv)) ** 2)),
            fit["rmse_pp"],
            rtol=1e-10,
            atol=1e-12,
        )
    hist = csv(src / "historical.csv")
    ranks = {}
    examples = {}
    for market, (asset, date) in res.ex.EXAMPLES.items():
        subset = hist[hist.market == market]
        col = "scored_from" if src == BASE else "start"
        check(len(subset) == 7 and subset[[col, "start", "n", "end"]].nunique().max() == 1, market)
        row = subset.iloc[0]
        examples[asset] = dict(
            first_scored=row[col],
            start=row.start,
            end=row.end,
            n=int(row.n),
            scored=int(row.scored if src == BASE else row.n),
        )
        scores = pd.DataFrame({m: fits[market + "/" + m] for m in NAMES}).T
        ranks[asset] = {
            k: int(scores[k].astype(float).rank()[Q]) for k in ["rmse_pp", "relative_pct"]
        }
    stats.update(examples=examples, ranks=ranks, smile=smile(q, fits))
    return stats


def k3(result, stats):
    """Reconcile unrounded fits, the warm-up report and the manuscript display precision."""
    data = read(BASE / "fits.json")
    frame = res.ex.load_fits(BASE)
    rmse = frame.pivot(index="market", columns="model", values="A")[list(NAMES)]
    six = rmse.drop(columns=G)
    check(len(rmse) == 38 and len(data["unrestricted"]) == 38, "Panel count")
    summary = csv(BASE / "model_summary.csv").query("asset=='All'").set_index("model")
    report = text(BASE / "REPORT.md")
    macros = {k: v["value"] for k, v in result["macros"].items()}
    rowtext = text(HERE / "tables/panel_summary.tex").splitlines()
    mc = stats["selection"]["chebyshev"]
    rows = {}
    for m, label in NAMES.items():
        mean = float(rmse[m].mean())
        seven = int((rmse.idxmin(axis=1) == m).sum())
        pos = None if m == G else int((six.idxmin(axis=1) == m).sum())
        cells = next(x for x in rowtext if x.startswith(label + " & ")).split(" & ")
        check(
            cells[1:5]
            == [
                f"{mean:.3f}",
                f"{rmse[m].median():.3f}",
                str(seven),
                "---" if pos is None else str(pos),
            ],
            label,
        )
        np.testing.assert_allclose(
            [summary.loc[m, "new_rmse_pp"], mc["mean_A"][m]], mean, rtol=1e-13, atol=1e-13
        )
        check(
            seven == summary.loc[m, "new_wins"] == mc["first_seven"][m]
            and pos == mc["first_six"].get(m),
            label,
        )
        line = next(
            x for x in report.splitlines() if x.startswith("| " + label + " |") and "→" in x
        )
        check(f"→ {mean:.4f} |" in line and f"→ {seven} |" in line, label + " report")
        rows[m] = dict(mean=mean, seven=seven, six=pos)
    expected = {
        "hestonFellerBinds": sum(
            "feller_usage.upper" in r["active_limits"]
            for r in data["fits"].values()
            if r["model"] == "Heston"
        ),
        "hestonFreeFellerViolations": sum(
            r["feller_usage"] > 1 for r in data["unrestricted"].values()
        ),
        "garchHistMomentBinds": len(data["sensitivity"]),
        "logsvFirstAll": rows[Q]["seven"],
        "logsvFirstSix": rows[Q]["six"],
        "gaussFirstAll": rows[G]["seven"],
        "expouFirstSix": rows["ExpOU"]["six"],
        "logsvBelowHeston": int((rmse[Q] < rmse.Heston).sum()),
    }
    for m, k in [(Q, "logsv"), (G, "gauss"), ("ExpOU", "expou"), ("Heston", "heston")]:
        expected[k + "MeanA"] = f"{rows[m]['mean']:.3f}"
    mean = result["unrestricted_mean"]
    expected["hestonFreeMeanA"] = f"{mean:.3f}"
    check(all(macros[k] == str(v) for k, v in expected.items()), "Macro reconciliation")
    check(
        expected["hestonFellerBinds"] == 36
        and expected["garchHistMomentBinds"] == 19
        and f"{mean:.4f}" == "0.5597"
        and "→ 0.5597" in report,
        "K3",
    )
    return rows


def prose(stats):
    display = {}

    def add(name, value, source):
        display[name] = dict(value=str(value), source=source)

    def local(key):
        return sim.relative(root / SOURCES[key])

    for name in ["old", "new"]:
        d = stats[name]
        root = OLD if name == "old" else HERE
        panel_dir = PRIOR if name == "old" else BASE
        display = {}
        add(
            "IV-gap RMSE range (points)",
            " to ".join(f"{v:.3f}" for v in d["iv_range_pp"]),
            local("models"),
        )
        add("Comparisons", f"{d['comparisons']:,}", local("quotes"))
        add("Price gaps above 3 SE", d["outside"], local("quotes"))
        for model, assets in d["flags_by_asset"].items():
            add(
                NAMES[model] + " above 3 SE, SPX / GLD / TLT / BTC",
                " / ".join(str(v) for v in assets.values())
                + " (total "
                + str(sum(assets.values()))
                + ")",
                local("quotes"),
            )
        reruns = pd.DataFrame(d["reruns"])
        add("Contracts repeated per seed", int(reruns.contracts.sum() / 2), local("repeat"))
        add(
            "Distinct affected surfaces",
            reruns.key.str.split("/").str[0].nunique(),
            local("repeat"),
        )
        add(
            "All refined gaps within 3 SE for both seeds",
            "Yes" if not d["failures"] else "No",
            local("repeat"),
        )
        for seed in SEEDS:
            sub = reruns[reruns.seed == seed]
            add(
                f"Maximum absolute gap in SE, seed {seed}",
                f"{sub.max_abs_z.max():.4f}",
                local("repeat"),
            )
        add(
            "Same winner on seven-model panel",
            f"{len(d['agreements'])} of {len(d['winners'])}",
            local("selection"),
        )
        for method, label in [("mc", "MC"), ("chebyshev", "Chebyshev")]:
            sel = d["selection"][method]
            add(label + " quadratic first among six", sel["first_six"][Q], local("selection"))
            add(
                label + " quadratic beats constrained Heston",
                sel["quadratic_below_heston"],
                local("selection"),
            )
        for asset, rank in d["ranks"].items():
            add(
                asset + " quadratic rank, RMSE / relative",
                " / ".join(str(v) for v in rank.values()),
                local("examples"),
            )
        smile = d["smile"]
        add(
            "TLT quadratic level on lower bound",
            f"{smile['tlt_theta']:.3%}" + (" (yes)" if smile["floor"] else " (no)"),
            local("parameters"),
        )
        for day in [65, 93]:
            endpoints = [p["outside_pp"] for p in smile["spx"] if p["days"] == day]
            add(
                f"SPXW {day} days, Heston below both bids (points)",
                ("Yes, " if max(endpoints) < 0 else "No, ")
                + " / ".join(f"{abs(g):.3f}" for g in endpoints),
                local("quotes"),
            )
        turns = [NAMES[m] for m in ["Heston", Q, G] if smile["btc"][m]["trough_is_interior"]]
        add(
            "BTC 11 days, plotted curves with an interior low",
            ", ".join(turns) or "None",
            local("quotes"),
        )
        for a, v in d["examples"].items():
            add(
                a + " first scored observation",
                v["first_scored"],
                sim.relative(panel_dir / "historical.csv"),
            )
        d["text"] = display
    return {
        k: dict(
            old=v["value"],
            new=stats["new"]["text"][k]["value"],
            old_source=v["source"],
            new_source=stats["new"]["text"][k]["source"],
        )
        for k, v in stats["old"]["text"].items()
    }


def calculate(result):
    stats = {}
    for name, root, src in [("old", OLD, PRIOR), ("new", HERE, BASE)]:
        q, d = mc_check(root)
        stats[name] = panel(src, q, d)
    text_values = prose(stats)
    return dict(text=text_values, details=stats, K3=k3(result["new"], stats["new"]))


if __name__ == "__main__":
    from . import tables

    data = calculate(tables.build())
    print(data["details"]["new"]["smile"])
