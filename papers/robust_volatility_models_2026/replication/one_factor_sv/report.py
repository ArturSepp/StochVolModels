"""Rebuild score tables, quote attribution and smile figures from public fit outputs."""

from copy import deepcopy
import numpy as np
import pandas as pd
from scipy.special import ndtr

from .study import (
    KEYS, MARKETS, METRICS, MODELS, fields, quadrature, read, require, surface,
)


def write(df, out, name):
    df.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")


def check_black(q):
    """Check both signs of the capped payoff on all observed market variances."""
    u, du = quadrature(44)
    phi = -.5+1j*u
    k = (q.strike/q.forward_price).to_numpy()
    sd = (q.mid_iv*np.sqrt(q.ttm)).to_numpy()
    transform = np.exp(.5*sd[:, None]**2*phi*(1+phi))
    cap = k*((np.exp(np.log(k[:, None])*phi)*transform).real @ (du/np.pi/(u*u+.25)))
    for side in (-1, 1):
        d = -np.log(k)/sd+.5*sd
        target = side*(ndtr(side*d)-k*ndtr(side*(d-sd)))
        np.testing.assert_allclose((1 if side == 1 else k)-cap, target, atol=1e-12, rtol=0)


def rankings(frame):
    """Arithmetic mean across markets, with higher coverage ranked first."""
    result = frame.groupby("model", sort=False)[list(METRICS)].mean().reset_index()
    for metric in METRICS:
        ascending = metric != "coverage_pct"
        result[metric+"_rank"] = result[metric].rank(method="min", ascending=ascending)
    return result.sort_values("rmse_pp")


def metrics(fits):
    rows = []
    for key, r in fits.items():
        values = dict(zip(fields(r["model"]), r["x"], strict=True))
        scores = {m: r[m] for m in METRICS}
        rows.append(dict(key=key, market=r["market"], model=r["model"], date=r["date"],
                         **scores, **values, inside=r["inside"], n=len(r["iv"]),
                         active=str(r["active"]), nfev=r.get("nfev"),
                         invalid=r.get("invalid_trials"), retries=len(r.get("retries", [])),
                         **r.get("timings", {})))
    return pd.DataFrame(rows)


def quote_changes(case, key, base, fitted):
    """Attribute the difference in squared IV RMSE to individual retained contracts."""
    q = case.selected.copy()
    q["model"] = fitted["model"]
    q["key"] = key
    for label, r in (("fixed", base), ("fit", fitted)):
        q[label+"_iv"] = r["iv"]
        q[label+"_price"] = r["prices"]
        q[label+"_hit"] = q[label+"_iv"].between(q.bid_iv, q.ask_iv)
        q[label+"_squared_pp"] = q.weight * (100*(q[label+"_iv"]-q.mid_iv))**2
    q["delta_squared_pp"] = q.fit_squared_pp-q.fixed_squared_pp
    q["delta_price"] = q.fit_price-q.fixed_price
    q["changed_hit"] = q.fit_hit != q.fixed_hit
    np.testing.assert_allclose(q.delta_squared_pp.sum(),
                               fitted["rmse_pp"]**2-base["rmse_pp"]**2, atol=2e-12)
    return q


def comparison(old, new, quotes):
    rows = []
    for k in KEYS:
        a, b = old[k], new[k]
        q = quotes[quotes.key == k]
        worst = q.loc[q.delta_squared_pp.abs().idxmax()]
        rows.append(dict(key=k, delta_rmse_pp=b["rmse_pp"]-a["rmse_pp"],
                         flag=abs(b["rmse_pp"]-a["rmse_pp"]) > .001,
                         changed_hits=q.changed_hit.sum(), old_bounds=str(a["active"]),
                         new_bounds=str(b["active"]), bounds_changed=a["active"] != b["active"],
                         largest_contributor=worst.contract, delta_price=worst.delta_price,
                         delta_squared_pp=worst.delta_squared_pp,
                         max_iv_change_pp=100*(q.fit_iv-q.fixed_iv).abs().max()))
    return pd.DataFrame(rows)


def plot_smiles(quotes, out, market):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    df = quotes[quotes.market == market]
    for ax, (t, g) in zip(axes.flat, df.groupby("ttm"), strict=True):
        for name, colour in (("Heston", "#69539b"), ("Quadratic", "#007674")):
            z = g[g.model == name].sort_values("strike")
            x = 100*np.log(z.strike/z.forward_price)
            if name == "Heston":
                ax.fill_between(x, 100*z.bid_iv, 100*z.ask_iv, color="#d0dbe3", label="Bid–ask")
                ax.plot(x, 100*z.mid_iv, "o", color="#243747", ms=3, label="Midpoint")
            ax.plot(x, 100*z.fit_iv, color=colour, ls="--" if name == "Heston" else "-",
                    label="Quadratic LogSV" if name == "Quadratic" else name)
        ax.set_title(f"{market}   {365*t:.1f} days", loc="left", fontsize=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.supxlabel("Log strike / forward (%)")
    fig.supylabel("Implied volatility (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(out / (market.lower().replace(" ", "_").replace("+", "_plus")+"_smiles.png"),
                dpi=165)
    plt.close(fig)


def report(folder, replay, fits, out):
    old, new = read(replay / "fits.json"), read(fits / "fits.json")
    require(set(old) == set(new) == set(KEYS), "Report requires all 42 ranked cases")
    selected, selection, quotes = [], [], []
    for market in MARKETS:
        case = surface(folder, market)
        check_black(case.selected)
        selected.append(case.selected)
        for t, g in case.quotes.groupby("ttm"):
            keep = g.delta.abs() > .05
            selection.append(dict(market=market, ttm=t, pool=len(g), selected=keep.sum(),
                                  min_abs_delta=g.delta[keep].abs().min()))
        for name in MODELS:
            k = market+"/"+name
            quotes.append(quote_changes(case, k, old[k], new[k]))
    frame = pd.concat(quotes, ignore_index=True)
    write(frame, out, "quote_changes")
    write(pd.concat(selected), out, "quotes")
    write(pd.DataFrame(selection), out, "selection")
    write(comparison(old, new, frame), out, "changes")
    for prefix, results in (("fixed_", old), ("", new)):
        scores = metrics(results)
        for metric in METRICS:
            scores[metric+"_rank"] = scores.groupby("market")[metric].rank(
                ascending=metric != "coverage_pct", method="min",
            )
        write(scores, out, prefix+"surface_metrics")
        write(rankings(scores), out, prefix+"model_rankings")
    write(pd.DataFrame([
        dict(key=k, search_pp=v["grid_gaps_pp"][0], refinement_pp=v["grid_gaps_pp"][1],
             degree=v["search_grid"]["degree"], width=v["search_grid"]["width"],
             order=v["order"], validation_grids=str(v["grids"])) for k, v in new.items()
    ]), out, "convergence")
    for market in MARKETS:
        plot_smiles(frame, out, market)


def limits(fits):
    """Distinguish moment and martingale edges from adjustable study boxes."""
    for key, r in fits.items():
        model = r["model"]
        for name, side in r["active"].items():
            if name == "moment":
                yield key, name, side, "moment", .9999, None
                continue
            if model == "GARCH" and name == "volvol" and "moment" in r["active"]:
                continue
            i = fields(model).index(name)
            edge = r["bounds"][int(side == "upper")][i]
            if side == "upper" and ((name == "beta" and model == "Linear") or
                                    (name == "rho" and model in ("ExpOU", "GARCH"))):
                kind, relaxed = "martingale", None
            elif name == "rho" and side == "lower":
                kind, relaxed = "correlation", None
            else:
                kind = "box"
                relaxed = {("theta", "lower"): .001, ("target_vol", "lower"): .001,
                           ("target_vol", "upper"): 5., ("rho", "upper"): .98,
                           ("volvol", "upper"): 10., ("volvol", "lower"): .05}[name, side]
            yield key, name, side, kind, edge, relaxed


def experiments(stage, fits, out):
    """W1 relative objective, W2 one box change, W3 loading profiles."""
    def job(k):
        r = fits[k]
        design = {field: deepcopy(r[field]) for field in (
            "market", "model", "date", "physical", "bounds", "grids", "degree", "width", "order"
        )}
        return dict(design=design, start=list(r["x"]))

    if stage == "relative":
        return {k: dict(job(k), loss="relative_iv") for k in KEYS}
    jobs = {}
    if stage == "bounds":
        rows = []
        for key, name, side, kind, value, relaxed in limits(fits):
            rows.append(dict(key=key, field=name, side=side, category=kind, value=value,
                             relaxed=relaxed))
            if kind != "box":
                continue
            entry = job(key)
            i = fields(fits[key]["model"]).index(name)
            entry["design"]["bounds"][int(side == "upper")][i] = relaxed
            # In the November 3/2 stress, raising target volatility to five
            # extends the state range. At the analytical optimum width 6 misses
            # by 0.015 pp. Widen all three grids for this experiment only.
            if key == "BTC Nov/ThreeHalves" and name == "target_vol":
                entry["design"].update(degree=88, width=9., order=52,
                                       grids=[[112, 10.], [136, 11.]])
            jobs[key+"/"+name] = entry
        write(pd.DataFrame(rows), out, "active_limits")
    elif stage == "loadings":
        for market in MARKETS:
            key = market+"/Quadratic"
            h = fits[key]["physical"]
            for m in (1., 1.5, 2., 3., None):
                entry = job(key)
                x, d = entry["start"], entry["design"]
                eps = (m or 1.)*h["epsilon"]
                lo, hi = d["bounds"]
                x[2] = h["beta"] if m is None else np.clip(x[2]*eps/x[3], lo[2], hi[2])
                x[3] = eps
                entry["fixed"] = dict(volvol=eps)
                if m is None:
                    entry["fixed"]["beta"] = h["beta"]
                jobs[key+"/"+("both" if m is None else str(m))] = entry
    return jobs


def bound_effects(original, records, out):
    """Rank each isolated relaxation against the other six unchanged competitors."""
    rows = []
    for job, result in records.items():
        key, field = job.rsplit("/", 1)
        market = result["market"]
        before = original[key]
        peers = [original[market+"/"+m]["rmse_pp"] for m in MODELS if m != result["model"]]
        old = 1+sum(v < before["rmse_pp"] for v in peers)
        new = 1+sum(v < result["rmse_pp"] for v in peers)
        delta = result["rmse_pp"]-before["rmse_pp"]
        rows.append(dict(
            key=key, field=field, before_rank=old, isolated_rank=new, change_pp=delta,
            moved_limit_active=field in result["active"], interior=not result["active"],
            before_rms_vol=np.sqrt(before["moments"][0]),
            after_rms_vol=np.sqrt(result["moments"][0]),
            material=abs(delta) > .01 or old != new, loss_nonincreasing=delta <= 1e-5,
        ))
    write(pd.DataFrame(rows), out, "isolated_effects")


def loading_expiries(folder, original, records, out):
    """Decompose every profile point, including its free fit, by expiry."""
    rows = []
    free = {m+"/Quadratic/free": original[m+"/Quadratic"] for m in MARKETS}
    for key, result in {**free, **records}.items():
        q = surface(folder, result["market"]).selected
        squared = (100*(np.asarray(result["iv"])-q.mid_iv))**2
        by_expiry = (q.weight*squared).groupby(q.ttm).sum()*4
        np.testing.assert_allclose(by_expiry.mean(), result["rmse_pp"]**2, atol=1e-10, rtol=0)
        for t, mse in by_expiry.items():
            rows.append(dict(key=key, days=365*t, rmse_pp=np.sqrt(mse)))
    write(pd.DataFrame(rows), out, "loading_expiries")


def summarize_experiment(stage, original, records, out, folder):
    """Compare each experiment only to its own unmodified surface and model."""
    values = metrics(records)
    values["baseline"] = [r["market"]+"/"+r["model"] for r in records.values()]
    for name in METRICS:
        values["change_"+name] = values[name]-values.baseline.map(
            {k: r[name] for k, r in original.items()}
        )
    if stage == "relative":
        values["relative_nonincreasing"] = values.change_relative_pct <= 1e-5
        values["absolute_nondecreasing"] = values.change_rmse_pp >= -1e-5
        write(rankings(values).sort_values("relative_pct"), out, "relative_rankings")
        write(rankings(metrics({k: original[k] for k in KEYS})), out, "absolute_rankings")
    if stage == "bounds":
        bound_effects(original, records, out)
    if stage == "loadings":
        import matplotlib.pyplot as plt

        loading_expiries(folder, original, records, out)
        values["free_fit_no_worse"] = values.change_rmse_pp >= -1e-5

        comparisons = []
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
        for market, ax in zip(MARKETS, axes.flat, strict=True):
            key = market+"/Quadratic"
            ref = original[key]
            h = ref["physical"]
            b, e = ref["x"][2:]
            comparisons.append(dict(
                market=market, beta_P=h["beta"], epsilon_P=h["epsilon"], beta_fit=b, epsilon_fit=e,
                sign_flip=b*h["beta"] < 0, small_beta_denominator=abs(h["beta"]) < .05,
                beta_ratio=b/h["beta"] if h["beta"] else None, epsilon_ratio=e/h["epsilon"],
                rho_P=h["beta"]/np.hypot(h["beta"], h["epsilon"]), rho_fit=b/np.hypot(b, e),
            ))
            group = values[values.market == market]
            ax.plot(group.volvol[:-1], group.rmse_pp[:-1], "o-", color="#007674")
            ax.scatter(e, ref["rmse_pp"], color="#69539b", label="Free")
            ax.scatter(h["epsilon"], group.rmse_pp.iloc[-1], marker="x", color="#b64632",
                       label="Both historical")
            ax.set_title(market)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.supxlabel("Independent loading")
        fig.supylabel("Vega-weighted IV RMSE (pp)")
        fig.savefig(out / "loading_profiles.png", dpi=160)
        plt.close(fig)
        write(pd.DataFrame(comparisons), out, "loadings")
    write(values, out, stage+"_surface_metrics")
